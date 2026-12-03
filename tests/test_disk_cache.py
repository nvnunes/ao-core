"""Verify process sharing, disk spill and the shared serialized byte cap."""

import os
import pickle
from multiprocessing import get_context
from threading import Event, current_thread

import numpy as np
import pytest

from ao_core.models import DiskCache
from ao_core.models._disk_cache import _BoundedWriter


def _calculate(label, count):
    return np.full(count, label)


def _prepare(cache, label, count=500, *, policy="ram_and_disk", calc=_calculate):
    return cache.get_or_compute(lambda label, count: (label, count), calc, label, count, policy=policy)


def _writing_worker(directory, limit, writing, proceed, outcome):
    cache = DiskCache(directory, max_disk_bytes=limit, max_bytes=0)
    write = _BoundedWriter.write

    def paused_write(self, data):
        result = write(self, data)
        if not writing.is_set():
            self.stream.flush()
            writing.set()
            if not proceed.wait(15):
                raise TimeoutError("pending spill was never released")
        return result

    _BoundedWriter.write = paused_write
    result = _prepare(cache, 1)
    outcome.put((int(result[0]), cache.disk_size_bytes))


def _reading_worker(directory, limit, ready, writing, outcome):
    ready.set()
    if not writing.wait(15):
        raise TimeoutError("writer never reached its pending spill")
    cache = DiskCache(directory, max_disk_bytes=limit, max_bytes=0)
    old = _prepare(cache, 0, calc=_must_reload)
    result = _prepare(cache, 2)
    outcome.put((int(old[0]), int(result[0]), cache.disk_size_bytes))


def _must_reload(*args):
    raise AssertionError("value was recomputed")


def test_disk_spill_is_visible_to_a_new_cache_and_promoted(tmp_path):
    first = DiskCache(tmp_path, max_disk_bytes=20_000, max_bytes=0)
    result = _prepare(first, 1)
    assert first.size_bytes == 0
    assert first.disk_size_bytes > 0
    second = DiskCache(path=tmp_path, max_disk_bytes=20_000)
    loaded = _prepare(second, 1, calc=_must_reload)
    np.testing.assert_array_equal(loaded, result)
    assert second.size_bytes > 0
    assert _prepare(second, 1, calc=_must_reload) is loaded


def test_reopening_same_directory_can_change_the_disk_budget(tmp_path):
    cache = DiskCache(tmp_path, max_disk_bytes=20_000, max_bytes=0)
    _prepare(cache, 1)
    recent_value = _prepare(cache, 2)
    old = cache._path(("ram_and_disk", (1, 500)))
    recent = cache._path(("ram_and_disk", (2, 500)))
    os.utime(old, (1, 1))
    assert not (tmp_path / ".ao-core-limit").exists()
    (tmp_path / ".ao-core-limit").write_text("20000", encoding="ascii")

    larger = DiskCache(tmp_path, max_disk_bytes=30_000, max_bytes=0)
    assert larger.disk_size_bytes == cache.disk_size_bytes
    np.testing.assert_array_equal(_prepare(larger, 2, calc=_must_reload), recent_value)

    limit = recent.stat().st_size
    smaller = DiskCache(tmp_path, max_disk_bytes=limit, max_bytes=0)
    assert smaller.disk_size_bytes == limit
    assert not old.exists()
    np.testing.assert_array_equal(_prepare(smaller, 2, calc=_must_reload), recent_value)


def test_reopening_discards_abandoned_spill(tmp_path):
    writer = DiskCache(tmp_path, max_disk_bytes=20_000, max_bytes=0)
    expected = _prepare(writer, 1)
    used = writer.disk_size_bytes
    pending = tmp_path / ".ao-core-pending-interrupted"
    pending.write_bytes(b"partial entry")

    reader = DiskCache(tmp_path, max_disk_bytes=used, max_bytes=0)
    assert not pending.exists()
    assert reader.disk_size_bytes == used
    np.testing.assert_array_equal(_prepare(reader, 1, calc=_must_reload), expected)


def test_only_eligible_evictions_reach_disk(tmp_path):
    cache = DiskCache(tmp_path, max_disk_bytes=20_000, max_bytes=5000)
    _prepare(cache, 0, policy="ram_only")
    _prepare(cache, 1)
    assert cache.disk_size_bytes == 0
    _prepare(cache, 2)
    assert cache.disk_size_bytes > 0
    reader = DiskCache(tmp_path, max_disk_bytes=20_000, max_bytes=0)
    _prepare(reader, 1, calc=_must_reload)
    calls = []
    _prepare(reader, 1, policy="ram_only", calc=lambda *args: calls.append(args))
    assert calls == [(1, 500)]
    _prepare(reader, 0, calc=lambda *args: calls.append(args))
    assert calls[-1] == (0, 500)


def test_busy_reservation_leaves_prediction_and_disk_unchanged(tmp_path):
    writer = DiskCache(tmp_path, max_disk_bytes=20_000, max_bytes=0)
    worker = DiskCache(tmp_path, max_disk_bytes=20_000, max_bytes=0)
    existing = _prepare(writer, 1)
    used = writer.disk_size_bytes
    with writer._reservation() as reserved:
        assert reserved
        np.testing.assert_array_equal(_prepare(worker, 1, calc=_must_reload), existing)
        new = _prepare(worker, 2)
        assert new[0] == 2
        assert worker.disk_size_bytes == used
    assert not list(tmp_path.glob(".ao-core-pending-*"))


def test_background_eviction_uses_reads_from_other_cache_instances(tmp_path):
    writer = DiskCache(tmp_path, max_disk_bytes=10_000, max_bytes=0)
    for label in (1, 2):
        _prepare(writer, label)
        file = writer._path(("ram_and_disk", (label, 500)))
        os.utime(file, (label, label))
    reader = DiskCache(tmp_path, max_disk_bytes=10_000, max_bytes=0)
    _prepare(reader, 1, calc=_must_reload)
    _prepare(writer, 3)
    assert writer._cleaner is not None
    writer._cleaner.join(timeout=10)
    assert not writer._cleaner.is_alive()
    assert writer._path(("ram_and_disk", (1, 500))).exists()
    assert not writer._path(("ram_and_disk", (2, 500))).exists()
    _prepare(writer, 3)
    _prepare(reader, 3, calc=_must_reload)
    assert writer.disk_size_bytes <= writer.max_disk_bytes


def test_clearing_disk_cache_protects_a_replacement_from_an_old_cleaner(tmp_path, monkeypatch):
    import fcntl

    directory = tmp_path / "cache"
    worker = DiskCache(directory, max_disk_bytes=20_000, max_bytes=0)
    cache = DiskCache(directory, max_disk_bytes=20_000)
    retained = _prepare(cache, 1)
    _prepare(worker, 2)
    opened_old_lock = Event()
    resume = Event()
    flock = fcntl.flock

    def pause_cleaner_before_lock(fd, mode):
        if current_thread() is worker._cleaner:
            opened_old_lock.set()
            assert resume.wait(10)
        flock(fd, mode)

    monkeypatch.setattr(fcntl, "flock", pause_cleaner_before_lock)
    worker._request_cleanup(worker.max_disk_bytes)
    try:
        assert opened_old_lock.wait(10)
        cache.clear_disk_cache()
        assert not directory.exists()
        assert _prepare(cache, 1, calc=_must_reload) is retained
        replacement = DiskCache(directory, max_disk_bytes=20_000, max_bytes=0)
        expected = _prepare(replacement, 3)
    finally:
        resume.set()
        worker._cleaner.join(timeout=10)

    assert not worker._cleaner.is_alive()
    worker.clear_disk_cache()
    assert worker.disk_size_bytes == 0
    np.testing.assert_array_equal(_prepare(replacement, 3, calc=_must_reload), expected)


def test_disk_clear_preserves_a_directory_with_unrelated_files(tmp_path):
    cache = DiskCache(tmp_path, max_disk_bytes=20_000, max_bytes=0)
    expected = _prepare(cache, 1)
    unrelated = tmp_path / "notes.txt"
    unrelated.write_text("keep this", encoding="utf-8")

    with pytest.raises(ValueError, match="contains unrelated files"):
        cache.clear_disk_cache()

    assert unrelated.read_text(encoding="utf-8") == "keep this"
    np.testing.assert_array_equal(_prepare(cache, 1, calc=_must_reload), expected)


def test_processes_share_reads_and_the_pending_write_cap(tmp_path):
    limit = 9000
    writer = DiskCache(tmp_path, max_disk_bytes=limit, max_bytes=0)
    _prepare(writer, 0)
    context = get_context("spawn")
    proceed = context.Event()
    outcome = context.Queue()
    ready = context.Event()
    writing = context.Event()
    reader = context.Process(target=_reading_worker, args=(tmp_path, limit, ready, writing, outcome))
    producer = context.Process(target=_writing_worker, args=(tmp_path, limit, writing, proceed, outcome))
    reader.start()
    workers = [reader]
    try:
        assert ready.wait(15)
        producer.start()
        workers.append(producer)
        assert writing.wait(15)
        [pending] = tmp_path.glob(".ao-core-pending-*")
        published = writer.disk_size_bytes
        assert 0 < pending.stat().st_size <= limit - published
        assert outcome.get(timeout=15) == (0, 2, published)
        proceed.set()
        label, committed = outcome.get(timeout=15)
        assert label == 1
        assert published < committed <= limit
        _prepare(writer, 1, calc=_must_reload)
        assert not writer._path(("ram_and_disk", (2, 500))).exists()
    finally:
        proceed.set()
        for worker in workers:
            worker.join(10)
            if worker.is_alive():
                worker.terminate()
                worker.join(10)
        outcome.close()
    assert all(worker.exitcode == 0 for worker in workers)


def test_cleanup_uses_serialized_size_for_shared_array_views(tmp_path):
    base = np.arange(1000, dtype=np.uint8)
    value = tuple(base[i : i + 500] for i in range(10))
    limit = len(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)) + 64
    cache = DiskCache(tmp_path, max_disk_bytes=limit, max_bytes=0)
    def key():
        return "views"

    cache.get_or_compute(lambda: "old", lambda: base, policy="ram_and_disk")
    assert cache.disk_size_bytes > 64

    cache.get_or_compute(key, lambda: value, policy="ram_and_disk")
    assert cache._cleaner is not None
    cache._cleaner.join(timeout=10)
    assert cache.disk_size_bytes == 0
    assert not list(tmp_path.glob(".ao-core-pending-*"))
    cache.get_or_compute(key, lambda: value, policy="ram_and_disk")
    assert 0 < cache.disk_size_bytes <= limit
    loaded = cache.get_or_compute(key, _must_reload, policy="ram_and_disk")
    for view, expected in zip(loaded, value, strict=True):
        np.testing.assert_array_equal(view, expected)


def test_disk_budget_can_fit_an_entry_smaller_than_its_ram_charge(tmp_path):
    limit = len(pickle.dumps(42, protocol=pickle.HIGHEST_PROTOCOL))
    cache = DiskCache(tmp_path, max_disk_bytes=limit, max_bytes=0)
    assert cache.get_or_compute(lambda: "small", lambda: 42, policy="ram_and_disk") == 42
    assert cache.disk_size_bytes == limit


def test_recomputing_a_truncated_entry_republishes_it(tmp_path):
    cache = DiskCache(tmp_path, max_disk_bytes=20_000, max_bytes=0)
    expected = _prepare(cache, 1)
    file = cache._path(("ram_and_disk", (1, 500)))
    file.write_bytes(b"")
    np.testing.assert_array_equal(_prepare(cache, 1), expected)
    np.testing.assert_array_equal(_prepare(cache, 1, calc=_must_reload), expected)
