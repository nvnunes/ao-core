"""Verify process sharing, disk spill and the shared serialized byte cap."""

import os
import pickle
from dataclasses import replace
from multiprocessing import get_context
from threading import Event, current_thread

import numpy as np
import pytest

from ao_core.models import DiskCache, DiskCachePath, RamCache, _revisions
from ao_core.models._disk_cache import _BoundedWriter


def _calculate(label, count):
    return np.full(count, label)


def _prepare(cache, label, count=500, *, policy="ram_and_disk", calc=_calculate):
    return cache.get_or_compute("array", (label, count), calc, label, count, policy=policy)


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
    entry, = tmp_path.rglob("*.prepared")
    assert entry.parent.name == "array"
    second = DiskCache(path=tmp_path, max_disk_bytes=20_000)
    loaded = _prepare(second, 1, calc=_must_reload)
    np.testing.assert_array_equal(loaded, result)
    assert second.size_bytes > 0
    assert _prepare(second, 1, calc=_must_reload) is loaded


@pytest.mark.parametrize("name", ["../outside", "a/b", ".", "Array"])
def test_cache_entry_names_are_safe_directory_names(tmp_path, name):
    cache = DiskCache(tmp_path, max_disk_bytes=20_000, max_bytes=0)
    with pytest.raises(ValueError, match="Invalid cache entry name"):
        cache.get_or_compute(name, (), _calculate, 1, 500, policy="ram_and_disk")
    with pytest.raises(ValueError, match="Invalid cache entry name"):
        cache.clear_disk_cache(entry_names=(name,))
    assert not tuple(tmp_path.rglob("*.prepared"))


def test_reopening_same_directory_can_change_the_disk_budget(tmp_path):
    cache = DiskCache(tmp_path, max_disk_bytes=20_000, max_bytes=0)
    _prepare(cache, 1)
    recent_value = _prepare(cache, 2)
    old = cache._write_directory._path(("ram_and_disk", ("array", 1, 500)))
    recent = cache._write_directory._path(("ram_and_disk", ("array", 2, 500)))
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
    with writer._write_directory._reservation() as reserved:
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
        file = writer._write_directory._path(("ram_and_disk", ("array", label, 500)))
        os.utime(file, (label, label))
    reader = DiskCache(tmp_path, max_disk_bytes=10_000, max_bytes=0)
    _prepare(reader, 1, calc=_must_reload)
    _prepare(writer, 3)
    assert writer._write_directory._cleaner is not None
    writer._write_directory._cleaner.join(timeout=10)
    assert not writer._write_directory._cleaner.is_alive()
    assert writer._write_directory._path(("ram_and_disk", ("array", 1, 500))).exists()
    assert not writer._write_directory._path(("ram_and_disk", ("array", 2, 500))).exists()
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
        if current_thread() is worker._write_directory._cleaner:
            opened_old_lock.set()
            assert resume.wait(10)
        flock(fd, mode)

    monkeypatch.setattr(fcntl, "flock", pause_cleaner_before_lock)
    worker._write_directory._request_cleanup(worker.max_disk_bytes)
    try:
        assert opened_old_lock.wait(10)
        cache.clear_disk_cache()
        assert not directory.exists()
        assert _prepare(cache, 1, calc=_must_reload) is retained
        replacement = DiskCache(directory, max_disk_bytes=20_000, max_bytes=0)
        expected = _prepare(replacement, 3)
    finally:
        resume.set()
        worker._write_directory._cleaner.join(timeout=10)

    assert not worker._write_directory._cleaner.is_alive()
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


def test_clear_named_disk_entries_across_revisions(tmp_path, monkeypatch):
    path = DiskCachePath(path=tmp_path, retention="warmup", max_disk_bytes=20_000)
    original = DiskCache(paths=(path,), max_bytes=0)
    policy = "warmup_only"
    optics = ("science_optics", 1)
    science_psf = ("science_ho_psf", 1)
    ngs_psf = ("ngs_ho_psf", 1)
    for key in (optics, science_psf, ngs_psf):
        original.get_or_compute(key[0], key[1:], lambda: 42, policy=policy)
    old_optics = original._write_directory._path((policy, optics))
    old_science_psf = original._write_directory._path((policy, science_psf))
    old_ngs_psf = original._write_directory._path((policy, ngs_psf))

    monkeypatch.setattr(_revisions, "HO_REVISION", _revisions.HO_REVISION + 1)
    current = DiskCache(paths=(path,), max_bytes=0)
    for key in (optics, science_psf, ngs_psf):
        current.get_or_compute(key[0], key[1:], lambda: 42, policy=policy)
    with pytest.raises(ValueError, match="Invalid cache entry name"):
        current.clear_disk_cache(entry_names=("science_optics", ""))
    current.clear_disk_cache(entry_names=())
    assert current.get_or_compute(optics[0], optics[1:], _must_reload, policy=policy) == 42

    current.clear_disk_cache(entry_names=("science_optics", "science_ho_psf"))
    assert not old_optics.exists()
    assert not old_science_psf.exists()
    assert old_ngs_psf.is_file()

    reader = DiskCache(paths=(replace(path, retention="readonly"),), max_bytes=0)
    assert reader.get_or_compute(ngs_psf[0], ngs_psf[1:], _must_reload, policy=policy) == 42
    for key in (optics, science_psf):
        assert current.get_or_compute(key[0], key[1:], lambda: 43, policy=policy) == 43
        assert reader.get_or_compute(key[0], key[1:], _must_reload, policy=policy) == 43


def test_clear_named_disk_entries_leaves_unnamed_legacy_files(tmp_path):
    cache = DiskCache(tmp_path, max_disk_bytes=20_000, max_bytes=0)
    expected = _prepare(cache, 1)
    entry = cache._write_directory._path(("ram_and_disk", ("array", 1, 500)))
    old_layout = entry.parent.parent / entry.name
    entry.rename(old_layout)

    assert cache.disk_size_bytes == old_layout.stat().st_size
    cache.clear_disk_cache(entry_names="array")
    assert old_layout.is_file()
    np.testing.assert_array_equal(_prepare(cache, 1), expected)
    assert entry.is_file()
    cache.clear_disk_cache(entry_names="array")
    assert not entry.exists()
    cache.clear_disk_cache()
    assert not tmp_path.exists()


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
        assert not writer._write_directory._path(("ram_and_disk", ("array", 2, 500))).exists()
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
    cache.get_or_compute("old", (), lambda: base, policy="ram_and_disk")
    assert cache.disk_size_bytes > 64

    cache.get_or_compute("views", (), lambda: value, policy="ram_and_disk")
    assert cache._write_directory._cleaner is not None
    cache._write_directory._cleaner.join(timeout=10)
    assert cache.disk_size_bytes == 0
    assert not list(tmp_path.glob(".ao-core-pending-*"))
    cache.get_or_compute("views", (), lambda: value, policy="ram_and_disk")
    assert 0 < cache.disk_size_bytes <= limit
    loaded = cache.get_or_compute("views", (), _must_reload, policy="ram_and_disk")
    for view, expected in zip(loaded, value, strict=True):
        np.testing.assert_array_equal(view, expected)


def test_disk_budget_can_fit_an_entry_smaller_than_its_ram_charge(tmp_path):
    limit = len(pickle.dumps(42, protocol=pickle.HIGHEST_PROTOCOL))
    cache = DiskCache(tmp_path, max_disk_bytes=limit, max_bytes=0)
    assert cache.get_or_compute("small", (), lambda: 42, policy="ram_and_disk") == 42
    assert cache.disk_size_bytes == limit


def test_recomputing_a_truncated_entry_republishes_it(tmp_path):
    cache = DiskCache(tmp_path, max_disk_bytes=20_000, max_bytes=0)
    expected = _prepare(cache, 1)
    file = cache._write_directory._path(("ram_and_disk", ("array", 1, 500)))
    file.write_bytes(b"")
    np.testing.assert_array_equal(_prepare(cache, 1), expected)
    np.testing.assert_array_equal(_prepare(cache, 1, calc=_must_reload), expected)



def test_persistent_hits_and_working_eviction_use_separate_paths(tmp_path):
    persistent = DiskCachePath(path=tmp_path / "persistent", max_disk_bytes=20_000, retention="warmup")
    working = DiskCachePath(path=tmp_path / "working", max_disk_bytes=5000, retention="lru")
    readonly = replace(persistent, retention="readonly", max_disk_bytes=None)
    options = {"paths": (readonly, working)}
    seed = DiskCache(paths=(persistent,), max_bytes=0)
    _prepare(seed, 1)
    assert seed.disk_size_bytes > 0

    worker = DiskCache(**options, max_bytes=5000)
    _prepare(worker, 1, calc=_must_reload)
    _prepare(worker, 2, policy="ram_only")  # Evict the promoted image.
    assert worker.disk_size_bytes == 0
    _prepare(worker, 3)
    _prepare(worker, 4)
    assert worker.disk_size_bytes > 0
    _prepare(DiskCache(**options, max_bytes=0), 3, calc=_must_reload)

    worker._write_directory._evict_disk(headroom=working.max_disk_bytes)
    assert worker.disk_size_bytes == 0
    worker.clear_disk_cache()
    assert not working.path.exists()
    assert len(list(persistent.path.rglob("*.prepared"))) == 1
    reader = DiskCache(**options, max_bytes=0)
    _prepare(reader, 1, calc=_must_reload)
    assert reader.disk_size_bytes == 0


def test_warmup_only_promotes_disk_hits_and_discards_misses_and_evictions(tmp_path, monkeypatch):
    warmup = DiskCachePath(
        path=tmp_path / "warmed", retention="warmup", max_disk_bytes=20_000,
    )
    working = DiskCachePath(
        path=tmp_path / "working", retention="lru", max_disk_bytes=20_000,
    )
    seed = DiskCache(paths=(warmup,))
    selected = "warmup_only"
    expected = _prepare(seed, 1, policy=selected)
    normal = _prepare(seed, 1)  # Policy is part of the disk key.
    assert seed.size_bytes == 0
    assert len(list(warmup.path.rglob("*.prepared"))) == 2
    _prepare(seed, 2, policy="ram_only")
    assert seed.size_bytes > 0
    assert len(list(warmup.path.rglob("*.prepared"))) == 2

    readonly = replace(warmup, retention="readonly", max_disk_bytes=None)
    runtime = DiskCache(paths=(readonly, working), max_bytes=7_000)
    loaded = _prepare(runtime, 1, policy=selected, calc=_must_reload)
    np.testing.assert_array_equal(loaded, expected)
    assert runtime.size_bytes > 0
    with monkeypatch.context() as patches:
        patches.setattr(runtime, "_load", _must_reload)
        assert _prepare(runtime, 1, policy=selected, calc=_must_reload) is loaded

    for cache in (runtime, RamCache()):
        before = cache.size_bytes
        first = _prepare(cache, 3, policy=selected)
        second = _prepare(cache, 3, policy=selected)
        assert first is not second
        assert cache.size_bytes == before

    with monkeypatch.context() as patches:
        patches.setattr(runtime, "_spill", _must_reload)
        _prepare(runtime, 2, policy="ram_only")
        reloaded = _prepare(runtime, 1, policy=selected, calc=_must_reload)
    assert reloaded is not loaded
    np.testing.assert_array_equal(reloaded, expected)
    assert runtime.disk_size_bytes == 0
    assert len(list(warmup.path.rglob("*.prepared"))) == 2

    np.testing.assert_array_equal(_prepare(runtime, 1, calc=_must_reload), normal)
    disk_only_runtime = DiskCache(paths=(readonly, working), max_bytes=0)
    with monkeypatch.context() as patches:
        patches.setattr(disk_only_runtime, "_spill", _must_reload)
        np.testing.assert_array_equal(
            _prepare(disk_only_runtime, 1, policy=selected, calc=_must_reload), expected,
        )
        _prepare(disk_only_runtime, 4, policy=selected)
    assert disk_only_runtime.size_bytes == 0
    assert disk_only_runtime.disk_size_bytes == 0
    _prepare(disk_only_runtime, 4)
    assert disk_only_runtime.disk_size_bytes > 0


def test_warmup_path_keeps_entries_when_reopened_with_less_space(tmp_path):
    persistent = DiskCachePath(path=tmp_path / "persistent", max_disk_bytes=9000, retention="warmup")
    cache = DiskCache(paths=(persistent,), max_bytes=0)
    _prepare(cache, 1)
    retain = next(persistent.path.rglob("*.prepared"))

    smaller = DiskCachePath(path=persistent.path, max_disk_bytes=1, retention="warmup")
    reader = DiskCache(paths=(smaller,), max_bytes=0)
    np.testing.assert_array_equal(_prepare(reader, 2), _calculate(2, 500))
    assert list(persistent.path.rglob("*.prepared")) == [retain]
    _prepare(reader, 1, calc=_must_reload)
    reader.clear_disk_cache(path=persistent.path)
    assert not persistent.path.exists()



def test_readonly_cache_leaves_disk_state_untouched(tmp_path):
    location = tmp_path / "shared"
    original = DiskCachePath(path=location, max_disk_bytes=20_000, retention="warmup")
    seed = DiskCache(paths=(original,), max_bytes=0)
    expected = _prepare(seed, 1)
    [entry] = location.rglob("*.prepared")
    os.utime(entry, (1, 1))
    lock = location / ".ao-core-lock"
    lock.unlink()
    pending = location / ".ao-core-pending-interrupted"
    pending.write_bytes(b"partial")
    readonly = DiskCachePath(path=location, retention="readonly")

    location.chmod(0o500)
    try:
        reader = DiskCache(paths=(readonly,))
        assert reader.max_disk_bytes is None
        np.testing.assert_array_equal(_prepare(reader, 1, calc=_must_reload), expected)
        assert _prepare(reader, 2)[0] == 2
        _prepare(reader, 2, calc=_must_reload)
        with pytest.raises(ValueError, match="no writable path"):
            reader.clear_disk_cache()
        with pytest.raises(ValueError, match="Cannot clear a readonly"):
            reader.clear_disk_cache(path=location)
        with pytest.raises(ValueError, match="Cannot clear a readonly"):
            reader.clear_disk_cache(path=location, entry_names="array")
    finally:
        location.chmod(0o700)

    assert entry.stat().st_mtime_ns == 1_000_000_000
    assert set(location.iterdir()) == {entry.parent.parent, pending}
    assert set(entry.parent.iterdir()) == {entry}


def test_disk_cache_rejects_multiple_writable_paths_before_opening_them(tmp_path):
    first = DiskCachePath(path=tmp_path / "first", max_disk_bytes=20_000, retention="warmup")
    second = DiskCachePath(path=tmp_path / "second", max_disk_bytes=20_000, retention="lru")
    with pytest.raises(ValueError, match="at most one writable path"):
        DiskCache(paths=(first, second))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "revision, invalidated_groups",
    [
        ("HO_REVISION", {"ho", "lo", "sampling-uncertainty"}),
        ("LO_REVISION", {"lo", "lo-blur"}),
        ("LO_BLUR_REVISION", {"lo-blur"}),
        ("SAMPLING_UNCERTAINTY_REVISION", {"sampling-uncertainty"}),
    ],
)
def test_model_revision_invalidates_only_dependent_disk_directories(
    tmp_path, monkeypatch, revision, invalidated_groups,
):
    groups = {
        "ho": ("science_optics", "ngs_optics", "science_ho_psf", "ngs_ho_psf", "sampling_optics"),
        "lo": ("lo_geometry", "guide_solution", "field_covariance", "residual_coma"),
        "lo-blur": ("fourier_noise_otf",),
        "sampling-uncertainty": ("uncertainty_pupil",),
    }
    warmup = DiskCachePath(path=tmp_path, retention="warmup", max_disk_bytes=20_000)
    seed = DiskCache(paths=(warmup,), max_bytes=0)
    readonly = replace(warmup, retention="readonly", max_disk_bytes=None)
    baseline = DiskCache(paths=(readonly,), max_bytes=0)
    policy = "warmup_only"
    for entries in groups.values():
        for name in entries:
            seed.get_or_compute(name, (), lambda: "warmed", policy=policy)
            assert baseline.get_or_compute(name, (), _must_reload, policy=policy) == "warmed"

    monkeypatch.setattr(_revisions, revision, getattr(_revisions, revision) + 1)
    revised = DiskCache(paths=(readonly,), max_bytes=0)
    for group, entries in groups.items():
        for name in entries:
            key = (policy, (name,))
            old = baseline._directories[warmup.path]._path(key)
            new = revised._directories[warmup.path]._path(key)
            assert old.parents[2].name == new.parents[2].name == group
            assert old.name == new.name
            miss = group in invalidated_groups
            assert (old.parent != new.parent) == miss
            expected = "calculated" if miss else "warmed"
            assert revised.get_or_compute(name, (), lambda: "calculated", policy=policy) == expected
            assert old.is_file()
            assert new.is_file() == (not miss)


def test_model_revisions_share_one_disk_budget_and_cleanup(tmp_path, monkeypatch):
    charge = len(pickle.dumps(42, protocol=pickle.HIGHEST_PROTOCOL))
    cache = DiskCache(tmp_path, max_disk_bytes=4 * charge, max_bytes=0)
    for name in ("science_optics", "field_covariance", "fourier_noise_otf"):
        cache.get_or_compute(name, (), lambda: 42, policy="ram_and_disk")
    old = cache._write_directory._path(("ram_and_disk", ("science_optics",)))
    os.utime(old, (1, 1))

    monkeypatch.setattr(_revisions, "HO_REVISION", _revisions.HO_REVISION + 1)
    newer = DiskCache(tmp_path, max_disk_bytes=4 * charge, max_bytes=0)
    newer.get_or_compute("science_optics", (), lambda: 42, policy="ram_and_disk")
    assert newer.disk_size_bytes == 4 * charge
    limited = DiskCache(tmp_path, max_disk_bytes=3 * charge, max_bytes=0)
    assert limited.disk_size_bytes == 3 * charge
    assert not old.exists()

    new = limited._write_directory._path(("ram_and_disk", ("science_optics",)))
    unrelated = new.parent / "notes.txt"
    unrelated.write_text("keep this", encoding="utf-8")
    with pytest.raises(ValueError, match="contains unrelated files"):
        limited.clear_disk_cache()
    assert unrelated.read_text(encoding="utf-8") == "keep this"
    unrelated.unlink()
    limited.clear_disk_cache()
    assert not tmp_path.exists()
