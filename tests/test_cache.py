"""Verify caller-owned cache limits and preparation identity."""

from unittest.mock import Mock

import numpy as np
import pytest
from astropy import units as u

from ao_core.models import RamCache
from ao_core.models.cache import _cache_key, _retained_bytes


def test_ram_cache_reuses_arguments_and_evicts_least_recently_used():
    value = np.zeros((128, 2))
    cache = RamCache(2 * _retained_bytes((("ram_only", (128, 2)), value)))
    prepare = Mock(side_effect=lambda *, shape: np.zeros(shape))

    def key(*, shape):
        return shape

    first = cache.get_or_compute(key, prepare, shape=(256,))
    second = cache.get_or_compute(key, prepare, shape=(128, 2))
    assert cache.get_or_compute(key, prepare, shape=(256,)) is first

    cache.get_or_compute(key, prepare, shape=(64, 4))
    assert cache.get_or_compute(key, prepare, shape=(256,)) is first
    assert cache.get_or_compute(key, prepare, shape=(128, 2)) is not second
    assert prepare.call_count == 4
    assert cache.size_bytes <= cache.max_bytes
    cache.clear()
    assert cache.size_bytes == 0


def test_oversized_entry_keeps_smaller_entries_and_uses_no_ram():
    value = np.zeros(10)
    cache = RamCache(_retained_bytes((("ram_only", 10), value)))
    prepare = Mock(wraps=np.zeros)
    small = cache.get_or_compute(int, prepare, 10)
    assert cache.get_or_compute(int, prepare, 20).shape == (20,)
    cache.get_or_compute(int, prepare, 20)
    assert cache.get_or_compute(int, prepare, 10) is small
    assert prepare.call_count == 3
    assert cache.size_bytes == _retained_bytes((("ram_only", 10), small))
    assert RamCache().max_bytes == 4_000_000_000


def test_fingerprints_distinguish_values_shapes_and_units():
    canonical = np.arange(6).reshape(2, 3)
    assert _cache_key(canonical) == _cache_key(np.asfortranarray(canonical))
    assert _cache_key(canonical) != _cache_key(canonical.ravel())
    assert _cache_key(canonical * u.m) != _cache_key(canonical * u.nm)
    assert _cache_key(("ab", "c")) != _cache_key(("a", "bc"))


def test_failed_preparation_does_not_insert_cache_entry():
    cache = RamCache()
    prepare = Mock(side_effect=[RuntimeError("failed"), 15])
    with pytest.raises(RuntimeError, match="failed"):
        cache.get_or_compute(int, prepare, 3)
    assert cache.size_bytes == 0
    assert cache.get_or_compute(int, prepare, 3) == 15
    assert cache.get_or_compute(int, prepare, 3) == 15
    assert prepare.call_count == 2


def test_buffer_views_count_their_shared_backing_once():
    value = np.zeros(256)
    assert _retained_bytes((value[2:], value[3:])) < 2 * _retained_bytes(value)
    assert _retained_bytes(value[2:]) >= value.nbytes


def test_ram_budget_counts_a_large_key():
    cache = RamCache(1024)
    key = b"x" * 2048
    assert cache.get_or_compute(bytes, len, key) == 2048
    assert cache.size_bytes == 0
