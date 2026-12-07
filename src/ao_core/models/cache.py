"""Caller-owned caches for prepared AO model inputs."""

import re
from collections import OrderedDict
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass, fields, is_dataclass
from functools import partial
from hashlib import sha256
from numbers import Number
from pathlib import PurePath
from sys import getsizeof, modules
from threading import RLock
from types import FunctionType, MethodType
from typing import Literal

import numpy as np
from astropy import units as u

type CacheKey = tuple[Hashable, ...]
CachePolicy = Literal["ram_only", "ram_and_disk", "warmup_only"]
_DEFAULT_RAM_BYTES = 4_000_000_000
_MISS = object()
_ENTRY_NAME = re.compile(r"[a-z0-9_][a-z0-9_-]*")


def _cache_key(*inputs) -> bytes:
    """Fingerprint resolved physical inputs without retaining the request."""
    digest = sha256()

    def add(value):
        if isinstance(value, np.generic):
            value = value.item()
        kind = type(value)
        digest.update(f"{kind.__module__}.{kind.__qualname__}:".encode())
        if isinstance(value, (np.ndarray, u.Quantity)):
            if isinstance(value, u.Quantity):
                add(value.unit.to_string())
            array = np.ascontiguousarray(np.asarray(value))
            add((array.dtype.str, value.shape))
            digest.update(memoryview(array).cast("B"))
        elif is_dataclass(value) and not isinstance(value, type):
            for item in fields(value):
                add(getattr(value, item.name))
        elif isinstance(value, (tuple, list)):
            add(len(value))
            for item in value:
                add(item)
        elif isinstance(value, (str, bytes, Number, PurePath)) or value is None:
            encoded = repr(value).encode()
            digest.update(len(encoded).to_bytes(8, "little"))
            digest.update(encoded)
        else:
            raise TypeError(f"Unsupported preparation input {kind.__name__}")

    add(inputs)
    return digest.digest()


def _retained_bytes(value) -> int:
    """Count buffers and Python containers reachable from one prepared value."""
    seen = set()
    storages = set()
    torch = modules.get("torch")

    def size(item):
        key = id(item)
        if key in seen:
            return 0
        seen.add(key)
        if isinstance(item, np.ndarray):
            head = getsizeof(item)
            return head + (size(item.base) if item.base is not None else 0)
        if isinstance(item, memoryview):
            return getsizeof(item) + size(item.obj)
        if torch is not None and isinstance(item, torch.Tensor):
            storage = item.untyped_storage()
            address = item.device, storage.data_ptr()
            if address in storages:
                return getsizeof(item)
            storages.add(address)
            return getsizeof(item) + storage.nbytes()
        if isinstance(item, Mapping):
            return getsizeof(item) + sum(size(k) + size(v) for k, v in item.items())
        if isinstance(item, (tuple, list, set, frozenset)):
            return getsizeof(item) + sum(map(size, item))
        if isinstance(item, partial):
            return getsizeof(item) + size(item.func) + size(item.args) + size(item.keywords)
        if isinstance(item, MethodType):
            return getsizeof(item) + size(item.__self__)
        if isinstance(item, FunctionType):
            total = getsizeof(item)
            for cell in item.__closure__ or ():
                try:
                    captured = cell.cell_contents
                except ValueError:  # Only one of the one- or two-stage branches captures some cells.
                    continue
                total += size(captured)
            return total
        if isinstance(item, (bytes, bytearray, str, Number, type, u.UnitBase)) or item is None:
            return getsizeof(item)
        return getsizeof(item) + size(vars(item)) if hasattr(item, "__dict__") else getsizeof(item)

    return size(value)


@dataclass(frozen=True)
class _Entry:
    value: object
    size: int


class RamCache:
    """Retain prepared values across predictions up to a byte budget.

    The caller owns the cache and chooses which model instances share it.
    Values must keep the same retained size and contents after insertion.
    Entries use least recently used eviction. A value larger than the limit
    is available to the current calculation and is eligible for spill in a
    disk-backed cache.

    Args:
        max_bytes: Maximum estimated bytes of retained entries. Defaults
            to 4 GB. Set zero to use the cache interface without RAM entries.
    """

    def __init__(self, max_bytes: int = _DEFAULT_RAM_BYTES):
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("max_bytes must be a nonnegative integer")
        self._max_bytes = max_bytes
        self._size_bytes = 0
        self._entries: OrderedDict[tuple[CachePolicy, Hashable], _Entry] = OrderedDict()
        self._lock = RLock()

    @property
    def max_bytes(self) -> int:
        """Configured RAM limit in bytes."""
        return self._max_bytes

    @property
    def size_bytes(self) -> int:
        """Estimated bytes currently retained in RAM."""
        with self._lock:
            return self._size_bytes

    def clear(self) -> None:
        """Release RAM entries immediately."""
        with self._lock:
            self._entries.clear()
            self._size_bytes = 0

    def get_or_compute[T](
        self,
        entry_name: str,
        key: CacheKey,
        /,
        calc_method: Callable[..., T],
        *args,
        policy: CachePolicy = "ram_only",
        **kwargs,
    ) -> T:
        """Retrieve a value by its complete key, or compute it on a miss.

        Supply the entry name separately from the tuple of hashable inputs.
        Names use lowercase letters, digits, underscores and hyphens and
        start with a letter, digit or underscore. The calculation receives
        the remaining positional and keyword arguments.
        A disk-backed cache may persist values marked `ram_and_disk`.
        A `warmup` disk path stores new `warmup_only` values directly.
        Disk hits can populate RAM. For `warmup_only`, discard values
        computed on ordinary misses and RAM copies on eviction.
        Concurrent misses may prepare the same value independently.
        """
        if policy not in ("ram_only", "ram_and_disk", "warmup_only"):
            raise ValueError("policy must be 'ram_only', 'ram_and_disk' or 'warmup_only'")
        if not isinstance(entry_name, str) or _ENTRY_NAME.fullmatch(entry_name) is None:
            raise ValueError("Invalid cache entry name")
        if not isinstance(key, tuple):
            raise TypeError("cache key inputs must be a tuple")
        entry = (policy, (entry_name, *key))
        value = self._get(entry)
        if value is _MISS:
            value = calc_method(*args, **kwargs)
            self._store(entry, value)
        return value

    def _get(self, key):
        """Look up one entry and promote disk hits that fit in RAM."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
                return entry.value
        value = self._load(key)
        if value is not _MISS:
            self._remember(key, value)
        return value

    def _load(self, key):
        return _MISS

    def _store(self, key, value):
        """Store a new value when the cache supports its entry policy."""
        if key[0] != "warmup_only":
            self._remember(key, value)

    def _remember(self, key, value):
        entry = _Entry(value, _retained_bytes((key, value)))
        spills = []
        with self._lock:
            if key in self._entries:
                return
            if entry.size > self.max_bytes:
                spills.append((key, entry))
            else:
                while self._size_bytes + entry.size > self.max_bytes:
                    old_key, old = self._entries.popitem(last=False)
                    self._size_bytes -= old.size
                    spills.append((old_key, old))
                self._entries[key] = entry
                self._size_bytes += entry.size
        for old_key, old in spills:
            if old_key[0] == "ram_and_disk":
                self._spill(old_key, old.value)

    def _spill(self, key, value):
        pass
