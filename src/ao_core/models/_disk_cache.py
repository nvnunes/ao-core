"""Persist selected AO preparations in a private, shared worker directory."""

import logging
import os
import pickle
import sys
from contextlib import contextmanager
from functools import cache
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from stat import S_ISREG
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import Lock, Thread
from weakref import finalize

from .cache import _DEFAULT_RAM_BYTES, _MISS, RamCache, _cache_key

_LOG = logging.getLogger(__name__)
_LOCK_NAME = ".ao-core-lock"
_TEMP_PREFIX = ".ao-core-pending-"
_ENTRY_SUFFIX = ".prepared"


@cache
def _format_key():
    """Bind serialized preparations to the calculation code and array runtime."""
    root = Path(__file__).resolve().parents[1]
    digest = sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return _cache_key(
        "ao-core-prepared-1", digest.digest(), sys.implementation.name,
        sys.version_info[:2], sys.byteorder,
        tuple(version(package) for package in ("numpy", "scipy", "astropy")),
    )


class _BoundedWriter:
    def __init__(self, stream, available):
        self.stream = stream
        self.available = available
        self.serialized_bytes = 0

    def write(self, data):
        size = memoryview(data).nbytes
        self.serialized_bytes += size
        # Count the entire serialization even after reaching the disk budget.
        if self.serialized_bytes <= self.available:
            return self.stream.write(data)
        return size


class DiskCache(RamCache):
    """Extend the worker's RAM cache with a shared local disk tier.

    Use the same disk limit in workers sharing a directory concurrently.
    Reopen the directory with a different limit to resize the cache between
    runs. Opening with a smaller limit evicts the least recently used entries
    as needed. Files contain trusted Python preparations. Use an
    owner-controlled directory that supports POSIX file locks.
    Stable keys are strings, numbers, bytes or tuples of these values.
    The disk limit counts cache entries and pending writes. Workers may
    compute independently when another writer or cleaner holds the lock.

    Args:
        path: Path to the directory for shared cache files.
        max_disk_bytes: Hard size limit for serialized entries in the directory.
        max_bytes: RAM entry budget per cache instance, defaulting to 4 GB.
            Set zero for disk-only retention of eligible entries.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        max_disk_bytes: int,
        max_bytes: int = _DEFAULT_RAM_BYTES,
    ):
        if os.name != "posix":
            raise NotImplementedError("DiskCache requires POSIX file locks")
        if type(max_disk_bytes) is not int or max_disk_bytes < 1:
            raise ValueError("max_disk_bytes must be a positive integer")
        super().__init__(max_bytes)
        self.directory = Path(path).expanduser().resolve()
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Keep the directory inode alive even after the cache path is removed.
        self._directory_fd = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        finalize(self, os.close, self._directory_fd)
        self._directory_identity = os.fstat(self._directory_fd)
        if self._directory_identity.st_uid != os.getuid() or self._directory_identity.st_mode & 0o022:
            raise ValueError("DiskCache requires an owner-controlled directory")
        lock_fd = os.open(_LOCK_NAME, os.O_CREAT | os.O_RDWR, 0o600, dir_fd=self._directory_fd)
        os.close(lock_fd)
        self._max_disk_bytes = max_disk_bytes
        self._format = _format_key()
        self._cleanup_lock = Lock()
        self._cleaner = None
        over_budget = self.disk_size_bytes > self.max_disk_bytes
        if over_budget or next(self.directory.glob(_TEMP_PREFIX + "*"), None) is not None:
            with self._reservation(blocking=over_budget) as reserved:
                if reserved:
                    self._discard_pending_files()
                    if over_budget:
                        self._trim_disk(headroom=0)

    @property
    def max_disk_bytes(self) -> int:
        """Byte limit this cache enforces for its disk directory."""
        return self._max_disk_bytes

    @property
    def disk_size_bytes(self) -> int:
        """Observed bytes in published disk entries."""
        return sum(size for _, size, _ in self._disk_entries())

    def clear_disk_cache(self) -> None:
        """Remove this cache's dedicated directory and all of its contents.

        Call after the workers using this directory have finished. Existing
        instances keep their RAM entries and stop using the removed disk tier.
        Open a new DiskCache to use the path again. Repeated calls on the old
        cache leave any replacement directory alone.

        Cleanup requires write permission on the parent directory. Raises
        ValueError if the cache directory contains unrelated files.
        """
        with self._reservation(blocking=True) as reserved:
            if not reserved:
                return
            cache_entries = {path for path, _, _ in self._disk_entries()}
            pending_files = {path for path in self.directory.glob(_TEMP_PREFIX + "*") if path.is_file()}
            cache_files = cache_entries | pending_files | {self.directory / _LOCK_NAME}
            unrelated = set(self.directory.iterdir()) - cache_files
            if unrelated:
                raise ValueError(f"Disk cache directory contains unrelated files: {self.directory}")
            with TemporaryDirectory(dir=self.directory.parent, prefix=".ao-core-cleanup-") as scratch:
                self.directory.rename(Path(scratch) / "cache")

    def _owns_disk_directory(self):
        try:
            return os.path.samestat(self._directory_identity, self.directory.stat())
        except FileNotFoundError:
            return False

    @contextmanager
    def _reservation(self, *, blocking=False):
        import fcntl

        try:
            lock_fd = os.open(_LOCK_NAME, os.O_RDWR, dir_fd=self._directory_fd)
        except FileNotFoundError:
            yield False
            return
        with os.fdopen(lock_fd, "r+b") as lock:
            try:
                mode = fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB
                fcntl.flock(lock, mode)
            except BlockingIOError:
                yield False
            else:
                yield self._owns_disk_directory()

    def _path(self, key):
        policy, identity = key
        if policy != "ram_and_disk":
            return None
        try:
            name = _cache_key(self._format, identity).hex()
        except TypeError:
            return None
        return self.directory / (name + _ENTRY_SUFFIX)

    def _disk_entries(self):
        if not self._owns_disk_directory():
            return
        for path in self.directory.glob("*" + _ENTRY_SUFFIX):
            if len(path.stem) != 64 or any(ch not in "0123456789abcdef" for ch in path.stem):
                continue
            try:
                info = path.lstat()
            except FileNotFoundError:
                continue
            if S_ISREG(info.st_mode):
                yield path, info.st_size, info.st_mtime_ns

    def _load(self, key):
        path = self._path(key)
        if path is None or not self._owns_disk_directory():
            return _MISS
        try:
            entry_fd = os.open(path.name, os.O_RDONLY, dir_fd=self._directory_fd)
            with os.fdopen(entry_fd, "rb") as stream:
                try:
                    value = pickle.load(stream)
                except (EOFError, pickle.UnpicklingError, AttributeError, ImportError, ValueError):
                    self._retire_corrupt_entry(path, os.fstat(stream.fileno()))
                    return _MISS
                # Mark the inode used even when another worker is evicting by path.
                os.utime(stream.fileno(), None)
                return value
        except FileNotFoundError:
            return _MISS
        except OSError:
            _LOG.debug("Could not reload prepared entry %s", path, exc_info=True)
            return _MISS

    def _retire_corrupt_entry(self, path, opened):
        with self._reservation() as reserved:
            if reserved and os.path.samestat(opened, path.stat()):
                path.unlink()

    def _spill(self, key, entry):
        path = self._path(key)
        if path is None or path.exists():
            return
        required = None
        try:
            with self._reservation() as reserved:
                if not reserved or path.exists():
                    return
                self._discard_pending_files()
                available = self.max_disk_bytes - self.disk_size_bytes
                required = self._write_entry(path, entry.value, available)
        except (OSError, pickle.PicklingError, AttributeError, TypeError):
            _LOG.debug("Could not spill prepared entry %s", path, exc_info=True)
        if required is not None and required <= self.max_disk_bytes:
            self._request_cleanup(required)

    def _discard_pending_files(self):
        """Remove files left by an interrupted spill while holding the disk lock."""
        for path in self.directory.glob(_TEMP_PREFIX + "*"):
            path.unlink(missing_ok=True)

    def _write_entry(self, path, value, available):
        with NamedTemporaryFile(dir=self.directory, prefix=_TEMP_PREFIX, delete=False) as temp:
            pending = Path(temp.name)
            try:
                writer = _BoundedWriter(temp, available)
                pickle.dump(value, writer, protocol=pickle.HIGHEST_PROTOCOL)
                if writer.serialized_bytes > available:
                    return writer.serialized_bytes
                temp.close()
                pending.replace(path)
            finally:
                pending.unlink(missing_ok=True)

    def _request_cleanup(self, headroom):
        with self._cleanup_lock:
            if self._cleaner is not None and self._cleaner.is_alive():
                return
            self._cleaner = Thread(target=self._evict_disk, args=(headroom,), daemon=True)
            self._cleaner.start()

    def _evict_disk(self, headroom):
        try:
            with self._reservation() as reserved:
                if reserved:
                    self._trim_disk(headroom)
        except OSError:
            _LOG.debug("Could not evict disk preparations in %s", self.directory, exc_info=True)

    def _trim_disk(self, headroom):
        """Evict the oldest entries to make room while holding the disk lock."""
        entries = sorted(self._disk_entries(), key=lambda item: item[2])
        used = sum(size for _, size, _ in entries)
        for path, size, _ in entries:
            if used + headroom <= self.max_disk_bytes:
                break
            path.unlink(missing_ok=True)
            used -= size
