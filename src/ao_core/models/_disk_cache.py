"""Persist selected AO preparations in a private, shared worker directory."""

import logging
import os
import pickle
import re
import sys
from collections.abc import Iterable
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import cache
from importlib.metadata import version
from pathlib import Path
from stat import S_ISDIR, S_ISREG
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import Lock, Thread
from typing import Literal
from weakref import finalize

from . import _revisions
from .cache import _DEFAULT_RAM_BYTES, _ENTRY_NAME, _MISS, RamCache, _cache_key

_LOG = logging.getLogger(__name__)
_LOCK_NAME = ".ao-core-lock"
_TEMP_PREFIX = ".ao-core-pending-"
_ENTRY_SUFFIX = ".prepared"
_GENERAL_ENTRIES_DIRECTORY = "entries"
_LEGACY_ENTRY_DIRECTORY = re.compile(r"entry-[0-9a-f]{64}")
_DISK_POLICIES = ("ram_and_disk", "warmup_only")
_REVISION_NAMES = {
    "ho": re.compile(r"ho-[0-9]+"),
    "lo": re.compile(r"ho[0-9]+-lo[0-9]+"),
    "lo-blur": re.compile(r"lo[0-9]+-blur[0-9]+"),
    "sampling-uncertainty": re.compile(r"ho[0-9]+-sampling[0-9]+"),
}


def _model_directories():
    ho = _revisions.HO_REVISION
    lo = _revisions.LO_REVISION
    blur = _revisions.LO_BLUR_REVISION
    sampling = _revisions.SAMPLING_UNCERTAINTY_REVISION
    ho_entries = (
        "science_optics", "ngs_optics", "science_ho_psf", "ngs_ho_psf", "sampling_optics",
    )
    lo_entries = ("lo_geometry", "guide_solution", "field_covariance", "residual_coma")
    return {
        **dict.fromkeys(ho_entries, Path("ho", f"ho-{ho}")),
        **dict.fromkeys(lo_entries, Path("lo", f"ho{ho}-lo{lo}")),
        "fourier_noise_otf": Path("lo-blur", f"lo{lo}-blur{blur}"),
        "uncertainty_pupil": Path("sampling-uncertainty", f"ho{ho}-sampling{sampling}"),
    }


def _open_directory(path, *, dir_fd=None):
    return os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dir_fd)


def _owner_controlled_directory(info):
    return S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and (info.st_mode & 0o022) == 0


def _is_cache_directory(path):
    try:
        return _owner_controlled_directory(path.lstat())
    except FileNotFoundError:
        return False


@cache
def _format_key():
    """Bind serialized preparations to the format and array runtime."""
    return _cache_key(
        "ao-core-prepared-1", sys.implementation.name,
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


DiskRetention = Literal["readonly", "warmup", "lru"]


@dataclass(frozen=True, kw_only=True)
class DiskCachePath:
    """A disk path, its retention policy, and its optional byte budget.

    The readonly policy reads an existing directory without modifying its
    files. The warmup policy writes disk-eligible entries directly and
    preserves them until explicitly removed. The LRU policy evicts older
    entries for space. Writable paths require a positive disk byte budget.
    """

    path: str | Path
    retention: DiskRetention
    max_disk_bytes: int | None = None

    def __post_init__(self):
        if self.retention not in ("readonly", "warmup", "lru"):
            raise ValueError("retention must be 'readonly', 'warmup' or 'lru'")
        limit = self.max_disk_bytes
        valid_limit = type(limit) is int and limit >= 1
        readonly_without_limit = self.retention == "readonly" and limit is None
        if not (valid_limit or readonly_without_limit):
            raise ValueError("max_disk_bytes must be a positive integer")
        object.__setattr__(self, "path", Path(self.path).expanduser().resolve())


class _DiskCacheDirectory:
    """Own the storage and locking for one configured path."""

    def __init__(self, settings, model_directories):
        self.directory = settings.path
        self.max_disk_bytes = settings.max_disk_bytes
        self.retention = settings.retention
        self._model_directories = model_directories
        if self.retention != "readonly":
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Keep the directory inode alive even after the cache path is removed.
        self._directory_fd = _open_directory(self.directory)
        finalize(self, os.close, self._directory_fd)
        self._directory_identity = os.fstat(self._directory_fd)
        if not _owner_controlled_directory(self._directory_identity):
            raise ValueError("DiskCache requires an owner-controlled directory")
        self._format = _format_key()
        if self.retention == "readonly":
            return
        lock_fd = os.open(_LOCK_NAME, os.O_CREAT | os.O_RDWR, 0o600, dir_fd=self._directory_fd)
        os.close(lock_fd)
        self._cleanup_lock = Lock()
        self._cleaner = None
        over_budget = self.retention == "lru" and self.disk_size_bytes > self.max_disk_bytes
        if over_budget or next(self.directory.glob(_TEMP_PREFIX + "*"), None) is not None:
            with self._reservation(blocking=over_budget) as reserved:
                if reserved:
                    self._discard_pending_files()
                    if over_budget:
                        self._trim_disk(headroom=0)

    @property
    def disk_size_bytes(self) -> int:
        """Observed bytes in published disk entries."""
        return sum(size for _, size, _ in self._disk_entries())

    def clear_disk_cache(self, entry_names) -> None:
        """Remove named preparations or the cache root while holding its lock."""
        if self.retention == "readonly":
            raise ValueError(f"Cannot clear a readonly disk cache path: {self.directory}")
        with self._reservation(blocking=True) as reserved:
            if not reserved:
                return
            if entry_names is not None:
                for directory in self._entry_directories(entry_names=entry_names):
                    with self._entry_directory_fd(directory) as directory_fd:
                        for path, _, _ in self._entries_in(directory):
                            os.unlink(path.name, dir_fd=directory_fd)
                return
            cache_entries = {path for path, _, _ in self._disk_entries()}
            pending_files = {path for path in self.directory.glob(_TEMP_PREFIX + "*") if path.is_file()}
            cache_files = cache_entries | pending_files | {self.directory / _LOCK_NAME}
            directories = list(self._entry_directories())
            directories.extend(group for group, _ in self._revision_directories())
            cache_files.update(directories[1:])
            unrelated = {path for directory in directories for path in directory.iterdir()} - cache_files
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
        if policy not in _DISK_POLICIES:
            return None
        try:
            name = _cache_key(self._format, policy, identity).hex()
        except TypeError:
            return None
        entry_name = identity[0]
        group = self._model_directories.get(entry_name, _GENERAL_ENTRIES_DIRECTORY)
        return self.directory / group / entry_name / (name + _ENTRY_SUFFIX)

    def _revision_directories(self):
        """Find recognised revision directories, including obsolete revisions."""
        for name, pattern in _REVISION_NAMES.items():
            group = self.directory / name
            if _is_cache_directory(group):
                yield group, tuple(
                    directory for directory in group.glob("*")
                    if pattern.fullmatch(directory.name) and _is_cache_directory(directory)
                )

    def _entry_directories(self, *, entry_names=None):
        roots = [self.directory]
        for _, revisions in self._revision_directories():
            roots.extend(revisions)
        general = self.directory / _GENERAL_ENTRIES_DIRECTORY
        if _is_cache_directory(general):
            roots.append(general)
        for root in roots:
            if entry_names is None:
                yield root
                pattern = _LEGACY_ENTRY_DIRECTORY if root == self.directory else _ENTRY_NAME
                directories = (path for path in root.iterdir() if pattern.fullmatch(path.name))
            elif root == self.directory:
                continue
            else:
                directories = (root / name for name in entry_names)
            for directory in directories:
                if _is_cache_directory(directory):
                    yield directory

    @contextmanager
    def _entry_directory_fd(self, directory, *, create=False):
        """Open each directory relative to the trusted root without following symlinks."""
        with ExitStack() as stack:
            fd = self._directory_fd
            for part in directory.relative_to(self.directory).parts:
                if create:
                    try:
                        os.mkdir(part, mode=0o700, dir_fd=fd)
                    except FileExistsError:
                        pass
                fd = _open_directory(part, dir_fd=fd)
                stack.callback(os.close, fd)
                if not _owner_controlled_directory(os.fstat(fd)):
                    raise PermissionError(f"DiskCache requires an owner-controlled directory: {directory}")
            yield fd

    def _disk_entries(self):
        if not self._owns_disk_directory():
            return
        for directory in self._entry_directories():
            yield from self._entries_in(directory)

    @staticmethod
    def _entries_in(directory):
        for path in directory.glob("*" + _ENTRY_SUFFIX):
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
            with self._entry_directory_fd(path.parent) as directory_fd:
                entry_fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory_fd)
            with os.fdopen(entry_fd, "rb") as stream:
                try:
                    value = pickle.load(stream)
                except (EOFError, pickle.UnpicklingError, AttributeError, ImportError, ValueError):
                    self._retire_corrupt_entry(path, os.fstat(stream.fileno()))
                    return _MISS
                if self.retention != "readonly":
                    # Mark the inode used even when another worker is evicting by path.
                    os.utime(stream.fileno(), None)
                return value
        except FileNotFoundError:
            return _MISS
        except OSError:
            _LOG.debug("Could not reload prepared entry %s", path, exc_info=True)
            return _MISS

    def _retire_corrupt_entry(self, path, opened):
        if self.retention != "lru":
            return
        with self._reservation() as reserved:
            if reserved:
                with self._entry_directory_fd(path.parent) as directory_fd:
                    info = os.stat(path.name, dir_fd=directory_fd, follow_symlinks=False)
                    if os.path.samestat(opened, info):
                        os.unlink(path.name, dir_fd=directory_fd)

    def _contains(self, key):
        path = self._path(key)
        if path is None or not self._owns_disk_directory():
            return False
        try:
            with self._entry_directory_fd(path.parent) as directory_fd:
                return S_ISREG(os.stat(path.name, dir_fd=directory_fd, follow_symlinks=False).st_mode)
        except OSError:
            return False

    def _spill(self, key, value):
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
                with self._entry_directory_fd(path.parent, create=True) as directory_fd:
                    required = self._write_entry(path.name, directory_fd, value, available)
        except (OSError, pickle.PicklingError, AttributeError, TypeError):
            _LOG.debug("Could not spill prepared entry %s", path, exc_info=True)
        if self.retention == "lru" and required is not None and required <= self.max_disk_bytes:
            self._request_cleanup(required)

    def _discard_pending_files(self):
        """Remove files left by an interrupted spill while holding the disk lock."""
        for path in self.directory.glob(_TEMP_PREFIX + "*"):
            path.unlink(missing_ok=True)

    def _write_entry(self, name, directory_fd, value, available):
        with NamedTemporaryFile(dir=self.directory, prefix=_TEMP_PREFIX, delete=False) as temp:
            pending = Path(temp.name)
            try:
                writer = _BoundedWriter(temp, available)
                pickle.dump(value, writer, protocol=pickle.HIGHEST_PROTOCOL)
                if writer.serialized_bytes > available:
                    return writer.serialized_bytes
                temp.close()
                os.replace(pending.name, name, src_dir_fd=self._directory_fd, dst_dir_fd=directory_fd)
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


class DiskCache(RamCache):
    """Extend the worker's RAM cache with shared disk paths.

    Supply either one path with a disk budget or an ordered collection of
    path settings with at most one writable path. Reads search RAM first
    and then disk in the configured order. A writable LRU path receives
    spills. A warmup path writes newly computed disk-eligible values
    directly. Use the same disk budget for concurrent writers to that path.

    Each path stores trusted Python preparations and requires an
    owner-controlled directory with POSIX file locks.

    Args:
        path: Single disk path with LRU retention.
        max_disk_bytes: Serialized byte budget for the single-path form.
        max_bytes: RAM byte budget per instance, defaulting to 4 GB.
        paths: Disk path settings in lookup order.
    """

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        max_disk_bytes: int | None = None,
        max_bytes: int = _DEFAULT_RAM_BYTES,
        paths: Iterable[DiskCachePath] | None = None,
    ):
        if os.name != "posix":
            raise NotImplementedError("DiskCache requires POSIX file locks")
        super().__init__(max_bytes)
        if paths is None:
            if path is None:
                raise ValueError("Provide a single cache path or an ordered collection of paths")
            settings = DiskCachePath(path=path, max_disk_bytes=max_disk_bytes, retention="lru")
            paths = (settings,)
        elif path is not None or max_disk_bytes is not None:
            raise ValueError("Use either a single path with max_disk_bytes or paths")

        settings_by_path = {}
        for settings in paths:
            if not isinstance(settings, DiskCachePath):
                raise TypeError("paths must contain DiskCachePath values")
            if settings.path in settings_by_path:
                raise ValueError(f"Duplicate disk cache path: {settings.path}")
            settings_by_path[settings.path] = settings
        if not settings_by_path:
            raise ValueError("Provide at least one disk cache path")
        writable = [settings.path for settings in settings_by_path.values() if settings.retention != "readonly"]
        if len(writable) > 1:
            raise ValueError("DiskCache accepts at most one writable path")
        self.directory = writable[0] if writable else None
        model_directories = _model_directories()
        self._directories = {
            path: _DiskCacheDirectory(settings, model_directories) for path, settings in settings_by_path.items()
        }
        self._write_directory = self._directories.get(self.directory)

    @property
    def max_disk_bytes(self) -> int | None:
        """Serialized byte budget for the write path, if configured."""
        return None if self._write_directory is None else self._write_directory.max_disk_bytes

    @property
    def disk_size_bytes(self) -> int:
        """Observed bytes in published entries at the write path."""
        return 0 if self._write_directory is None else self._write_directory.disk_size_bytes

    def clear_disk_cache(
        self,
        *,
        path: str | Path | None = None,
        entry_names: str | Iterable[str] | None = None,
    ) -> None:
        """Clear disk entries at the selected path after its workers finish.

        The default is the writable path. Readonly paths reject removal.
        Pass one entry name or an iterable of names to clear only preparations
        with those names across model revisions. An empty iterable is a no-op.
        With no selection, remove the whole dedicated directory and reopen
        the cache to use that path again. Selective clearing covers files in
        the current layout. Existing RAM entries stay live.
        """
        directory = self._write_directory if path is None else self._directory_for(path)
        if directory is None:
            raise ValueError("DiskCache has no writable path to clear")
        if isinstance(entry_names, str):
            entry_names = (entry_names,)
        if entry_names is not None:
            entry_names = tuple(entry_names)
            if any(not isinstance(name, str) or _ENTRY_NAME.fullmatch(name) is None for name in entry_names):
                raise ValueError("Invalid cache entry name")
        directory.clear_disk_cache(entry_names)

    def _directory_for(self, path):
        resolved = Path(path).expanduser().resolve()
        directory = self._directories.get(resolved)
        if directory is None:
            raise ValueError(f"Unknown disk cache path: {resolved}")
        return directory

    def _load(self, key):
        if key[0] in _DISK_POLICIES:
            for directory in self._directories.values():
                value = directory._load(key)
                if value is not _MISS:
                    return value
        return _MISS

    def _store(self, key, value):
        directory = self._write_directory
        if directory is not None and directory.retention == "warmup" and key[0] in _DISK_POLICIES:
            self._spill(key, value)
            return
        super()._store(key, value)

    def _spill(self, key, value):
        if self._write_directory is None:
            return
        if any(
            directory._contains(key)
            for directory in self._directories.values()
            if directory is not self._write_directory
        ):
            return
        self._write_directory._spill(key, value)
