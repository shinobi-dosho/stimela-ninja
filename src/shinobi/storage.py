"""Shared-filesystem publication and mutable-metadata transactions.

Immutable records -- worker and submission observations, launch handles and
run manifests -- use atomic no-clobber publication through
:func:`publish_new_file`; mutable cache indexes and snapshot journals use
:class:`JsonFileStore`.  Both routes share the durability primitive here, but
only mutable metadata takes a short-lived transaction lock.
:class:`SharedFileLock` uses the same verified primitive for the few
operations that must exclude a peer across a longer critical section. Neither
lock is ownership of scientific data a step may mutate.

The transaction contract requires 64-bit Linux open-file-description locks
which conflict with the POSIX locks used by NFSv4, plus atomic same-directory
``os.replace`` and honoured file/directory ``fsync``.  System-call failures are
fatal before the log commit rather than silently weakening the contract; a
compatibility-view refresh failure after commit is only a warning. A local
process cannot prove that a remote node observes its locks, so supported
deployments must run the physical cross-node probe in
``tests/slurm_physical/run_m2.py``.
"""

from __future__ import annotations

import fcntl
import errno
import hashlib
import json
import os
import platform
import stat
import struct
import sys
import threading
import time
import warnings
from copy import deepcopy
from collections.abc import Callable
from pathlib import Path
from typing import Any, BinaryIO, Literal, TypeVar
from uuid import uuid4


class SharedStorageError(RuntimeError):
    """A required shared-storage locking or durability operation failed."""


class SharedLockMissingError(SharedStorageError):
    """A lock that must already exist does not."""


T = TypeVar("T")

_FLOCK_FORMAT = "hhqqi4x"
_F_OFD_SETLK = getattr(fcntl, "F_OFD_SETLK", None)
_F_OFD_SETLKW = getattr(fcntl, "F_OFD_SETLKW", None)
_open_lock_fds: set[int] = set()
_open_lock_fds_guard = threading.Lock()


def ofd_lock(fd: int, lock_type: int, *, blocking: bool = True) -> None:
    """Take or release a Linux open-file-description lock over all bytes.

    OFD locks conflict with ordinary POSIX locks used by NFSv4, but are owned
    by this open file description: independently opened stores in one process
    exclude each other, and closing an unrelated descriptor cannot release a
    transaction.  The explicit ABI check fails closed on unsupported builds.
    """
    if sys.platform != "linux" or struct.calcsize(_FLOCK_FORMAT) != 32 or struct.calcsize("P") != 8:
        raise SharedStorageError("shared metadata transactions require the 64-bit Linux OFD-lock ABI")
    commands = (_F_OFD_SETLK, _F_OFD_SETLKW)
    if None in commands:
        # python-build-standalone 3.13 in the supported uv environment omits
        # these constants even though its Linux kernel implements them. Linux
        # UAPI values 37/38 are admitted only for the two 64-bit architectures
        # exercised here; every other ABI fails closed above/below.
        if platform.machine().lower() not in {"x86_64", "amd64", "aarch64", "arm64"}:
            raise SharedStorageError("this Python omits OFD-lock constants and its Linux architecture is not a verified fallback")
        commands = (37, 38)
    command = commands[1] if blocking and lock_type != fcntl.F_UNLCK else commands[0]
    lock = struct.pack(_FLOCK_FORMAT, lock_type, os.SEEK_SET, 0, 0, 0)
    fcntl.fcntl(fd, command, lock)


def lock_held(path: Path) -> bool | None:
    """Whether a process holds the lock file at `path`, shared or exclusive.

    Never waits and never creates the file. None means it cannot be told: the
    file is missing or cannot be opened for writing, or the filesystem refused
    the probe. An answer of False is taken by holding the lock for an instant.
    """
    try:
        fd = os.open(path, os.O_RDWR)
    except OSError:
        return None
    try:
        try:
            ofd_lock(fd, fcntl.F_WRLCK, blocking=False)
        except BlockingIOError:
            return True
        ofd_lock(fd, fcntl.F_UNLCK, blocking=False)
        return False
    except (OSError, SharedStorageError):
        return None
    finally:
        os.close(fd)


def _before_fork() -> None:
    _open_lock_fds_guard.acquire()


def _after_fork_parent() -> None:
    _open_lock_fds_guard.release()


def _after_fork_child() -> None:
    # OFD locks follow the open description across fork. Drop the child's
    # copies so it cannot accidentally prolong a lock owned by the parent.
    for fd in _open_lock_fds:
        try:
            os.close(fd)
        except OSError:
            pass
    _open_lock_fds.clear()
    _open_lock_fds_guard.release()


os.register_at_fork(before=_before_fork, after_in_parent=_after_fork_parent, after_in_child=_after_fork_child)


def sync_directory_chain(path: Path) -> None:
    """Fsync a directory and every entry that makes it reachable.

    Shared storage is often reached through a symlink, so both the resolved
    ancestry and the spelling supplied by the caller are covered.  This is
    shared with immutable worker-record publication.
    """
    path = path.absolute()
    resolved = path.resolve()
    for parent in dict.fromkeys((resolved, *resolved.parents, path, *path.parents)):
        directory = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


def sync_directory(path: Path) -> None:
    """Fsync exactly one directory containing a created/replaced entry."""
    directory = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def publish_new_file(
    path: Path,
    write: Callable[[BinaryIO], object],
    *,
    durability: Literal["ancestry", "parent"] = "ancestry",
    exclusive_fallback: bool = False,
    mode: int = 0o600,
) -> Path:
    """Publish a new, complete, fsynced file at ``path``; never replace an entry.

    ``write`` fills a temporary in the same directory, which is flushed and
    fsynced, then hard-linked to ``path``. ``os.link`` refuses an existing
    entry, so ``FileExistsError`` propagates and the existing file is left
    alone; readers never see a partial final file. The temporary is always
    removed. A crash before the link leaves no record, never an inferred one.

    ``durability`` chooses which directory entries are made durable, and how
    the parent is created:

    ``"ancestry"`` (immutable worker and submission records)
        Parents are created as needed, and after the link the parent and
        every ancestor, resolved and as spelled, is fsynced
        (:func:`sync_directory_chain`), so shared storage reached through a
        symlink cannot lose the entry.
    ``"parent"`` (launch handles and run manifests)
        Parents are created by :func:`_ensure_directory`, which syncs only
        the entries it creates, and after the link only the leaf parent is
        fsynced. Ancestors such as a ``0711`` home directory are never
        opened, since opening one for an fsync would fail.

    Either way a sync failure after the link propagates: the record is then
    visible but its durability is uncertain, and a retry still cannot
    replace it.

    ``exclusive_fallback`` is for local records only (it requires
    ``durability="parent"``). On a filesystem without hard links
    (``EPERM``/``ENOTSUP``/``EOPNOTSUPP``) it creates ``path`` itself with
    ``O_CREAT|O_EXCL`` -- still no-replace -- and unlinks that file, which
    this call created, if writing it fails. A reader racing that route may
    see an incomplete file. Worker records never fall back: their
    shared-storage contract requires the link.

    ``mode`` is the permission requested for the new file before the umask.
    """
    if durability not in ("ancestry", "parent"):
        raise ValueError(f"unknown durability {durability!r}")
    if exclusive_fallback and durability != "parent":
        raise ValueError("only durability='parent' records may fall back to an exclusive create")
    if durability == "ancestry":
        path.parent.mkdir(parents=True, exist_ok=True)
    else:
        _ensure_directory(path.parent)
    temporary = path.parent / f".record-{uuid4().hex}"
    _write_new(temporary, write, mode)
    try:
        try:
            os.link(temporary, path)  # atomic no-clobber publication
        except OSError as exc:
            if not exclusive_fallback or exc.errno not in (errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP):
                raise
            _write_new(path, write, mode)
    finally:
        os.unlink(temporary)
    if durability == "ancestry":
        sync_directory_chain(path.parent)
    else:
        sync_directory(path.parent)
    return path


def open_regular_file(path: Path, *, follow_symlinks: bool = False) -> BinaryIO:
    """Open ``path`` for reading only if it is a regular file, without blocking.

    For files another user of the shared storage may have planted or
    replaced. ``O_NONBLOCK`` means opening a FIFO returns instead of waiting
    for a writer, and the type is checked on the open descriptor, so the
    file checked is the file read. Anything but a regular file raises
    ``ValueError``; a symlink as the last component raises ``OSError``
    (``ELOOP``) unless ``follow_symlinks``, which is for a path the operator
    typed. A missing file is ``FileNotFoundError``, as for ``open``.
    """
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    if not follow_symlinks:
        flags |= getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"{path} is not a regular file")
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def read_regular_file(path: Path, *, limit: int, follow_symlinks: bool = False) -> tuple[bytes, os.stat_result]:
    """The contents of a regular file of at most ``limit`` bytes, and the
    stat of the very file that was read.

    Opened by :func:`open_regular_file`. A larger file raises ``ValueError``
    before its contents are kept; the limit is enforced on the read itself,
    so a file growing meanwhile is refused too.
    """
    with open_regular_file(path, follow_symlinks=follow_symlinks) as stream:
        info = os.fstat(stream.fileno())
        payload = stream.read(limit + 1) if info.st_size <= limit else b""
    if info.st_size > limit or len(payload) > limit:
        raise ValueError(f"{path} is larger than the {limit} bytes allowed")
    return payload, info


def _write_new(path: Path, write: Callable[[BinaryIO], object], mode: int) -> None:
    """Create ``path`` exclusively, fill it with ``write`` and fsync it.

    If anything fails after the exclusive create, the file is removed before
    the error propagates: ``O_EXCL`` made that inode this call's own, so
    removing it can never discard a peer's record. A failed create (an
    existing entry included) removes nothing.
    """
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, mode)
    try:
        with os.fdopen(fd, "wb") as stream:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        os.unlink(path)
        raise


def _ensure_directory(path: Path) -> None:
    """Create ``path`` durably, syncing only entries created by this call."""
    missing: list[Path] = []
    current = path
    while not current.exists():
        missing.append(current)
        if current.parent == current:
            break
        current = current.parent
    for directory in reversed(missing):
        try:
            directory.mkdir()
        except FileExistsError:
            continue
        sync_directory(directory.parent)


def ensure_directory(path: Path) -> None:
    """Create ``path`` and any missing parents, fsyncing the parent of each
    directory this call creates and nothing else.

    For a caller that must create a record's directory before publishing
    into it with ``durability="parent"``: that publication syncs only what
    it creates itself, so a directory made beforehand by a plain ``mkdir``
    would never have its entry made durable.
    """
    _ensure_directory(path)


class JsonFileStore:
    """One backward-compatible JSON object with serialized transactions.

    A persistent sibling ``.lock`` file is record-locked before every logged
    read or read-modify-write transaction. A read-only legacy JSON file with no
    sidecar can still be inspected without creating one. The lock must never be unlinked: replacing a
    lock inode while another process still holds it would create two lock
    domains.  The same inode carries an append-only, checksummed transaction
    log.  This is load-bearing on an NFS server whose local clients may reopen
    a stale pathname even after a remote atomic replacement.

    The first record is a full snapshot; later records contain top-level sets
    and deletes.  A partial trailing record is ignored after interruption,
    while corruption of a newline-terminated record is fatal.  After logging
    the commit, the ordinary JSON file is refreshed through an ``O_EXCL``
    random temporary, so equal PIDs on different nodes cannot select the same
    name.  Readers replay the log over that materialized view; replacement is
    therefore compatibility and convenience, not the commit point.

    The JSON payload and target filename are unchanged, so a legacy store is
    imported by the first update. That upgrade is one-way: after the log has
    been created, every writer must use this protocol. A pre-M2 writer cannot
    participate in its lock and its direct JSON replacement is intentionally
    ignored rather than allowed to overwrite committed log state.
    """

    def __init__(self, path: Path, *, lock_timeout: float = 60.0):
        self.path = path
        self.lock_path = path.with_name(path.name + ".lock")
        self.lock_timeout = lock_timeout

    def _read_base_unlocked(self) -> dict[str, Any]:
        if not self.path.exists():
            return {}
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SharedStorageError(f"cannot read materialized transaction view {self.path}: {exc}") from exc

    def _read_unlocked(self, fd: int) -> tuple[dict[str, Any], bool, int]:
        size = os.fstat(fd).st_size
        chunks = []
        offset = 0
        while offset < size:
            chunk = os.pread(fd, size - offset, offset)
            if not chunk:
                break
            chunks.append(chunk)
            offset += len(chunk)
        raw = b"".join(chunks)
        if not raw:
            return self._read_base_unlocked(), False, 0
        # Every non-empty log begins with a full snapshot. Do not consult the
        # compatibility JSON at all after upgrade: it may lag a committed log,
        # be absent/read-only, or have been replaced by an unsafe old writer.
        data: dict[str, Any] = {}
        lines = raw.splitlines(keepends=True)
        complete = lines if lines[-1].endswith(b"\n") else lines[:-1]
        committed_size = sum(map(len, complete))
        for index, line in enumerate(complete, 1):
            try:
                expected, payload = line[:-1].split(b" ", 1)
                if hashlib.sha256(payload).hexdigest().encode() != expected:
                    raise ValueError("checksum mismatch")
                record = json.loads(payload)
                if record.get("version") != 1:
                    raise ValueError(f"unsupported version {record.get('version')!r}")
                if "snapshot" in record:
                    data = record["snapshot"]
                else:
                    for key in record["delete"]:
                        data.pop(key, None)
                    data.update(record["set"])
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise SharedStorageError(f"corrupt committed transaction {index} in {self.lock_path}: {exc}") from exc
        return data, bool(complete), committed_size

    def _register_fd(self, flags: int, mode: int = 0o666) -> int:
        with _open_lock_fds_guard:
            fd = os.open(self.lock_path, flags, mode)
            _open_lock_fds.add(fd)
        return fd

    def _acquire(self, fd: int, lock_type: int) -> None:
        deadline = time.monotonic() + self.lock_timeout
        while True:
            try:
                ofd_lock(fd, lock_type, blocking=False)
                return
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN):
                    raise
                if time.monotonic() >= deadline:
                    raise SharedStorageError(
                        f"timed out after {self.lock_timeout:g}s waiting for transaction lock {self.lock_path}; the holder may be stalled or disconnected from shared storage"
                    ) from exc
                time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))

    def _open_and_lock(self, operation: int, *, create: bool = True) -> int | None:
        """Open and lock the sidecar. None if it is missing and the lock is
        shared or `create` is false: then nothing is created."""
        try:
            if operation == fcntl.LOCK_SH or not create:
                try:
                    fd = self._register_fd(os.O_RDONLY if operation == fcntl.LOCK_SH else os.O_RDWR)
                except FileNotFoundError:
                    return None
            else:
                _ensure_directory(self.path.parent)
                try:
                    fd = self._register_fd(os.O_RDWR)
                except FileNotFoundError:
                    try:
                        fd = self._register_fd(os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o666)
                    except FileExistsError:
                        fd = self._register_fd(os.O_RDWR)
            try:
                self._acquire(fd, fcntl.F_RDLCK if operation == fcntl.LOCK_SH else fcntl.F_WRLCK)
                if operation == fcntl.LOCK_EX:
                    # The persistent inode is part of the protocol. Sync its
                    # immediate parent before every commit, so even recovery
                    # after an earlier creation-sync failure cannot use an
                    # entry whose durability was never established.
                    sync_directory(self.lock_path.parent)
            except BaseException:
                self._close(fd)
                raise
            return fd
        except SharedStorageError:
            raise
        except OSError as exc:
            raise SharedStorageError(f"cannot establish transaction lock {self.lock_path}: {exc}") from exc

    @staticmethod
    def _close(fd: int) -> None:
        with _open_lock_fds_guard:
            try:
                os.close(fd)
            except OSError as exc:
                # Closing releases the OFD lock. Do not report a committed
                # transaction as failed if close itself reports an error.
                warnings.warn(f"could not close transaction descriptor {fd}: {exc}", RuntimeWarning, stacklevel=2)
            finally:
                _open_lock_fds.discard(fd)

    @classmethod
    def _unlock(cls, fd: int) -> None:
        # An OFD lock is released by closing its last descriptor. Avoid a
        # separate post-commit unlock syscall whose failure could falsely
        # report an already durable transaction as failed.
        cls._close(fd)

    def read(self) -> dict[str, Any]:
        """Return one committed version under a shared process/node lock."""
        # Preserve the old miss behaviour: merely checking an unused cache
        # does not create its directory or lock sidecar.
        if not self.path.parent.exists():
            return {}
        fd = self._open_and_lock(fcntl.LOCK_SH)
        if fd is None:
            # A legacy/read-only cache has no sidecar yet. Read it without
            # creating anything, then retry under the lock if a writer raced
            # us through the one-way upgrade.
            data = self._read_base_unlocked()
            if self.lock_path.exists():
                return self.read()
            return data
        try:
            try:
                data, _logged, _committed_size = self._read_unlocked(fd)
            except OSError as exc:
                raise SharedStorageError(f"cannot read transaction store {self.path}: {exc}") from exc
            return data
        finally:
            self._unlock(fd)

    def update(self, mutate: Callable[[dict[str, Any]], T]) -> T:
        """Apply ``mutate`` and commit its resulting in-place JSON update.

        The callback runs while the open-description lock excludes both local
        threads and remote processes. If it raises, no commit is attempted.
        """
        fd = self._open_and_lock(fcntl.LOCK_EX)
        assert fd is not None
        try:
            self._cleanup_temporaries_unlocked()
            try:
                data, logged, committed_size = self._read_unlocked(fd)
            except OSError as exc:
                raise SharedStorageError(f"cannot read transaction store {self.path}: {exc}") from exc
            before = deepcopy(data)
            result = mutate(data)
            changed = {key: value for key, value in data.items() if key not in before or before[key] != value}
            deleted = [key for key in before if key not in data]
            if not changed and not deleted:
                return result
            try:
                if committed_size != os.fstat(fd).st_size:
                    os.ftruncate(fd, committed_size)
            except OSError as exc:
                raise SharedStorageError(f"cannot prepare transaction log {self.lock_path}: {exc}") from exc
            record = {"version": 1, "set": changed, "delete": deleted} if logged else {"version": 1, "snapshot": data}
            self._append_unlocked(fd, record, committed_size)
            try:
                self._write_unlocked(data)
            except OSError as exc:
                # The fsynced log is already the commit point. Reporting
                # failure here would invite a retry after a successful commit.
                warnings.warn(
                    f"committed {self.lock_path}, but could not refresh compatibility view {self.path}: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
            return result
        finally:
            self._unlock(fd)

    def _append_unlocked(self, fd: int, record: dict[str, Any], rollback_offset: int) -> None:
        payload = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
        line = hashlib.sha256(payload).hexdigest().encode() + b" " + payload + b"\n"
        try:
            os.lseek(fd, 0, os.SEEK_END)
            view = memoryview(line)
            while view:
                written = os.write(fd, view)
                if written == 0:
                    raise OSError("zero-byte transaction write")
                view = view[written:]
            os.fsync(fd)
        except OSError as exc:
            # Best-effort rollback makes ordinary write/fsync failures retain
            # the documented no-commit-on-error contract. If rollback itself
            # fails, say explicitly that the outcome cannot be determined.
            try:
                os.ftruncate(fd, rollback_offset)
                os.fsync(fd)
            except OSError as rollback_exc:
                raise SharedStorageError(f"transaction commit failed for {self.lock_path}, and rollback also failed; outcome is unknown: {rollback_exc}") from exc
            raise SharedStorageError(f"transaction was not committed to {self.lock_path}: {exc}") from exc

    def _write_unlocked(self, data: dict[str, Any]) -> None:
        payload = json.dumps(data)
        temporary = self.path.with_name(f".{self.path.name}.{uuid4().hex}.tmp")
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
            sync_directory(self.path.parent)
        finally:
            temporary.unlink(missing_ok=True)

    def _cleanup_temporaries_unlocked(self) -> None:
        """Remove leftovers from writers that died while holding this lock."""
        for temporary in self.path.parent.glob(f".{self.path.name}.*.tmp"):
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass
            except OSError as exc:
                warnings.warn(f"could not remove stale transaction temporary {temporary}: {exc}", RuntimeWarning, stacklevel=2)

    def reset(self, cleanup: Callable[[], None] | None = None) -> None:
        """Clear this store while preserving its persistent lock inode.

        Used by administrative cleanup. The materialized view is removed
        first; truncating and syncing the held log is the empty-state commit.
        A process that later updates the store reuses this same lock domain.
        Corrupt log contents do not prevent an explicit reset.
        """
        fd = self._open_and_lock(fcntl.LOCK_EX)
        assert fd is not None
        try:
            try:
                try:
                    self.path.unlink()
                except FileNotFoundError:
                    pass
                else:
                    sync_directory(self.path.parent)
                os.ftruncate(fd, 0)
                os.fsync(fd)
            except OSError as exc:
                raise SharedStorageError(f"cannot reset transaction store {self.path}: {exc}") from exc
            # Empty metadata is already committed. Payload cleanup follows so
            # an interruption can leave only harmless orphan payloads, never
            # a journal that names state cleanup already removed.
            if cleanup is not None:
                try:
                    cleanup()
                except OSError as exc:
                    raise SharedStorageError(f"metadata reset committed for {self.path}, but payload cleanup failed: {exc}") from exc
            self._cleanup_temporaries_unlocked()
        finally:
            self._unlock(fd)


def publish_directory(source: Path, destination: Path) -> None:
    """Atomically publish a new directory, never replacing an existing entry.

    Linux renameat2 is required. An exists-check followed by rename cannot
    implement this contract: POSIX rename replaces an existing empty directory.
    Callers sync the contents before publishing; this syncs both parent entries.
    """
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    rename = getattr(libc, "renameat2", None)
    if rename is None:
        raise SharedStorageError("directory publication requires Linux renameat2(RENAME_NOREPLACE)")
    rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(source), -100, os.fsencode(destination), 1):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(destination))
    sync_directory(destination.parent)
    if source.parent != destination.parent:
        sync_directory(source.parent)


class SharedFileLock:
    """A persistent shared-filesystem lock held across a larger operation.

    ``JsonFileStore`` deliberately holds its lock only for one metadata
    transaction.  A recovery tree swap or a detached worker invocation needs
    the same physically-verified OFD lock semantics across a longer critical
    section.  This wrapper reuses the store's acquisition, timeout, fork and
    close discipline without creating a materialized JSON view.

    The ``.lock`` inode is part of the protocol and must never be unlinked.
    Construct a fresh instance for each acquisition.

    ``shared`` holders coexist and exclude only an exclusive one. A shared
    acquisition never creates the inode: one that is missing is an error,
    not an empty lock domain. ``create=False`` holds an exclusive one to the
    same rule, for a caller that may not mistake a lost lock for a free one.
    """

    def __init__(self, identity: Path, *, lock_timeout: float = 60.0, shared: bool = False, create: bool = True):
        self._store = JsonFileStore(identity, lock_timeout=lock_timeout)
        self._operation = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        self._create = create
        self.path = self._store.lock_path
        self._fd: int | None = None

    def acquire(self) -> None:
        if self._fd is not None:
            raise SharedStorageError(f"shared lock {self.path} is already held by this instance")
        fd = self._store._open_and_lock(self._operation, create=self._create)
        if fd is None:
            raise SharedLockMissingError(f"shared lock {self.path} does not exist")
        self._fd = fd

    def fileno(self) -> int:
        """The held lock's descriptor. A child given it holds the lock too:
        `release` only closes this process's copy."""
        if self._fd is None:
            raise SharedStorageError(f"shared lock {self.path} is not held by this instance")
        return self._fd

    def release(self) -> None:
        if self._fd is None:
            return
        fd, self._fd = self._fd, None
        self._store._unlock(fd)

    def __enter__(self) -> "SharedFileLock":
        self.acquire()
        return self

    def __exit__(self, _exc_type, _exc, _traceback) -> None:
        self.release()
