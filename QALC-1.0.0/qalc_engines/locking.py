"""Small standard-library advisory file lock for local QALC metadata writers.

The lock is cooperative: all QALC writers must use the same path. It is meant
for local project/store directories, not network filesystems or hostile users
with write access to the same directory.
"""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import stat
from typing import Iterator


class InterprocessLockError(RuntimeError):
    """Raised when a local QALC writer lock cannot be acquired safely."""


@contextmanager
def interprocess_file_lock(path: str | Path) -> Iterator[None]:
    """Acquire an exclusive advisory lock on one regular file across processes."""
    lock_path = Path(path)
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        if lock_path.is_symlink():
            raise InterprocessLockError("QALC lock path must not be a symlink")
        flags = os.O_CREAT | os.O_RDWR
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        descriptor = os.open(lock_path, flags, 0o600)
    except InterprocessLockError:
        raise
    except OSError as exc:
        raise InterprocessLockError(f"could not open QALC lock file: {exc}") from exc

    locked = False
    windows_lock = os.name == "nt"
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise InterprocessLockError("QALC lock path must be a regular file")

        if windows_lock:
            import msvcrt

            if os.fstat(descriptor).st_size == 0:
                os.lseek(descriptor, 0, os.SEEK_SET)
                os.write(descriptor, b"\0")
                os.fsync(descriptor)
            os.lseek(descriptor, 0, os.SEEK_SET)
            msvcrt.locking(descriptor, msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(descriptor, fcntl.LOCK_EX)
        locked = True
        yield
    except InterprocessLockError:
        raise
    except OSError as exc:
        raise InterprocessLockError(f"could not acquire QALC writer lock: {exc}") from exc
    finally:
        if locked:
            try:
                if windows_lock:
                    import msvcrt

                    os.lseek(descriptor, 0, os.SEEK_SET)
                    msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(descriptor, fcntl.LOCK_UN)
            finally:
                os.close(descriptor)
        else:
            os.close(descriptor)
