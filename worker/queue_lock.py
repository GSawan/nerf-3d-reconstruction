from contextlib import contextmanager
from pathlib import Path
import os


@contextmanager
def exclusive_jobs_directory(root: Path):
    """Only one API may own this local queue. OS releases the lock on exit."""
    with (root / ".queue.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Another Neo3D API owns this job directory.") from exc
        yield
