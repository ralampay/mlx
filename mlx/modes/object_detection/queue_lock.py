"""Exclusive local locks for detection queues."""

from contextlib import contextmanager

from mlx.core.exceptions import MLXUserError


@contextmanager
def queue_lock(path):
    try:
        import fcntl
    except ImportError as exc:
        raise MLXUserError("Local queues require POSIX file locking. Use a POSIX host.") from exc
    try:
        handle = path.open("a")
    except OSError as exc:
        raise MLXUserError(f"Cannot open queue lock {path}: {exc}") from exc
    with handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise MLXUserError(f"Queue is already running: {path}") from exc
        except OSError as exc:
            raise MLXUserError(f"Cannot lock {path}: {exc}") from exc
        yield
