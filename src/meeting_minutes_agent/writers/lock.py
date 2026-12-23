"""会议目录文件锁"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

try:
    from filelock import FileLock, Timeout

    HAS_FILELOCK = True
except ImportError:
    HAS_FILELOCK = False
    FileLock = None  # type: ignore
    Timeout = Exception  # type: ignore


class MeetingLock:
    def __init__(self, meeting_dir: Path, timeout: float = 0):
        self.lock_path = meeting_dir / ".lock"
        self.timeout = timeout

    @contextmanager
    def acquire(self):
        if not HAS_FILELOCK:
            raise RuntimeError("filelock 未安装。请运行: pip install filelock")

        lock = FileLock(str(self.lock_path), timeout=self.timeout)  # type: ignore[operator]
        try:
            lock.acquire()
            yield lock
        except Timeout:
            raise RuntimeError(f"会议目录正在处理中: {self.lock_path}")
        finally:
            if lock.is_locked:
                lock.release()
