"""One holder of the GPU at a time, across processes: a lock file in the temporary folder of
the computer (all installations share one card).

A run whose state vector is on the GPU holds the lock while it runs; a Lie-algebra closure that wants to move from
the CPU to the GPU (dla/tracker.py) takes it only if it is free. So 16 parallel CPU runs never open 16 CUDA contexts
(6 at once crashed the laptop's driver). The operating system frees the lock when its process ends, however it ends.
"""

from __future__ import annotations

import os
import tempfile


class GpuLock:
    def __init__(self, path: str | None = None):
        self.path = str(path or os.path.join(tempfile.gettempdir(), "hpcqc-gpu.lock"))
        self._f = None

    @property
    def held(self) -> bool:
        return self._f is not None

    def try_acquire(self) -> bool:
        """Take the lock if it is free; never waits."""
        if self.held:
            return True
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        f = open(self.path, "a+b")
        try:
            if os.name == "nt":
                import msvcrt

                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            f.close()
            return False
        self._f = f
        return True

    def release(self):
        if self._f is not None:
            self._f.close()  # closing the file frees the lock
            self._f = None
