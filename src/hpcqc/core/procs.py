"""How child processes are started: fork on Linux, spawn on macOS and Windows.

Windows has no fork; on macOS a forked child can crash inside the system libraries (Accelerate, Objective-C), which is
why Python itself defaults to spawn there. A spawned child imports the package afresh, so the target must be a
module-level function and its arguments picklable. HPCQC_START_METHOD=spawn tests that path on Linux."""

from __future__ import annotations

import multiprocessing as mp
import os
import sys


def context():
    return mp.get_context(os.environ.get("HPCQC_START_METHOD") or ("fork" if sys.platform == "linux" else "spawn"))
