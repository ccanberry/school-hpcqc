"""Detached run wrapper for GUI jobs (used on Windows and macOS; Linux uses the equivalent `setsid --fork sh -c` line).

    python -m hpcqc.gui.jobwrap BASE CMD [ARGS...]

Writes BASE.pid (this process), runs CMD with its output appended to BASE.log, then writes CMD's exit code to
BASE.rc. The GUI server starts this process detached from itself, so a server restart does not end the run, and a
restarted server re-attaches by reading BASE.pid / BASE.rc (gui/server.py: Job, attach_running).
"""

from __future__ import annotations

import os
import subprocess
import sys


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    base, cmd = argv[0], argv[1:]
    with open(base + ".pid", "w", encoding="utf-8") as f:
        f.write(str(os.getpid()))
    with open(base + ".log", "a", buffering=1, encoding="utf-8", errors="replace") as log:
        try:
            rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
        except OSError as e:
            log.write(f"could not start {cmd[0]}: {e}\n")
            rc = 127
    with open(base + ".rc", "w", encoding="utf-8") as f:
        f.write(str(rc))
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
