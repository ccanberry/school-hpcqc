"""Environment header printed by every benchmark (reproducibility: code state, versions, hardware, threads)."""

import os
import platform
import subprocess
import sys
import time


def header(title):
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    def sh(*cmd):
        try:
            return subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:
            return "?"

    import numpy
    import scipy

    try:
        import cupy

        cp = cupy.__version__
    except Exception:
        cp = "-"
    try:
        import psutil

        load = os.getloadavg()
        ram = round(psutil.virtual_memory().total / 2**30, 1)
    except Exception:
        load, ram = "?", "?"
    gpu = sh("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader")
    dirty = "dirty" if sh("git", "status", "--porcelain", "src/hpcqc") else "clean"
    print(f"# {title}")
    print(
        f"# date {time.strftime('%Y-%m-%d %H:%M:%S')}; git {sh('git', 'rev-parse', '--short', 'HEAD')} "
        f"(branch {sh('git', 'rev-parse', '--abbrev-ref', 'HEAD')}, src/hpcqc/ {dirty})"
    )
    print(f"# python {sys.version.split()[0]}; numpy {numpy.__version__}; scipy {scipy.__version__}; cupy {cp}")
    print(f"# {platform.platform()}; cores {os.cpu_count()}; RAM {ram} GB; GPU {gpu or '-'}; load avg {load}")
    print(
        f"# HPCQC_THREADS={os.environ.get('HPCQC_THREADS', '1')} HPCQC_DEVICE={os.environ.get('HPCQC_DEVICE', 'auto')}"
    )
    print(f"# command: {' '.join(sys.argv)}", flush=True)
