"""CPU / memory / GPU sampling thread (psutil + nvidia-smi), attached to the run JSON."""

from __future__ import annotations

import shutil
import subprocess
import threading
import time


class Monitor:
    def __init__(self, interval_s=0.5):
        self.dt = interval_s
        self.samples = []
        self._stop = threading.Event()
        self._gpu = shutil.which("nvidia-smi") is not None

    def _gpu_sample(self):
        try:
            out = (
                subprocess.run(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True,
                    text=True,
                    timeout=2,
                )
                .stdout.strip()
                .split("\n")[0]
            )
            u, m = (float(x) for x in out.split(","))
            return u, m
        except Exception:
            return None, None

    def _loop(self):
        import psutil

        proc = psutil.Process()
        t0 = time.time()
        while not self._stop.is_set():
            s = {
                "t": round(time.time() - t0, 3),
                "cpu": psutil.cpu_percent(None),
                "rss_mb": round(proc.memory_info().rss / 2**20, 1),
            }
            if self._gpu:
                s["gpu_util"], s["gpu_mem_mb"] = self._gpu_sample()
            self.samples.append(s)
            self._stop.wait(self.dt)

    def start(self):
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()
        return self

    def stop(self):
        self._stop.set()
        self._t.join(timeout=2)
        peak = max((s["rss_mb"] for s in self.samples), default=None)
        return {"interval_s": self.dt, "peak_rss_mb": peak, "samples": self.samples}
