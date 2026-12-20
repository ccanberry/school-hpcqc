"""Machine load for the GUI: CPU (total and per core), RAM, GPU utilisation / memory / temperature / power, and the
hpcqc processes (runs started from the GUI or from a terminal), sampled once per second in a background thread."""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from collections import deque

GPU_QUERY = "index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw"


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def gpu_sample():
    """[{index, name, util, mem_used_mb, mem_total_mb, temp_c, power_w}] from nvidia-smi ([] without a GPU)."""
    if shutil.which("nvidia-smi") is None:
        return []
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={GPU_QUERY}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
        ).stdout
    except Exception:  # noqa: BLE001
        return []
    gpus = []
    for line in out.strip().splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) < 7:
            continue
        gpus.append(
            {
                "index": int(_num(f[0]) or 0),
                "name": f[1],
                "util": _num(f[2]),
                "mem_used_mb": _num(f[3]),
                "mem_total_mb": _num(f[4]),
                "temp_c": _num(f[5]),
                "power_w": _num(f[6]),
            }
        )
    return gpus


def gpu_processes():
    """{pid: used GPU memory in MB} (empty under WSL, where the driver does not report processes)."""
    if shutil.which("nvidia-smi") is None:
        return {}
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
        ).stdout
    except Exception:  # noqa: BLE001
        return {}
    res = {}
    for line in out.strip().splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) == 2 and f[0].isdigit():
            res[int(f[0])] = _num(f[1])
    return res


def _describe(cmd: list[str]) -> str | None:
    """A short label for an hpcqc process ('run configs/x.yaml', 'try adapt_qaoa', 'run worker'), else None."""
    s = " ".join(cmd)
    if not cmd or "hpcqc" not in s or "hpcqc.gui" in s or " gui" in s or os.path.basename(cmd[0]) in ("uv", "uvx"):
        return None
    for i, c in enumerate(cmd):
        if c.endswith("hpcqc") or c == "hpcqc.cli":
            rest = [a for a in cmd[i + 1 :] if not a.startswith("-")][:2]
            return " ".join(rest) or "hpcqc"
    return "hpcqc " + os.path.basename(cmd[-1]) if cmd else None


class SystemSampler:
    def __init__(self, interval_s: float = 1.0, keep: int = 600):
        self.dt = interval_s
        self.history = deque(maxlen=keep)
        self.latest: dict = {}
        self._procs: dict = {}
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.me = os.getpid()

    def _hpcqc_processes(self):
        import psutil

        seen, out = set(), []
        gp = gpu_processes()
        for p in psutil.process_iter(["pid", "cmdline", "ppid"]):
            try:
                cmd = p.info["cmdline"] or []
                label = _describe(cmd)
                if label is None or p.info["pid"] == self.me:
                    continue
                pid = p.info["pid"]
                seen.add(pid)
                proc = self._procs.get(pid)
                if proc is None:
                    proc = self._procs[pid] = p
                    proc.cpu_percent(None)  # first call primes the counter
                    cpu = 0.0
                else:
                    cpu = proc.cpu_percent(None)
                out.append(
                    {
                        "pid": pid,
                        "ppid": p.info["ppid"],
                        "label": label,
                        "cpu": round(cpu, 1),
                        "rss_mb": round(proc.memory_info().rss / 2**20, 1),
                        "gpu_mem_mb": gp.get(pid),
                        "since_s": round(time.time() - proc.create_time(), 1),
                    }
                )
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
        for pid in list(self._procs):
            if pid not in seen:
                self._procs.pop(pid, None)
        return out

    def sample(self) -> dict:
        import psutil

        per = psutil.cpu_percent(None, percpu=True)
        vm = psutil.virtual_memory()
        gpus = gpu_sample()
        s = {
            "t": round(time.time(), 2),
            "cpu": round(sum(per) / max(len(per), 1), 1),
            "cpu_per_core": [round(x) for x in per],
            "mem_used_gb": round((vm.total - vm.available) / 2**30, 2),
            "mem_total_gb": round(vm.total / 2**30, 2),
            "load": [round(x, 2) for x in os.getloadavg()] if hasattr(os, "getloadavg") else None,
            "gpus": gpus,
            "procs": self._hpcqc_processes(),
        }
        return s

    def _loop(self):
        import psutil

        psutil.cpu_percent(None, percpu=True)
        while not self._stop.is_set():
            try:
                s = self.sample()
            except Exception as e:  # noqa: BLE001 - the sampler never takes the server down
                s = {"t": time.time(), "error": str(e)}
            with self._lock:
                self.latest = s
                g = (s.get("gpus") or [{}])[0]
                self.history.append(
                    {
                        "t": s["t"],
                        "cpu": s.get("cpu"),
                        "mem": s.get("mem_used_gb"),
                        "gpu": g.get("util"),
                        "vram": g.get("mem_used_mb"),
                    }
                )
            self._stop.wait(self.dt)

    def start(self):
        threading.Thread(target=self._loop, daemon=True, name="hpcqc-system").start()
        return self

    def stop(self):
        self._stop.set()

    def snapshot(self, since: float = 0.0) -> dict:
        with self._lock:
            return {**self.latest, "history": [h for h in self.history if h["t"] > since]}
