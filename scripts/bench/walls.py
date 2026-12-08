"""Wall study: where does each method stop fitting the laptop (RTX 4070 Laptop, 8 GB; 15 GB RAM)?

For every (lane, method) the problem size grows along a ladder. Each run gets a wall-clock cap (CPU-sized runs
--cap-cpu, GPU-sized runs --cap-gpu): the grow loop stops at the first step boundary after the cap (stop_reason
"time_limit"), and the driver kills the process at cap + grace if a single step runs past it. Every step is
written to <run>.json.partial, so a killed run still reports its steps and per-step times. The ladder for a method
stops at its first run that does not finish (time_limit, killed, error such as out-of-memory).

Scheduling (total budget: --deadline): each method is a chain of sizes; up to --workers chains of a lane run at
once, breadth first (the smallest open size first). Runs that use the GPU (d >= the auto-device threshold, and
every Family 4 adapter) need a file lock shared by all lanes, so a GPU run has the GPU to itself. No run starts
after the deadline, and caps are cut so no run ends after it.
No DLA and no metric rank (their walls are measured separately, P2), monitor every 2 s (RSS, GPU memory).

Output: results/walls/<lane>.jsonl (one summary line per run) + the run JSONs in results/walls/<lane>/.
Usage: python scripts/bench/walls.py --lane maxcut|molecule|tsp|search [--cap-cpu 900 --cap-gpu 600]
       [--workers 3] [--deadline "2026-12-08 06:50"] [--methods a,b]
"""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import tempfile
import threading
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from _env import header  # noqa: E402

GPU_MIN_QUBITS = 15  # auto device threshold d = 2^15 (FINDINGS 4)

LANES = {
    # weighted 3-regular MaxCut, calibration seed 1090
    "maxcut": dict(
        problems=[{"type": "maxcut", "n": n, "weighted": True, "seed": 1090} for n in range(6, 31, 2)],
        qubits=lambda p: p["n"],
        methods=[
            ("qaoa_layerwise", {}),
            ("adapt_qaoa", {"pool": "multi_qubit"}),
            ("dynamic_adapt_qaoa", {"pool": "multi_qubit"}),
            ("geo_adapt_diag", {"pool": "multi_qubit"}),
            ("geo_adapt", {"pool": "multi_qubit"}),
            ("pruned_adapt", {"pool": "multi_qubit"}),
            ("random_adapt", {"pool": "multi_qubit"}),
            ("falqon", {}),
            ("quantum_dropout", {}),
            ("tetris_adapt", {"pool": "multi_qubit"}),
            ("nova_adapt", {"pool": "multi_qubit"}),
        ],
    ),
    # molecules, STO-3G: H2 4, H4 8, LiH(2e,5o) 10, H6 12, BeH2 14, H8 16 qubits
    "molecule": dict(
        problems=[{"type": "molecule", "name": m} for m in ("H2", "H4", "LiH", "H6", "BeH2", "H8")],
        qubits=lambda p: {"H2": 4, "H4": 8, "LiH": 10, "H6": 12, "BeH2": 14, "H8": 16}[p["name"]],
        methods=[
            ("adapt_vqe", {"pool": "fermionic"}),
            ("qubit_adapt", {}),
            ("qeb_adapt", {}),
            ("ceo_adapt", {}),
            ("tetris_adapt", {"pool": "fermionic"}),
            ("nova_adapt", {"pool": "fermionic"}),
            ("pruned_adapt", {"pool": "fermionic"}),
            ("ha_adapt", {"pool": "fermionic"}),
            ("pect", {}),
            ("fqa", {}),
            ("hea_vqe", {}),
        ],
    ),
    # TSP in the feasible subspace: F = (n-1)! = 6, 24, 120, 720, 5040, 40320, 362880 (4..10 cities)
    "tsp": dict(
        problems=[{"type": "tsp", "encoding": "feasible", "cities": c, "seed": 1090} for c in range(4, 11)],
        qubits=lambda p: p["cities"] ** 2,  # one-hot qubits the feasible space stands for (label only)
        methods=[
            ("qaoa_layerwise", {}),
            ("adapt_qaoa", {"pool": "city"}),
            ("adapt_qaoa", {"pool": "pos"}),
            ("falqon", {}),
            ("geo_adapt", {"pool": "city"}),
        ],
    ),
    # Family 4 adapters (official code, own simulators), fixed evaluation budget, MaxCut ladder
    "search": dict(
        problems=[{"type": "maxcut", "n": n, "weighted": True, "seed": 1090} for n in range(6, 31, 2)],
        qubits=lambda p: p["n"],
        methods=[
            ("conditional_gqe", {"budget_evals": 2000}),
            ("evqe", {"budget_evals": 2000}),
            ("dqas", {"budget_evals": 2000}),
            ("quantumnas", {"budget_evals": 2000}),
            ("rl_qas", {"budget_evals": 2000}),
            ("gqe", {"budget_evals": 2000}),
        ],
    ),
}


# step caps raised so the 30-min wall, not the default p_max = 40 / 400 FALQON layers, ends a run
ADAPT_LIKE = {
    "qaoa_layerwise",
    "adapt_qaoa",
    "dynamic_adapt_qaoa",
    "geo_adapt",
    "geo_adapt_diag",
    "pruned_adapt",
    "random_adapt",
    "tetris_adapt",
    "nova_adapt",
    "adapt_vqe",
    "qubit_adapt",
    "qeb_adapt",
    "ceo_adapt",
    "ha_adapt",
}


def with_caps(method, params):
    if method in ADAPT_LIKE:
        return {**params, "p_max": 200}
    if method in ("falqon", "fqa"):
        return {**params, "layers": 2000, "stop_at_target": True}
    return params


def feasible_dim(p):
    import math

    return math.factorial(p["cities"] - 1)  # both orientations of each tour are basis states


def uses_gpu(lane, p):
    if lane == "search":  # the adapters' torch/JAX/Aer code uses CUDA at every size
        return True
    if lane == "tsp":
        return feasible_dim(p) >= 1 << GPU_MIN_QUBITS
    return LANES[lane]["qubits"](p) >= GPU_MIN_QUBITS


def summarize(js, status, wall, lane, p, method, params):
    steps = js.get("steps", []) if js else []
    fin = (js or {}).get("final") or {}
    mon = (js or {}).get("monitor") or {}
    gpu_mem = [s.get("gpu_mem_mb") for s in mon.get("samples", []) if s.get("gpu_mem_mb") is not None]
    last = steps[-1] if steps else {}
    return {
        "lane": lane,
        "method": method,
        "params": params,
        "problem": p,
        "qubits": LANES[lane]["qubits"](p),
        "d": (js or {}).get("problem", {}).get("d"),
        "status": status,
        "wall_s": round(wall, 1),
        "stop_reason": fin.get("stop_reason"),
        "steps": fin.get("steps", last.get("step")),
        "step_wall_s": [s.get("wall_s") for s in steps],
        "n_params": [s.get("n_params") for s in steps],
        "budget": [s.get("budget") for s in steps],
        "err": [(s.get("metrics") or {}).get("err") for s in steps],
        "r": [(s.get("metrics") or {}).get("r") for s in steps],
        "reached": fin.get("reached", any(s.get("reached") for s in steps)),
        "first_hit": fin.get("first_hit"),
        "peak_rss_mb": mon.get("peak_rss_mb"),
        "peak_gpu_mem_mb": max(gpu_mem) if gpu_mem else None,
        "device": (js or {}).get("backend", {}).get("device_used"),
        "extra": (last.get("extra") or {}) if lane == "search" else None,
        "load_avg": os.getloadavg(),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def run_case(lane, p, method, params, cap, grace, out_dir):
    cfg = {
        "name": f"walls_{lane}",
        "seeds_policy": "calib" if p.get("seed") else None,
        "problems": [p],
        "methods": [{"name": method, "params": params}],
        "optimizers": [{"name": "bfgs", "gtol": 1e-5, "maxiter": 500}],  # runner uses "none" where unused
        "backend": {"engine": "numpy", "device": "auto"},
        "budget": {"B": None, "max_wall_s": cap},
        "diagnostics": {
            "dla": {"enabled": False},
            "metric_rank": False,
            "monitor": {"enabled": True, "interval_s": 2.0},
        },
        "trace": {"verbosity": 1, "file": True},
        "output": {"dir": out_dir, "plots": False, "partial": True},
    }
    os.makedirs(out_dir, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump(cfg, f)
        path = f.name
    t0 = time.time()
    log = open(os.path.join(out_dir, "stdout.log"), "a")
    log.write(f"\n##### {method} {params} {p} {time.strftime('%H:%M:%S')} cap {cap:.0f}s\n")
    log.flush()
    proc = subprocess.Popen(
        [sys.executable, "-m", "hpcqc.cli", "run", path, "--jobs", "1"],
        cwd=ROOT,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        rc = proc.wait(timeout=cap + grace)
        status = "done" if rc == 0 else f"error(rc={rc})"
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, 9)
        proc.wait()
        status = "killed"
    wall = time.time() - t0
    os.unlink(path)
    js = None
    files = os.listdir(out_dir)
    for suffix in (".json", ".json.partial"):
        c = [x for x in files if x.endswith(suffix)]
        if c:
            try:
                js = json.load(open(os.path.join(out_dir, c[-1])))
            except Exception:
                pass
            break
    if js is None and status == "done":
        status = "error(no json)"
    if js and status == "done":
        if (js.get("final") or {}).get("stop_reason") == "time_limit":
            status = "time_limit"
        if js.get("steps") and (js["steps"][-1].get("extra") or {}).get("adapter_error"):
            status = "error(adapter)"
    rec = summarize(js, status, wall, lane, p, method, params)
    rec["cap_s"] = cap
    return rec


def key_of(method, params, p):
    return (method, json.dumps(params, sort_keys=True), json.dumps(p, sort_keys=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane", required=True, choices=list(LANES))
    ap.add_argument("--cap-cpu", type=float, default=900)
    ap.add_argument("--cap-gpu", type=float, default=600)
    ap.add_argument("--grace", type=float, default=120)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--deadline", default=None, help='"YYYY-mm-dd HH:MM" local time')
    ap.add_argument("--methods", default=None)
    ap.add_argument("--max-qubits", type=int, default=None)
    a = ap.parse_args()
    deadline = time.mktime(time.strptime(a.deadline, "%Y-%m-%d %H:%M")) if a.deadline else float("inf")
    header(
        f"walls lane={a.lane} cap_cpu={a.cap_cpu}s cap_gpu={a.cap_gpu}s grace={a.grace}s workers={a.workers} "
        f"deadline={a.deadline}"
    )
    L = LANES[a.lane]
    out_root = os.path.join(ROOT, "results", "walls", a.lane)
    jl = os.path.join(ROOT, "results", "walls", f"{a.lane}.jsonl")
    prev = {}
    if os.path.exists(jl):
        for line in open(jl):
            r = json.loads(line)
            prev[key_of(r["method"], r["params"], r["problem"])] = r
    want = None if not a.methods else set(a.methods.split(","))
    chains = []  # one per method: list of (size index, problem)
    for method, params in L["methods"]:
        params = with_caps(method, params)
        if want and method not in want:
            continue
        probs = [p for p in L["problems"] if not (a.max_qubits and L["qubits"](p) > a.max_qubits)]
        chains.append({"method": method, "params": params, "probs": probs, "next": 0, "busy": False, "stopped": False})
    # resume: skip finished sizes; a chain whose last recorded run did not finish is stopped
    for c in chains:
        while c["next"] < len(c["probs"]):
            r = prev.get(key_of(c["method"], c["params"], c["probs"][c["next"]]))
            if r is None:
                break
            c["next"] += 1
            if r["status"] != "done":
                c["stopped"] = True
                break
    lock_path = os.path.join(ROOT, "results", "walls", ".gpu.lock")
    wait_dir = os.path.join(ROOT, "results", "walls", ".gpu_wait")
    os.makedirs(wait_dir, exist_ok=True)
    my_wait = os.path.join(wait_dir, a.lane)
    if os.path.exists(my_wait):
        os.remove(my_wait)
    mu = threading.Lock()

    def pick():
        """Ready chain with the smallest size index; GPU runs only if the GPU lock is free (returns the lock)."""
        with mu:
            ready = [c for c in chains if not c["busy"] and not c["stopped"] and c["next"] < len(c["probs"])]
            ready.sort(key=lambda c: c["next"])
            if not any(uses_gpu(a.lane, c["probs"][c["next"]]) for c in ready) and os.path.exists(my_wait):
                os.remove(my_wait)  # nothing of this lane waits for the GPU now
            for c in ready:
                p = c["probs"][c["next"]]
                lock = None
                if uses_gpu(a.lane, p):
                    # fairness between lanes: the lane that has waited longest for the GPU goes first
                    if not os.path.exists(my_wait):
                        with open(my_wait, "w") as f:
                            f.write(str(time.time()))
                    mine = float(open(my_wait).read() or time.time())
                    others = []
                    for fn in os.listdir(wait_dir):
                        if fn != os.path.basename(my_wait):
                            try:
                                others.append(float(open(os.path.join(wait_dir, fn)).read()))
                            except (OSError, ValueError):
                                pass
                    if any(t < mine - 1 for t in others):
                        continue
                    lock = open(lock_path, "w")
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except OSError:
                        lock.close()
                        continue
                    if not any(uses_gpu(a.lane, x["probs"][x["next"]]) for x in ready if x is not c):
                        os.remove(my_wait)  # no further GPU run waiting in this lane
                    else:
                        with open(my_wait, "w") as f:
                            f.write(str(time.time()))  # back of the queue for the next GPU run
                c["busy"] = True
                return c, p, lock
            return None, None, None

    def worker():
        while True:
            now = time.time()
            if now > deadline - 120:
                return
            c, p, lock = pick()
            if c is None:
                with mu:
                    alive = any(not x["stopped"] and x["next"] < len(x["probs"]) for x in chains)
                if not alive:
                    return
                time.sleep(5)
                continue
            gpu = lock is not None
            cap = min(a.cap_gpu if gpu else a.cap_cpu, deadline - now - a.grace)
            try:
                tag = (
                    f"{c['method']}_{'_'.join(f'{k}{v}' for k, v in sorted(c['params'].items()))}_"
                    f"{'_'.join(f'{k}{v}' for k, v in sorted(p.items()))}"
                )
                rec = run_case(a.lane, p, c["method"], c["params"], cap, a.grace, os.path.join(out_root, tag))
            finally:
                if lock:
                    fcntl.flock(lock, fcntl.LOCK_UN)
                    lock.close()
            with mu:
                with open(jl, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(
                    f"{rec['time']} {c['method']} {c['params']} q={rec['qubits']} d={rec['d']} {rec['status']} "
                    f"wall={rec['wall_s']}s cap={cap:.0f} steps={rec['steps']} reached={rec['reached']} "
                    f"rss={rec['peak_rss_mb']} gpu={rec['peak_gpu_mem_mb']} dev={rec['device']}",
                    flush=True,
                )
                c["busy"] = False
                c["next"] += 1
                if rec["status"] != "done":
                    c["stopped"] = True

    ts = [threading.Thread(target=worker) for _ in range(a.workers)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    if os.path.exists(my_wait):
        os.remove(my_wait)
    print("lane finished" if time.time() < deadline - 120 else "deadline reached", flush=True)


if __name__ == "__main__":
    main()
