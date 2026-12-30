"""`hpcqc replay RUN.json | FOLDER ...`: compute the finished circuit of a run again in Qiskit or PennyLane.

The harness has its own simulator, so its numbers need a second opinion. For every run this module writes down
- the circuit as a list of gates with their angles (the gate list behind the logged CNOT count) and its start state;
- the raw data of the problem: edges and weights, coordinates of the cities, or the Pauli terms of a molecule.
The other program (adapters/replay/*_side.py, in its own environment, without any import from hpcqc) builds the circuit
from its own gates, works out the cost of every answer from the raw data, and returns the energy, the chance of the
best answer, the slope of every operator of the pool, and the same numbers with gate errors if the run had them. They
are compared with the numbers stored in the run file. One table row per run; the table goes to
<folder>/replay_<program>.csv.

Two operators have no short exact circuit, the swap mixer of the tours and the ring-XY mixer. The other program applies
them as an exact exponential of the sum of their terms, as our simulation does.
"""

from __future__ import annotations

import csv
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np

from hpcqc import paths
from hpcqc.core import procs
from hpcqc.experiments.table_rows import keep

TOL = 1e-6  # numbers closer than this count as the same
MAX_QUBITS = 26  # state vector of the other program: 1 GB
MAX_VECTOR = 1 << 16  # entries of our final state that are handed over for the overlap
SIDES = paths.ADAPTERS / "replay"
_WORD = re.compile(r"([XYZ])(\d+)")


# ------------------------------------------------------------------ writing a circuit down
def _generators(pr, run):
    """name -> generator for every operator name of a run"""
    from hpcqc.core.generators import PauliSum, pauli_masks
    from hpcqc.problems.pools import single

    defs, known, later, made = run["circuit"].get("gens") or {}, {}, [], {}
    for g in (pr.HC, pr.mixer):
        if g is not None:
            known.setdefault(g.name, g)
    known.setdefault("HC", pr.HC)
    par = run["method"]["params"]
    first = par.get("pool") or pr.default_pool
    later = [first, *(k for k in pr.pools if k != first)]

    def get(name):
        if name in made:  # one object per name: every new one would calculate its own matrix (4 MB with 9 qubits)
            return made[name]
        if name in defs:
            terms = [(float(c), *pauli_masks(w, pr.n)) for c, w in (t.split(" ") for t in defs[name].split(" + "))]
            known[name] = PauliSum(name, pr.n, terms)
        elif name not in known and _WORD.sub("", name) == "":
            known[name] = single(pr.n, name)
        while name not in known and later:
            k = later.pop(0)
            for g in pr.pool(k) if k in pr.pools else []:
                known.setdefault(g.name, g)
        if name not in known:
            raise ValueError(f"the operator {name!r} is in no pool of {pr.name}")
        made[name] = known[name]
        return made[name]

    return get


def _swap_terms(pr):
    from hpcqc.problems.tsp_circuits import city_pairs

    S = pr.space
    return [[list(p) for p in city_pairs(S, u, v)] for i, u in enumerate(S.cities) for v in list(S.cities)[i + 1 :]]


def _words(g, n):
    """[[c, 'XY', [0, 3]], ...] of any qubit generator"""
    from hpcqc.core.generators import pauli_name
    from hpcqc.diagnostics.noise import pauli_terms

    out = []
    for c, x, z in pauli_terms(g):
        m = _WORD.findall(pauli_name(x, z, n))
        out.append([c, "".join(a for a, _ in m), [int(q) for _, q in m]])
    return out


def _commute(words):
    d = [dict(zip(q, s)) for _, s, q in words]
    return all(sum(a[q] != b[q] for q in a.keys() & b.keys()) % 2 == 0 for i, a in enumerate(d) for b in d[i + 1 :])


def _gates(pr, ops, params):
    """gate list; sums of terms that do not commute stay sums"""
    from hpcqc.core.ir import FixedGate
    from hpcqc.diagnostics.noise import gates_of

    out, tours = [], pr.kind == "feasible"
    for op in ops:
        if tours and op.gen.name == "HM":
            out.append(["swap_sum", None, op.theta(params), _swap_terms(pr)])
            continue
        if not tours and not isinstance(op.gen, FixedGate):
            words = _words(op.gen, pr.n)
            if not _commute(words):
                out.append(["pauli_sum", None, op.theta(params), words])
                continue
        out += [[g, list(w), None if a is None else float(a)] for g, w, a in gates_of(pr, [op], params)[0]]
    return out


def _problem(pr, run):
    """the raw data the other program starts from"""
    P, spec = run["problem"], run["problem_spec"]
    if "qubo" in pr.tags and pr.meta.get("raw"):  # the numbers as drawn, no constraint
        return {"type": "qcbo", **pr.meta["raw"], "equalities": [], "penalty": 0.0, "scale": 1.0}
    if "qubo" in pr.tags:
        return {"type": "pauli", "terms": _words(pr.H, pr.n), "const": 0.0}
    if "edges" in P:
        return {"type": "maxcut", "n": pr.n, "edges": P["edges"], "weights": P["weights"]}
    if "mis" in pr.tags:
        return {"type": "mis", "n": pr.n, "edges": P["graph_edges"]}
    for t in ("nae3sat", "maxsat"):
        if t in pr.tags:
            return {"type": t, "n": pr.n, "clauses": P["clauses"]}
    if "qcbo" in pr.tags:
        return {"type": "qcbo", **{k: P[k] for k in ("linear", "quadratic", "equalities", "penalty", "scale")}}
    if "tsp" in pr.tags:
        if spec.get("roads") is not None or spec.get("squared") or spec.get("encoding") == "onehot_full":
            raise ValueError("this TSP variant (missing roads, squared distances, no fixed city) is not covered")
        data = {"dist": spec["dist"]} if spec.get("dist") is not None else {"coords": P["coords"]}
        return {"type": "tsp", "cities": P["cities"], "scale": P.get("cost_scale", 1.0), "penalty": P.get("penalty"),
                **data}  # fmt: skip
    return {"type": "pauli", "terms": _words(pr.H, pr.n), "const": float(getattr(pr, "offset", 0.0) or 0.0)}


def _sparse(v, index=None):
    v = np.asarray(v, complex)
    i = np.flatnonzero(np.abs(v) > 0)
    return (i if index is None else index[i]), v[i]


def write_down(run: dict, path: str, slopes: bool = True) -> dict:
    """Write <path>.json and <path>.npz for the other program. Returns what our program says about the circuit."""
    from hpcqc.core.ir import FixedGate, Op
    from hpcqc.diagnostics.noise import _tour_index
    from hpcqc.problems.base import make_problem
    from hpcqc.sim import numpy_sv as SV

    pr = make_problem(dict(run["problem_spec"]))
    get, tours = _generators(pr, run), pr.kind == "feasible"
    ops = [Op(FixedGate(o["gen"], o["wires"], pr.n) if "wires" in o else get(o["gen"]), o["param"], o["scale"],
              o["angle"], o.get("tag", "")) for o in run["circuit"]["ops"]]  # fmt: skip
    params = np.asarray(run["circuit"]["params"], float)
    n = pr.space.m**2 + 1 if tours else pr.n
    if n > MAX_QUBITS:
        raise ValueError(f"{n} qubits: too many for the other program (limit {MAX_QUBITS})")
    index = _tour_index(pr.space, n) if tours else None
    psi = SV.run(ops, params, pr.psi0)
    arr = dict(zip(("start_index", "start"), _sparse(pr.psi0, index)))
    if len(psi) <= MAX_VECTOR:
        arr.update(zip(("final_index", "final"), _sparse(psi, index)))
    d = {"id": run["run_id"], "n": n, "problem": _problem(pr, run), "gates": _gates(pr, ops, params)}
    m = run["final"]["metrics"]
    shift = float(getattr(pr, "offset", 0.0) or 0.0)
    ours = {"E": m.get("E_abs", m["E"] + shift), "p_best": m.get("p_opt"), "gates": len(d["gates"]),
            "cnots": sum(g[0] in ("cx", "cz") for g in d["gates"]), "qubits": n}  # fmt: skip
    par, pool = run["method"]["params"], []
    if slopes and "pool" in par and run["method"]["family"] != 4 and (par.get("pool") or pr.default_pool) in pr.pools:
        pool = pr.pool(par.get("pool") or pr.default_pool)
    if tours:  # single swaps only: the square of the operator is 1
        pool = [g for g in pool if g.name[0] in "STV"]
    if pool:
        trial = _trial_layer(pr, run)
        s = {"trial": _gates(pr, trial, [])}
        if tours:
            q = np.pi / 4
            s["ops"] = [{"name": g.name, "plus": _gates(pr, [Op(g, angle=q)], []),
                         "minus": _gates(pr, [Op(g, angle=-q)], [])} for g in pool]  # fmt: skip
        else:
            s["ops"] = [{"name": g.name, "terms": _words(g, pr.n)} for g in pool]
        d["slopes"], ours["slopes"] = s, SV.cand_grads(SV.run(trial, [], psi), pr.H, pool).tolist()
    z = run["final"].get("noise") or {}
    if "metrics" in z:
        d["noise"] = {k: z[k] for k in ("p2", "p1", "readout")}
        ours["noise"] = {"E": z["metrics"].get("E_abs", z["metrics"]["E"]), "se": z.get("E_se") or 0.0,
                         "p_best": z["metrics"].get("p_opt")}  # fmt: skip
    with open(path + ".json", "w", encoding="utf-8") as f:
        json.dump(d, f)
    np.savez(path + ".npz", **arr)
    return ours


def _trial_layer(pr, run):
    """the small cost layer behind which the ADAPT-QAOA type tests its operators ([] for the VQE type)"""
    from hpcqc.core.ir import Op
    from hpcqc.problems.base import default_cost_layer

    p = run["method"]["params"]
    on = p.get("cost_layer")
    if on == "auto":
        on = default_cost_layer(pr)
    if not on or p.get("gamma0") is None:
        return []
    unit = 1.0 / run["steps"][0]["dH"] if p.get("gamma0_unit") == "dH0" else 1.0
    return [Op(pr.HC, angle=float(p["gamma0"]) * unit)]


# ------------------------------------------------------------------ asking the other program
def other_python(program: str) -> str:
    """The Python of the other program: $HPCQC_REPLAY_PYTHON, its own environment (adapters/replay/setup.sh), for
    Qiskit also the one of EVQE; PennyLane is part of this environment."""
    env = os.environ.get("HPCQC_REPLAY_PYTHON")
    if env:
        return env
    if program == "pennylane":
        return sys.executable
    home = os.path.join(os.environ.get("ADAPTER_VENV_ROOT") or os.path.expanduser("~/.venvs/hpcqc-adapters"))
    for v in ("replay", "evqe"):
        for exe in ("bin/python", "Scripts/python.exe"):
            p = os.path.join(home, v, exe)
            if os.path.exists(p):
                return p
    raise FileNotFoundError("Qiskit is not installed: run adapters/replay/setup.sh first")


def _ask(program, files, out):
    one = dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"), "1")
    env = {**os.environ, **one, "PYTHONWARNINGS": "ignore"}  # several copies side by side: one thread each
    side = str(SIDES / f"{program}_side.py")
    r = subprocess.run([other_python(program), side, out, *files], env=env, capture_output=True, text=True)
    if not os.path.exists(out):
        raise RuntimeError(f"{program} did not answer:\n{r.stderr[-1500:]}")
    with open(out, encoding="utf-8") as f:
        return json.load(f)


COLUMNS = ["run", "method", "problem", "qubits", "gates", "cnots", "energy", "energy_other", "energy_diff", "p_best",
           "p_best_other", "p_best_diff", "state_diff", "slopes", "max_slope", "max_slope_other", "slope_diff",
           "noise", "noise_energy", "noise_se", "noise_energy_other", "noise_p_best", "noise_p_best_other", "seconds",
           "program", "verdict", "note"]  # fmt: skip


def compare(run: dict, ours: dict, other: dict, program: str, tol: float = TOL) -> dict:
    """One row of the table. verdict: same | differs | not computed."""
    row = {"run": run["run_id"], "method": run["method"]["name"], "problem": run["problem"]["name"], "program": program,
           **{k: ours.get(k) for k in ("qubits", "gates", "cnots", "p_best")}, "energy": ours.get("E")}  # fmt: skip
    if other.get("error"):
        return {**row, "verdict": "not computed", "note": other["error"]}
    diffs = [abs(ours["E"] - other["E"])]
    row.update(energy_other=other["E"], energy_diff=diffs[0], seconds=other.get("seconds"))
    if ours["p_best"] is not None and other.get("p_best") is not None:
        diffs.append(abs(ours["p_best"] - other["p_best"]))
        row.update(p_best_other=other["p_best"], p_best_diff=diffs[-1])
    if other.get("same_state") is not None:
        diffs.append(abs(1 - other["same_state"]))
        row["state_diff"] = diffs[-1]
    if other.get("slopes"):
        a, b = np.array(ours["slopes"]), np.array(other["slopes"])
        diffs.append(float(np.abs(a - b).max()))
        row.update(slopes=len(a), max_slope=float(np.abs(a).max()), max_slope_other=float(np.abs(b).max()),
                   slope_diff=diffs[-1])  # fmt: skip
    ok = max(diffs) < tol
    if ours.get("noise") and other.get("noise"):
        z, o = ours["noise"], other["noise"]
        row.update(noise=run["final"]["noise"]["p2"], noise_energy=z["E"], noise_se=z["se"], noise_energy_other=o["E"],
                   noise_p_best=z["p_best"], noise_p_best_other=o["p_best"])  # fmt: skip
        if abs(z["E"] - o["E"]) > 4 * z["se"] + tol:  # ours is an average over random errors with a known scatter
            ok, row["note"] = False, "with errors: further apart than 4 standard errors"
    return {**row, "verdict": "same" if ok else "differs"}


def run_files(paths_) -> list[str]:
    out = []
    for p in paths_:
        if os.path.isdir(p):
            fs = sorted(glob.glob(os.path.join(p, "*.json"))) or sorted(glob.glob(os.path.join(p, "*", "*.json")))
            out += fs
        else:
            out.append(p)
    return out


def _written(job):
    """One run file, read and written down: (what the table needs of the run, our numbers, what went wrong), or None if
    it is no finished run. Every process holds only the file that it works on."""
    f, base, slopes = job
    try:
        with open(f, encoding="utf-8") as h:
            r = json.load(h)
    except FileNotFoundError:  # moved away while the runs before it were written down
        return None
    if not (isinstance(r, dict) and r.get("circuit") and r.get("final")):
        return None
    final = {"metrics": {"E": r["final"]["metrics"].get("E")}, "noise": r["final"].get("noise")}
    run = {
        "run_id": r["run_id"],
        "method": {"name": r["method"]["name"]},
        "problem": {"name": r["problem"]["name"]},
        "final": final,
    }
    try:
        return run, write_down(r, base, slopes), ""
    except Exception as e:  # noqa: BLE001 - reported in the table
        return run, None, f"{type(e).__name__}: {e}"


def replay(paths_, program="qiskit", tol=TOL, jobs=4, slopes=True, say=None) -> list[dict]:
    """Compare every finished run in `paths_` (run files or folders). Returns one row per run."""
    say = say or (lambda *_: None)
    rows, todo, runs = {}, [], []
    with tempfile.TemporaryDirectory(prefix="hpcqc-replay-") as tmp:
        work = [(f, os.path.join(tmp, f"{k:05d}"), slopes) for k, f in enumerate(run_files(paths_))]
        if jobs > 1 and len(work) > jobs:  # our side of the comparison takes as long as the other one on large circuits
            with ProcessPoolExecutor(jobs, mp_context=procs.context()) as ex:
                done = list(ex.map(_written, work))
        else:
            done = [_written(w) for w in work]
        for (_, base, _), x in zip(work, done):
            if x is None:
                continue
            r, ours, wrong = x
            runs.append(r)
            if ours is not None:
                todo.append((r, ours, base + ".json"))
            else:
                E = r["final"]["metrics"]["E"]
                rows[r["run_id"]] = compare(r, {"E": E, "p_best": None}, {"error": wrong}, program)
        say(f"{len(todo)} circuits written down, {program} computes them …")
        todo.sort(key=lambda t: -t[1]["gates"] * 2 ** t[1]["qubits"])  # the heavy ones first, spread over the jobs
        parts = [todo[i::jobs] for i in range(jobs) if todo[i::jobs]]

        def ask(i):
            return _ask(program, [t[2] for t in parts[i]], os.path.join(tmp, f"out{i}.json"))

        with ThreadPoolExecutor(max(1, len(parts))) as ex:
            for part, ans in zip(parts, ex.map(ask, range(len(parts)))):
                got = {a["id"]: a for a in ans["runs"]}
                for r, ours, _ in part:
                    a = got.get(r["run_id"], {"error": "no answer"})
                    rows[r["run_id"]] = compare(r, ours, a, ans["program"], tol)
    return [rows[r["run_id"]] for r in runs]


def write_table(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        w.writerows(rows)


def table(rows) -> str:
    def num(v, f):
        return "" if v is None else format(v, f)

    L = [f"{'method':22s} {'problem':22s} {'CNOTs':>6s} {'energy, ours':>14s} {'the other':>14s} {'differ by':>9s} "
         f"{'best, ours':>10s} {'the other':>10s} {'slopes differ by':>16s}  verdict"]  # fmt: skip
    for r in rows:
        L.append(f"{r['method'][:22]:22s} {str(r['problem'])[:22]:22s} {num(r.get('cnots'), 'd'):>6s} "
                 f"{num(r.get('energy'), '.8f'):>14s} {num(r.get('energy_other'), '.8f'):>14s} "
                 f"{num(r.get('energy_diff'), '.0e'):>9s} {num(r.get('p_best'), '.6f'):>10s} "
                 f"{num(r.get('p_best_other'), '.6f'):>10s} {num(r.get('slope_diff'), '.0e'):>16s}  {r['verdict']}"
                 + (f" ({r['note'][:90]})" if r.get("note") else ""))  # fmt: skip
        if r.get("noise") is not None:
            L.append(f"{'':22s} {'with errors, ' + format(r['noise'], '.2%') + ' per CNOT':>29s} "
                     f"{r['noise_energy']:.4f} ± {r['noise_se']:.4f} against {r['noise_energy_other']:.4f}, best "
                     f"{num(r['noise_p_best'], '.4f')} against {num(r['noise_p_best_other'], '.4f')}")  # fmt: skip
    return "\n".join([*L, count(rows)])


def count(rows) -> str:
    n = {v: sum(r["verdict"] == v for r in rows) for v in ("same", "differs", "not computed")}
    return f"{len(rows)} runs: {n['same']} the same, {n['differs']} different, {n['not computed']} not computed"


def add_parser(sub):
    p = sub.add_parser("replay", help="compute finished circuits again in Qiskit or PennyLane and compare the numbers")
    p.add_argument("paths", nargs="+", help="run files, result folders, or a folder of result folders")
    p.add_argument("--with", dest="programs", default="qiskit", help="qiskit | pennylane | qiskit,pennylane")
    p.add_argument("--jobs", type=int, default=4, help="copies of the other program at the same time")
    p.add_argument("--tol", type=float, default=TOL, help="closer than this = the same")
    p.add_argument("--no-slopes", action="store_true", help="skip the slopes of the operator pool")
    p.add_argument("--out", help="folder for the table (default: the first folder given)")
    p.add_argument("--missing", action="store_true", help="only runs without a row in the table, or changed since")
    p.add_argument("--at-most", type=int, help="with --missing: this many runs, then the table is written; call again")
    p.set_defaults(f=cmd)


def cmd(a):
    out = a.out or next((p for p in a.paths if os.path.isdir(p)), None)
    bad = 0
    files = run_files([paths.resolve(p) for p in a.paths])
    for program in a.programs.split(","):
        f = os.path.join(paths.resolve(out), f"replay_{program}.csv") if out else ""
        kept, todo = keep(f, files, lambda r: r["verdict"] != "not computed") if a.missing and out else ([], files)
        if a.missing and a.at_most:
            todo = todo[: a.at_most]
        rows = replay(todo, program, a.tol, a.jobs, not a.no_slopes, print)
        if not rows and not kept:
            raise SystemExit("no finished runs there")
        print(table(rows))
        if kept:
            rows = sorted(kept + rows, key=lambda r: r["run"])
            print(f"with the {len(kept)} rows that were there already, {count(rows)}")
        bad += sum(r["verdict"] != "same" for r in rows)
        if out:
            write_table(rows, f)
            print("table:", f)
    raise SystemExit(1 if bad else 0)
