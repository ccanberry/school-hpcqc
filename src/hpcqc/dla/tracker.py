"""AlgebraTracker: exact, incremental, guarded dim(DLA) logging for a growing ansatz (rungs R1-R7).

    tracker = AlgebraTracker(problem, spaces=("auto",), backend="auto", time_cap_s=30, dim_cap=20000,
                             draws=(0,), primes=(P,), worker=True)
    r = tracker.add("Y1Z2", generator)   # -> DlaResult dict (mutable: late answers are patched in)
    r = tracker.remove("Y1Z2")           # last copy removed
    d = tracker.delta(generator, mode="membership"|"one_bracket"|"full")

Views (one closure each; the first is the primary `dim`):
    full        dense GF(p) on the whole space (qubits: 2^n x 2^n)
    feasible    TSP feasible subspace (F x F)
    sector:R+   / sector:R-   tour-reversal sectors (only if every generator commutes with R)
    sector      molecular N, S_z sector (sub-matrix)
    block       Krylov block of psi_0 under the current generators (recomputed when the block grows)
    pauli       set closure of single Pauli strings (unit weights); dim = number of strings
    sentence    weighted Pauli sums over GF(p) (dynamic columns)
Statuses: exact | saturated (hit the R6 bound) | timeout (lower_bound valid) | cap | abandoned | skipped.
gpu_switch=True (what `hpcqc run` uses with backend "auto"): every closure starts on the CPU. When one request has run
for GPU_AFTER_S seconds, the closure is rebuilt on the GPU and stays there, if the matrices are small enough for the
card, and no other run holds it (core/gpulock.py). Small algebras and the sparse molecular sectors (H6 and larger) are
faster on the CPU; dense ones (MaxCut, spin chains) 10x faster on the GPU. The dimension is the same.
backend="gpu" (rung R8, opt-in): the dense matrix views (full, feasible, sectors) run on dla/gpu.py over a prime
p2 < 2^21 (primes default to P2_DEFAULT); same dimensions, GEMMs on the device. Use worker=False or a process that
has not initialised CUDA before the fork (a forked child of a CUDA parent falls back to numpy, still exact).
Guard (R7): with worker=True the closures live in a forked worker process; the main process never waits
longer than time_cap_s per request. A request that finishes later is patched into its DlaResult
(`finished_after_s`, status becomes 'exact_late'/'saturated_late').
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import numpy as np

from hpcqc.core import procs
from hpcqc.core.conventions import P_DEFAULT
from hpcqc.dla import spaces as SP
from hpcqc.dla.gfp import LieClosure
from hpcqc.dla.pauli import RestrictedSpan, SentenceClosure, StringClosure

# ---------------------------------------------------------------- payload preparation (main process)


def gen_is_unit_string(g):
    return (
        getattr(g, "kind", "") == "pauli"
        and len(g.terms) == 1
        and not g.generic
        and abs(abs(g.terms[0][0]) - 1) < 1e-12
        and g.sentence_fn is None
    )


# The tour-space views need every generator as a dense d x d matrix: 0.2 GB per generator at 8 cities (5 040 tours),
# 13-26 GB at 9 and terabytes beyond. Above this size dim g is not computed (status "skipped", with the reason); the
# exact closure does not finish there anyway (6 cities: about 100 min for the full HC + HM algebra, pilot).
FEASIBLE_DENSE_MAX_D = int(os.environ.get("HPCQC_DLA_FEASIBLE_MAX_D", "5040"))


GPU_AFTER_S = float(os.environ.get("HPCQC_DLA_GPU_AFTER_S", "3"))  # CPU seconds in one step before the GPU is tried
GPU_MAX_D = 256  # largest matrix that moves to the GPU: at 400 (H6) an 8 GB card holds only about 500 basis rows

# Molecular sectors above this size use the sparse CPU closure even with backend="gpu": one dense basis row of the
# H8 sector (4 900 states) is 0.2 GB, so the dense GPU closure would hold a few dozen rows at most.
SECTOR_DENSE_MAX_D = 1500


def choose_views(problem, gens, spaces=("auto",), backend="auto"):
    out = []
    for s in spaces:
        if s != "auto":
            out.append(s)
            continue
        dla = problem.dla
        if problem.kind == "feasible":
            out.append("feasible")
            if "R" in dla:
                out.append("sector:R")  # both R sectors if the generator set commutes with R
        elif problem.kind == "molecule":
            if all(gen_is_unit_string(g) for g in gens):
                out += ["pauli", "block"]
            else:
                out += ["sector", "block"]
        else:
            if backend == "pauli" or (backend == "auto" and all(gen_is_unit_string(g) for g in gens)):
                out.append("pauli")
            elif backend == "sentence" or (
                backend == "auto"
                and problem.n
                and problem.n >= 7
                and all(getattr(g, "kind", "") == "pauli" for g in gens)
            ):
                out.append("sentence")
            else:
                out.append("full")
    return out


@dataclass
class DlaResult:
    dim: int | None
    lower_bound: int
    status: str
    seconds: float
    space: str
    backend: str
    generators: list
    extra: dict = field(default_factory=dict)

    def as_dict(self):
        d = {
            "dim": self.dim,
            "lower_bound": self.lower_bound,
            "status": self.status,
            "seconds": round(self.seconds, 4),
            "space": self.space,
            "backend": self.backend,
            "n_generators": len(self.generators),
        }
        d.update(self.extra)
        return d


class _Dual(tuple):
    """(CPU payload, GPU payload): the same generator modulo the two primes."""


class _ViewState:
    """Closure state of one view (lives in the worker or in-process)."""

    def __init__(self, view, d, p, max_dim, dim_cap, mem_cap_gb, nbits=None, engine="cpu"):
        self.view, self.p, self.engine = view, p, engine
        self.kind = "strings" if view == "pauli" else ("sentence" if view == "sentence" else "dense")
        self.max_dim, self.dim_cap, self.mem_cap = max_dim, dim_cap, mem_cap_gb
        self.d, self.nbits = d, nbits
        self.lock = None
        self.reset()

    @property
    def where(self):
        return "gpu" if self.engine == "gpu" and getattr(self.C, "device", "") == "gpu" else "cpu"

    def _to_gpu(self, deadline):
        """Rebuild the closure on the GPU. False (and the CPU closure untouched) if the card cannot take it."""
        from hpcqc.core.gpulock import GpuLock
        from hpcqc.dla.gpu import P2_DEFAULT, R8_BUDGET_GB, GpuLieClosure, get_xp

        self.lock = self.lock or GpuLock()
        if not self.lock.try_acquire():
            return False  # another run holds the card: ask again at the next step
        C = None
        try:
            if get_xp("auto")[1] == "gpu":
                C = GpuLieClosure(self.d, P2_DEFAULT, max_dim=self.max_dim, dim_cap=self.dim_cap,
                                  mem_budget_gb=R8_BUDGET_GB, progress=getattr(self.C, "progress", None))  # fmt: skip
                if C.rows_budget < min(self.max_dim or C.N, 4 * max(self.C.dim, 250)):
                    C.close()
                    C = None
        except Exception:  # noqa: BLE001 - no CUDA, not enough memory, ...: the CPU closure goes on
            C = None
        if C is None:
            self.lock.release()
            self.engine = "cpu"
            return False
        self.floor, self.kind, self.engine = self.C.dim, "dense", "gpu"  # the CPU's count stays a valid lower bound
        self.C = C
        for g in self.gpu_gens:
            C.add_generator(g, deadline)
        self.gpu_gens = []
        return True

    def _work(self, start, deadline):
        """start(deadline) on the CPU for GPU_AFTER_S seconds; if it is not done by then, try the GPU."""
        soft = time.monotonic() + GPU_AFTER_S
        start(soft if deadline is None else min(soft, deadline))
        if self.C.status == "timeout" and (deadline is None or time.monotonic() < deadline):
            if not self._to_gpu(deadline):
                self.C.resume(deadline)

    def _answer(self):
        d = self.C.dim
        return (d if self.C.status in ("exact", "saturated") else max(d, self.floor)), self.C.status

    def reset(self):
        self.floor, self.gpu_gens = 0, []
        if self.kind == "dense" and self.engine == "gpu":
            from hpcqc.dla.gpu import R8_BUDGET_GB, GpuLieClosure

            self.C = GpuLieClosure(
                self.d, self.p, max_dim=self.max_dim, dim_cap=self.dim_cap, mem_budget_gb=R8_BUDGET_GB
            )
        elif self.kind == "dense":
            self.C = LieClosure(self.d, self.p, max_dim=self.max_dim, dim_cap=self.dim_cap, mem_cap_gb=self.mem_cap)
        elif self.kind == "sentence":
            self.C = SentenceClosure(self.nbits, self.p, max_dim=self.max_dim, dim_cap=self.dim_cap)
        else:
            self.strings = []
            self.SC = StringClosure()
            self.status = "exact"

    @property
    def S(self):
        return self.SC.S

    def add(self, payload, deadline):
        if self.kind == "strings":
            self.strings.append(payload)
            d, self.status = self.SC.add(payload, cap=self.dim_cap, deadline=deadline)
            return d, self.status
        cpu, gpu = payload if isinstance(payload, _Dual) else (payload, None)
        if self.engine == "auto" and gpu is not None:
            self.gpu_gens.append(gpu)
            self._work(lambda dl: self.C.add_generator(cpu, dl), deadline)
        else:
            self.C.add_generator(gpu if self.engine == "gpu" and gpu is not None else cpu, deadline)
        return self._answer()

    def resume(self, deadline):
        if self.kind == "strings":
            d, self.status = self.SC.resume(self.dim_cap, deadline)
            return d, self.status
        if self.engine == "auto":
            self._work(self.C.resume, deadline)
        else:
            self.C.resume(deadline)
        return self._answer()

    @property
    def dim(self):
        return len(self.S) if self.kind == "strings" else self.C.dim


class DeltaTimeout(Exception):
    """A trial closure hit its time limit: its size then depends on the speed of the machine, so no number is given."""


def _handle(states, cmd, args, deadline, progress=None):
    """Execute one command on the view states; returns a dict of results per view."""
    if cmd == "add":
        out = {}
        for vid, payload in args.items():
            st = states[vid]
            if payload is None:
                out[vid] = (st.dim, "skipped")
                continue
            if progress is not None and st.kind != "strings":
                st.C.progress = progress
            out[vid] = (*st.add(payload, deadline), st.where if st.kind != "strings" else "cpu")
        return out
    if cmd == "reset":
        out = {}
        for vid, (spec, payloads) in args.items():
            if spec is not None:
                states[vid] = _ViewState(*spec)
            else:
                states[vid].reset()
            st = states[vid]
            r = (0, "exact")
            for pl in payloads:
                r = st.add(pl, deadline)
                if r[1] in ("timeout", "cap"):
                    break
            out[vid] = r
        return out
    if cmd == "resume":
        return {vid: (*st.resume(deadline), st.where if st.kind != "strings" else "cpu") for vid, st in states.items()}
    if cmd == "delta":
        vid, payload, mode, *rest = args
        limit = rest[0] if rest else None
        st = states[vid]
        if st.kind == "strings":
            if payload in st.S:
                return 0
            if mode == "membership":
                return None
            SC2 = _trial_copy(st.SC)
            SC2.add(payload, cap=None if limit is None else len(st.S) + limit + 1, deadline=deadline)
            if SC2.status == "timeout":
                raise DeltaTimeout
            return len(SC2.S) - len(st.S)
        if st.C.contains(payload) if st.kind == "dense" else st.C.contains(payload):
            return 0
        if mode == "membership":
            return None
        if mode == "one_bracket" and st.kind == "dense":
            return st.C.one_bracket_delta(payload)
        C2 = _trial_copy(st.C)
        if limit is not None:
            C2.dim_cap = st.C.dim + limit + 1
        C2.add_generator(payload, deadline)
        if C2.status == "timeout":
            raise DeltaTimeout
        return C2.dim - st.C.dim
    if cmd == "dims":
        return {vid: st.dim for vid, st in states.items()}
    raise ValueError(cmd)


def _trial_copy(closure):
    """Deep copy of a closure for a trial candidate, without its progress hook: the hook can be a
    multiprocessing.Value (not picklable outside inheritance), and a trial must not move the logged lower bound."""
    import copy

    hook = getattr(closure, "progress", None)
    closure.progress = None
    try:
        return copy.deepcopy(closure)
    finally:
        closure.progress = hook


def _worker_main(conn, progress):
    import os

    os.environ.setdefault("OMP_NUM_THREADS", "4")
    states = {}
    while True:
        msg = conn.recv()
        if msg is None:
            break
        rid, cmd, args, cap = msg
        t0 = time.monotonic()
        if cmd == "init":
            states.update({vid: _ViewState(*spec) for vid, spec in args.items()})
            conn.send((rid, None, 0.0))
            continue
        try:
            res = _handle(states, cmd, args, None, progress)  # no deadline in the worker: run to the end
        except Exception as e:  # pragma: no cover
            res = {"error": repr(e)}
        conn.send((rid, res, time.monotonic() - t0))


class AlgebraTracker:
    def __init__(
        self,
        problem,
        spaces=("auto",),
        backend="auto",
        time_cap_s: float | None = 30.0,
        dim_cap: int | None = 20000,
        mem_cap_gb: float | None = 8.0,
        draws=(0,),
        primes=(P_DEFAULT,),
        worker: bool = False,
        abandon_after: int = 3,
        enabled: bool = True,
        rule: str = "",
        hint_gens=None,
        gpu_switch: bool = False,
    ):
        self.problem = problem
        self.gpu_switch = gpu_switch and backend == "auto"
        if backend == "cpu":  # the same choice of views as "auto", and never the GPU
            backend = "auto"
        self.spaces_req, self.backend = tuple(spaces), backend
        self.time_cap, self.dim_cap, self.mem_cap = time_cap_s, dim_cap, mem_cap_gb
        self.draws, self.primes = tuple(draws), tuple(primes)
        if backend == "gpu" and all(p >= 2**21 for p in self.primes):
            from hpcqc.dla.gpu import P2_DEFAULT

            self.primes = (P2_DEFAULT,)  # R8 needs p < 2^21
        self.use_worker = worker
        self.abandon_after = abandon_after
        self.enabled = enabled
        self.rule = rule
        self.gens: dict[str, object] = {}  # gen_id -> Generator (insertion order = order added)
        self.views = None
        self.block_states = None
        self._results = {}  # rid -> DlaResult (for late patching)
        self._rid = 0
        self._timeouts = 0
        self.abandoned = False
        self._proc = None
        self._conn = None
        self._progress = None
        self._local = {}
        self._cache = {}  # frozenset(gen ids) -> primary dim (exact only)
        self.skip_reason = None
        if problem.kind == "feasible" and problem.d > FEASIBLE_DENSE_MAX_D:
            self.skip_reason = (f"tour space of {problem.d} states: the exact closure needs dense d x d matrices "
                                f"(limit d <= {FEASIBLE_DENSE_MAX_D}, HPCQC_DLA_FEASIBLE_MAX_D); dim g not computed")
        self._blk_timeouts = 0  # consecutive unfinished block closures (see _block_update)
        self._blk_lb = 0
        self._t_requests = {}
        self._invalid = set()  # views that cannot represent some generator (e.g. R-sectors)
        self.hint_gens = list(hint_gens) if hint_gens is not None else None

    # ------------------------------------------------------------ setup
    def _variants(self):
        return [(p, s) for p in self.primes for s in self.draws]

    def _setup(self, first_gens):
        pr = self.problem
        views = choose_views(pr, self.hint_gens or first_gens, self.spaces_req, self.backend)
        expanded = []
        for v in views:
            if v == "sector:R":
                expanded += ["sector:R+", "sector:R-"]
            else:
                expanded.append(v)
        self.views = expanded
        self.view_specs = {}
        for v in self.views:
            for p, s in self._variants():
                vid = (v, p, s)
                self.view_specs[vid] = self._spec(v, p)
        if self.use_worker:
            ctx = procs.context()
            self._conn, child = ctx.Pipe()
            self._progress = ctx.Value("q", 0)
            self._proc = ctx.Process(target=_worker_main, args=(child, self._progress), daemon=True)
            self._proc.start()
            self._send("init", {vid: spec for vid, spec in self.view_specs.items() if vid[0] != "block"})
            self._recv_until(self._rid, None)
        else:
            self._local = {vid: _ViewState(*spec) for vid, spec in self.view_specs.items() if vid[0] != "block"}

    def _spec(self, view, p):
        pr = self.problem
        d = self._view_dim(view)
        max_dim = self._bound(view, d)
        return (view, d, p, max_dim, self.dim_cap, self.mem_cap, pr.n, self._engine(view, d))

    def _engine(self, view, d):
        if self.backend == "gpu" and not (view == "sector" and d > SECTOR_DENSE_MAX_D):
            return "gpu"
        return "auto" if self.gpu_switch and view != "pauli" and d <= GPU_MAX_D else "cpu"

    def _view_dim(self, view):
        pr = self.problem
        if view in ("full", "feasible"):
            return pr.d
        if view.startswith("sector:R"):
            return len(SP.r_sector_basis(pr.dla["R"]))
        if view == "sector":
            return len(pr.dla["sector"])
        return pr.d

    def _bound(self, view, d):
        """R6 upper bound for early stop (saturation)."""
        pr = self.problem
        b = pr.dla.get("bound")
        gens = self.hint_gens or list(self.gens.values())
        if view == "sector" and pr.kind == "molecule":
            return d * (d - 1) // 2 if gens and all(getattr(g, "kind", "") == "antisym" for g in gens) else d * d
        if view == "pauli":
            return b
        cands = [b] if b else []
        if view in ("full", "sentence") and pr.n and gens and all(getattr(g, "kind", "") == "pauli" for g in gens):
            terms = [t for g in gens for t in g.terms]
            if all(x or z for _, x, z in terms):  # no identity: traceless
                cands.append(d * d - 1)
                if all(bin(int(z)).count("1") % 2 == 0 for _, x, z in terms):  # commute with X^n (spin flip)
                    h = d // 2
                    cands.append(2 * (h * h - 1))
        if view != "sentence":
            cands.append(d * d)
        return min(cands) if cands else None

    # ------------------------------------------------------------ payloads
    def _payload(self, view, g, p, s):
        pr = self.problem
        if view == "pauli":
            if not gen_is_unit_string(g):
                return None
            _, x, z = g.terms[0]
            return (int(x), int(z))
        if view == "sentence":
            return g.sentence(p, s)
        if view == "sector":  # only the N, S_z block is ever built (the full table is 32 GB at 16 qubits)
            sec = pr.dla["sector"]
            M = g.gfp_sub(sec, p, s)
            return M if self._engine(view, len(sec)) == "cpu" else M.toarray().astype(np.float64)
        M = g.gfp(p, s)
        if view in ("full", "feasible"):
            return M
        if view.startswith("sector:R"):
            R = pr.dla["R"]
            if not SP.commutes_with_perm(M, R, p):
                return None
            return SP.restrict_r_sector(M, R, +1 if view.endswith("+") else -1, p)
        raise ValueError(view)

    # ------------------------------------------------------------ worker comms
    def _send(self, cmd, args):
        self._rid += 1
        self._t_requests[self._rid] = time.monotonic()
        self._conn.send((self._rid, cmd, args, self.time_cap))
        return self._rid

    def _recv_until(self, rid, timeout):
        """Read answers until `rid` arrives or timeout. Late answers patch earlier results."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            left = None if deadline is None else max(0.0, deadline - time.monotonic())
            if not self._conn.poll(left):
                return None
            got, res, secs = self._conn.recv()
            if got == rid:
                return res, secs
            self._patch_late(got, res, secs)

    def _patch_late(self, rid, res, secs):
        r = self._results.get(rid)
        if r is None or res is None or "error" in (res or {}):
            return
        self._fill(r, res, late=True, secs=secs)

    def drain(self):
        """Collect any finished late answers (call at the end of a run)."""
        if self._conn is None:
            return
        while self._conn.poll(0):
            got, res, secs = self._conn.recv()
            self._patch_late(got, res, secs)

    def close(self, wait_s: float = 0.0):
        if self._conn is not None:
            if wait_s:
                t_end = time.monotonic() + wait_s
                while time.monotonic() < t_end and self._pending():
                    self._recv_until(-1, min(1.0, t_end - time.monotonic()))
            self.drain()
            try:
                self._conn.send(None)
            except Exception:
                pass
        if self._proc is not None:
            self._proc.join(timeout=0.5)
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(timeout=1)
        self._proc = self._conn = None
        for st in self._local.values():  # give the card back
            if getattr(st, "lock", None) is not None and st.lock.held:
                st.C.close()
                st.lock.release()

    def _pending(self):
        return any(r.status == "timeout" for r in self._results.values())

    # ------------------------------------------------------------ result assembly
    def _fill(self, r: DlaResult, res: dict, late=False, secs=None):
        prim = self.views[0]
        dims = {}
        stats = {}
        for (v, _p, _s), (dim, st, *where) in res.items():
            if v == prim and where:
                r.extra["device"] = where[0]
            dims.setdefault(v, []).append(dim)
            stats.setdefault(v, []).append(st)
        if prim in dims:
            vals = dims[prim]
            st = stats[prim]
            final = [x for x, t in zip(vals, st) if t in ("exact", "saturated")]
            if len(final) == len(vals):
                if len(set(vals)) > 1:
                    r.status = "draw_mismatch"
                    r.extra["dims_by_draw"] = vals
                else:
                    r.status = ("saturated" if "saturated" in st else "exact") + ("_late" if late else "")
                r.dim = max(vals)
                r.lower_bound = r.dim
            else:
                r.status = "cap" if "cap" in st else ("skipped" if "skipped" in st else "timeout")
                r.lower_bound = max(vals)
                r.dim = None if r.status != "skipped" else r.dim
        for v in self.views[1:]:
            if v in self._invalid:
                key = "dim_" + v.replace(":", "_").replace("+", "p").replace("-", "m")
                r.extra[key] = None
                r.extra[key + "_status"] = "n/a"
                continue
            if v in dims:
                ok = all(t in ("exact", "saturated") for t in stats[v])
                key = "dim_" + v.replace(":", "_").replace("+", "p").replace("-", "m")
                if v == "block":
                    key = "dim_block"
                r.extra[key] = max(dims[v]) if ok else None
                if not ok:
                    r.extra[key + "_lb"] = max(dims[v])
        if late:
            r.extra["finished_after_s"] = round(secs or 0.0, 3)
            if self.rule == "" and r.dim is not None:
                self._cache[frozenset(r.generators)] = r.dim

    # ------------------------------------------------------------ block view (main process, small)
    def _block_update(self, r: DlaResult):
        if "block" not in self.views:
            return
        pr = self.problem
        gens = list(self.gens.values())
        p = self.primes[0]
        t0 = time.monotonic()
        psi0 = pr.psi0
        nz = np.flatnonzero(np.abs(psi0) > 1e-12)
        try:
            if len(nz) == 1 and all(getattr(g, "kind", "") in ("antisym", "pauli", "perm") for g in gens):
                mats_nz = []
                block = _block_bfs_sparse(int(nz[0]), gens)
                r.extra["block_size"] = int(len(block))
                if all(gen_is_unit_string(g) for g in gens):
                    # incremental across steps while generators are only added and the block is unchanged
                    ids = list(self.gens.keys())
                    st_ = getattr(self, "_blk", None)
                    fb = frozenset(int(b) for b in block)
                    if st_ is None or st_["block"] != fb or ids[: len(st_["ids"])] != st_["ids"]:
                        st_ = self._blk = {
                            "ids": [],
                            "block": fb,
                            "SC": StringClosure(),
                            "RS": RestrictedSpan(block, p),
                        }
                    dl = None if self.time_cap is None else t0 + self.time_cap
                    n0 = len(st_["SC"]._sx)
                    st = st_["SC"].status
                    for gid in ids[len(st_["ids"]) :]:
                        g = self.gens[gid]
                        _, st = st_["SC"].add((int(g.terms[0][1]), int(g.terms[0][2])), deadline=dl)
                        st_["ids"].append(gid)
                        if st != "exact":
                            break
                    if st == "timeout":
                        _, st = st_["SC"].resume(deadline=dl)
                    new = list(zip(st_["SC"]._sx[n0:], st_["SC"]._sz[n0:]))
                    st_["RS"].add(new)
                    r.extra["dim_block"] = st_["RS"].total if st == "exact" else None
                    del mats_nz
                else:
                    if self._blk_timeouts >= self.abandon_after:
                        # it did not finish for several steps in a row and only grows while operators are added:
                        # stop spending time_cap per step, keep the last value as the lower bound
                        r.extra["dim_block"], r.extra["dim_block_lb"] = None, self._blk_lb
                        r.extra["block_seconds"] = round(time.monotonic() - t0, 4)
                        return
                    # incremental across steps while the block is unchanged and generators are only added
                    ids, fb = list(self.gens.keys()), block.tobytes()
                    st_ = getattr(self, "_blk_c", None)
                    if st_ is None or st_["block"] != fb or ids[: len(st_["ids"])] != st_["ids"]:
                        st_ = self._blk_c = {"ids": [], "block": fb, "C": LieClosure(
                            len(block), p, max_dim=_so_or_u(gens, len(block)), dim_cap=self.dim_cap,
                            mem_cap_gb=None if self.mem_cap is None else self.mem_cap / 4)}  # fmt: skip
                    C = st_["C"]
                    dl = None if self.time_cap is None else t0 + self.time_cap
                    if C.status == "timeout":
                        C.resume(dl)
                    while C.status not in ("timeout", "cap") and len(st_["ids"]) < len(ids):
                        gid = ids[len(st_["ids"])]
                        C.add_generator(self.gens[gid].gfp_sub(block, p, self.draws[0]), dl)
                        st_["ids"].append(gid)
                    done = C.status in ("exact", "saturated") and len(st_["ids"]) == len(ids)
                    r.extra["dim_block"] = C.dim if done else None
                    if r.extra["dim_block"] is None:
                        self._blk_timeouts += 1
                        self._blk_lb = max(self._blk_lb, C.dim)
                        r.extra["dim_block_lb"] = self._blk_lb
                    else:
                        self._blk_timeouts = 0
            else:
                v0 = _gfp_vector(psi0, p)
                if v0 is None:
                    return
                mats = [g.gfp(p, self.draws[0]) for g in gens]
                S = SP.krylov_block(v0, mats, p)
                r.extra["block_size"] = int(S.dim)
                if S.dim <= 512:
                    sub = [SP.restrict_to_span(M, S, p) for M in mats]
                    C = LieClosure(S.dim, p, dim_cap=self.dim_cap)
                    dl = None if self.time_cap is None else t0 + self.time_cap
                    for M in sub:
                        C.add_generator(M, dl)
                        if C.status in ("timeout", "cap"):
                            break
                    r.extra["dim_block"] = C.dim if C.status in ("exact", "saturated") else None
        except Exception as e:  # pragma: no cover
            r.extra["block_error"] = repr(e)
        r.extra["block_seconds"] = round(time.monotonic() - t0, 4)

    # ------------------------------------------------------------ public API
    def _request(self, cmd, payloads):
        t0 = time.monotonic()
        r = DlaResult(
            None,
            0,
            "timeout",
            0.0,
            self.views[0] if self.views else "",
            self.backend,
            list(self.gens.keys()),
            {"rule": self.rule} if self.rule else {},
        )
        if not self.enabled:
            r.status = "skipped"
            return r
        if self.abandoned:
            r.status = "abandoned"
            r.lower_bound = self._last_lb
            return r
        if self.use_worker:
            rid = self._send(cmd, payloads)
            self._results[rid] = r
            got = self._recv_until(rid, self.time_cap)
            if got is None:
                self._timeouts += 1
                r.lower_bound = int(self._progress.value) if self._progress is not None else 0
                r.status = "timeout"
                if self._timeouts >= self.abandon_after:
                    self.abandoned = True
                    self._last_lb = r.lower_bound
                    self.close()
            else:
                res, secs = got
                self._timeouts = 0
                if "error" not in res:
                    self._fill(r, res)
                else:
                    r.status = "error"
                    r.extra["error"] = res["error"]
        else:
            dl = None if self.time_cap is None else t0 + self.time_cap
            res = _handle(self._local, cmd, payloads, dl)
            self._timeouts = 0
            self._fill(r, res)
        r.seconds = time.monotonic() - t0
        if r.status.startswith(("exact", "saturated")):
            self._cache[frozenset(self.gens)] = r.dim
        self._last_lb = r.lower_bound
        self._block_update(r)
        return r

    def _skipped(self):
        view = self.views[0] if self.views else self.problem.kind
        r = DlaResult(None, 0, "skipped", 0.0, view, self.backend, list(self.gens), {"reason": self.skip_reason})
        self.last = r
        return self._live(r)

    def add(self, gen_id: str, gen) -> dict:
        """Add a distinct generator to the ansatz generator set. Returns the DlaResult as a dict."""
        if self.skip_reason:
            self.gens[gen_id] = gen
            return self._skipped()
        if gen_id in self.gens:
            r = self.current()
            r["new_generator"] = False
            return r
        self.gens[gen_id] = gen
        if self.views is None:
            self._setup([gen])
        try:
            payloads = self._add_payloads(gen)
        except MemoryError as e:  # dim g is a diagnostic: too large a matrix must not end the run
            self.skip_reason = f"the matrices for the exact closure do not fit in memory ({e}); dim g not computed"
            self.close()
            return self._skipped()
        r = self._request("add", payloads)
        r.extra["new_generator"] = True
        self.last = r
        return r.as_dict() if False else self._live(r)

    def _add_payloads(self, gen):
        dense = [v for v in self.views if v in ("full", "feasible") or v.startswith("sector:R")]
        if dense and self.mem_cap is not None and self.problem.d**2 * 8 >= self.mem_cap * 2**30:
            raise MemoryError(f"{self.problem.d} x {self.problem.d} table per operator")
        payloads = {}
        for vid in self.view_specs:
            if vid[0] == "block":
                continue
            pl = None if vid[0] in self._invalid else self._payload(vid[0], gen, vid[1], vid[2])
            if pl is None:
                self._invalid.add(vid[0])
            payloads[vid] = self._dual(vid, gen, pl)
        return payloads

    def _dual(self, vid, gen, pl):
        """With the GPU switch on: the payload plus the same generator modulo the GPU's prime, as a d x d matrix."""
        if pl is None or self.view_specs[vid][-1] != "auto":
            return pl
        from hpcqc.dla.gpu import P2_DEFAULT

        M = self._payload("full" if vid[0] == "sentence" else vid[0], gen, P2_DEFAULT, vid[2])
        return _Dual((pl, M.toarray().astype(np.float64) if hasattr(M, "toarray") else M))

    def finish(self, time_cap_s: float | None = None) -> dict:
        """Continue an unfinished (timed-out) closure until it is exact or saturated, for at most time_cap_s
        (None: no limit). Methods that act on dim g (select="dla_cap") need the finished value; logging does not.
        Returns the current result (status still "timeout" if the limit was hit)."""
        cur = self.current()
        if self.views is None or cur.get("status") != "timeout" or self.abandoned:
            return cur
        saved = self.time_cap
        self.time_cap = time_cap_s
        try:
            r = self._request("resume", None)
        finally:
            self.time_cap = saved
        r.extra.update({k: v for k, v in (self.last.extra if self.last else {}).items() if k not in r.extra})
        self.last = r
        return self._live(r)

    def add_many(self, items):
        r = None
        for gid, g in items:
            r = self.add(gid, g)
        return r

    def remove(self, gen_id: str) -> dict:
        """Remove a generator (its last copy left the ansatz). Rebuilds the closures (cached dims reused)."""
        if gen_id not in self.gens:
            return self.current()
        if self.skip_reason:
            del self.gens[gen_id]
            return self._skipped()
        del self.gens[gen_id]
        self._blk_timeouts = self._blk_lb = 0  # the block algebra may shrink: try it again
        key = frozenset(self.gens)
        payloads = {}
        for vid, spec in self.view_specs.items():
            if vid[0] == "block":
                continue
            payloads[vid] = (spec, [
                self._dual(vid, g, self._payload(vid[0], g, vid[1], vid[2])) for g in self.gens.values()
            ])
            payloads[vid] = (spec, [x for x in payloads[vid][1] if x is not None])
        if not self.gens:
            r = DlaResult(0, 0, "exact", 0.0, self.views[0], self.backend, [], {})
            self._send_reset_local(payloads)
            self.last = r
            return self._live(r)
        r = self._request("reset", payloads)
        if key in self._cache and r.dim is None:
            r.dim = self._cache[key]
        self.last = r
        return self._live(r)

    def _send_reset_local(self, payloads):
        if self.use_worker and self._conn is not None:
            rid = self._send("reset", payloads)
            self._recv_until(rid, self.time_cap)
        elif not self.use_worker:
            _handle(self._local, "reset", payloads, None)

    def current(self) -> dict:
        r = getattr(self, "last", None)
        if r is None:
            return {"dim": 0, "lower_bound": 0, "status": "exact", "seconds": 0.0, "space": "", "n_generators": 0}
        return self._live(r)

    def _live(self, r: DlaResult):
        """Return a dict view that stays linked to r (late patches visible at JSON-dump time)."""
        return _LiveDict(r)

    def delta(self, gen, mode="membership", time_cap_s: float = 1.0, limit: int | None = None):
        """Dimension a candidate would add to the current algebra (primary view, first draw).
        membership: 0 if in span, else None (unknown, > 0 plausible). one_bracket: rank of span U {g} U [g, basis]
        (a lower bound). full: capped closure of a copy. limit (full mode): stop the trial closure as soon as it has
        added more than `limit` dimensions; the value returned is then a lower bound > limit (cheap rejection for
        the hard algebra cap, select="dla_cap"). Returns (value or None, status); (None, "timeout") when time_cap_s is
        over, with and without the worker."""
        if self.views is None:
            return None, "empty"
        vid = (self.views[0], self.primes[0], self.draws[0])
        pl = self._payload(vid[0], gen, vid[1], vid[2])
        if pl is None:
            return None, "n/a"
        if self.use_worker:
            rid = self._send("delta", (vid, pl, mode, limit))
            got = self._recv_until(rid, time_cap_s)
            return (None, "timeout") if got is None else (got[0], "exact")
        dl = time.monotonic() + time_cap_s
        try:
            return _handle(self._local, "delta", (vid, pl, mode, limit), dl), "exact"
        except DeltaTimeout:
            return None, "timeout"
        except Exception as e:  # pragma: no cover
            return None, repr(e)


class _LiveDict(dict):
    """dict snapshot that refreshes from its DlaResult when serialized (late answers)."""

    def __init__(self, r: DlaResult):
        self._r = r
        super().__init__(r.as_dict())

    def refresh(self):
        self.clear()
        self.update(self._r.as_dict())
        return self


def _so_or_u(gens, d):
    if all(getattr(g, "kind", "") == "antisym" for g in gens):
        return d * (d - 1) // 2
    return d * d


def _gfp_vector(psi0, p):
    """Map a start state to GF(p): basis state -> unit vector; uniform superposition -> all-ones."""
    a = np.abs(psi0)
    nz = a > 1e-12
    if nz.sum() == 1:
        v = np.zeros(len(psi0))
        v[np.flatnonzero(nz)[0]] = 1
        return v
    if np.allclose(a[nz], a[nz][0]) and np.allclose(psi0[nz], psi0[nz][0]):
        return nz.astype(np.float64)
    return None


def _block_bfs_sparse(start, gens):
    """BFS over basis states connected by nonzero matrix elements (generators as sparse operators)."""
    import scipy.sparse as sps

    mats = []
    for g in gens:
        if g.kind == "antisym":
            mats.append(abs(g.A).tocsc())
        elif g.kind == "pauli":
            mats.append(abs(g.sparse()).tocsc())
        elif g.kind == "perm":
            mats.append(sps.csc_matrix(np.abs(g.dense())))
    seen = {start}
    frontier = [start]
    while frontier:
        nxt = []
        for i in frontier:
            for M in mats:
                col = M.indices[M.indptr[i] : M.indptr[i + 1]]
                for j in col:
                    j = int(j)
                    if j not in seen:
                        seen.add(j)
                        nxt.append(j)
        frontier = nxt
    return np.array(sorted(seen))
