"""The common loop. Static ansaetze, ADAPT families, pruning, feedback and search methods are all policies.

    s = policy.init_state(ctx)
    while not done:
        cands  = policy.propose(s, ctx)            # candidate structure changes
        scores = policy.score(s, cands, ctx)       # charges the budget (gradients, metric, ...)
        chosen, why = policy.select(s, cands, scores, ctx)   # [] + reason => converged
        s = policy.accept(s, chosen, ctx)          # append + optimise (or set feedback angles)
        s = policy.post_accept(s, ctx)             # pruning hook
        -> DLA tracker update (added / removed distinct generators), metrics, trace, log

State
    layers   list[Layer]; a Layer holds ops (generator, local parameter slot, scale) and its own parameters
    params   global parameter vector (concatenation over layers), trainable mask (PECT, feedback layers)
Generator set (the "ansatz algebra", spec 8.1): distinct generators of all parametrised ops in the circuit,
counted by multiplicity so that a generator leaves only when its last copy is removed.
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from hpcqc.core import progress
from hpcqc.core.ir import FixedGate, Op
from hpcqc.sim import numpy_sv as sv


@dataclass
class Layer:
    ops: list  # [(gen, slot or None, scale, fixed_angle)]
    params: list  # values of this layer's own slots
    name: str = ""
    kind: str = "mixer"  # 'qaoa' | 'mixer' | 'vqe' | 'feedback' | 'gate' | 'static'
    trainable: list | None = None
    meta: dict = field(default_factory=dict)

    def gens(self):
        return [g for g, slot, sc, fa in self.ops if not isinstance(g, FixedGate)]


class State:
    def __init__(self, problem):
        self.problem = problem
        self.layers: list[Layer] = []
        self.params = np.zeros(0)
        self.trainable = np.zeros(0, dtype=bool)
        self.psi = np.asarray(problem.psi0, dtype=complex)
        self.E = problem.energy(self.psi)
        self.step = 0
        self.info = {}
        self.history = []
        self.idle = None  # s -> bool for every angle: gates that the paper of the method leaves out of the circuit

    # --- structure
    def offsets(self):
        off, out = 0, []
        for L in self.layers:
            out.append(off)
            off += len(L.params)
        return out

    def add_layer(self, layer: Layer, index: int | None = None):
        tr = layer.trainable if layer.trainable is not None else [True] * len(layer.params)
        if index is None or index >= len(self.layers):
            self.layers.append(layer)
            self.params = np.concatenate([self.params, np.asarray(layer.params, dtype=float)])
            self.trainable = np.concatenate([self.trainable, np.asarray(tr, dtype=bool)])
        else:
            off = self.offsets()[index]
            self.layers.insert(index, layer)
            self.params = np.concatenate([self.params[:off], layer.params, self.params[off:]])
            self.trainable = np.concatenate([self.trainable[:off], np.asarray(tr, dtype=bool), self.trainable[off:]])

    def remove_layer(self, i: int) -> Layer:
        off = self.offsets()[i]
        L = self.layers.pop(i)
        k = len(L.params)
        L.params = list(self.params[off : off + k])
        self.params = np.delete(self.params, np.s_[off : off + k])
        self.trainable = np.delete(self.trainable, np.s_[off : off + k])
        return L

    def layer_params(self, i):
        off = self.offsets()[i]
        return self.params[off : off + len(self.layers[i].params)]

    def ops(self):
        out = []
        off = 0
        for L in self.layers:
            for g, slot, sc, fa in L.ops:
                if isinstance(g, FixedGate):
                    out.append(Op(g, None, tag="fixed"))
                elif slot is None:
                    out.append(Op(g, None, sc, fa, tag=L.kind))
                else:
                    out.append(Op(g, off + slot, sc, tag=L.kind))
            off += len(L.params)
        return out

    def gen_counter(self) -> Counter:
        """Distinct generators of the parametrised ops with multiplicity (spec 8.1 generator rule).
        Ops whose angle is 0 and frozen (inactive PECT parameters) are skipped unless the layer says
        `count_zero`. Gate-level circuits (fixed Clifford gates present): every rotation generator is
        conjugated by all fixed gates applied after it (plan 4.6), so the algebra is that of the circuit."""
        if self.layers and self.layers[-1].kind == "feedback":
            fast = self._feedback_counter()
            if fast is not None:
                return fast
        c = Counter()
        self.gen_objs = {}
        has_fixed = any(isinstance(g, FixedGate) for L in self.layers for g, *_ in L.ops)
        items = []
        off = 0
        for L in self.layers:
            for g, slot, _sc, fa in L.ops:
                if isinstance(g, FixedGate):
                    items.append(("fixed", g))
                    continue
                if slot is None:
                    if fa == 0:
                        continue
                else:
                    k = off + slot
                    if (
                        k < len(self.params)
                        and self.params[k] == 0
                        and not self.trainable[k]
                        and not L.meta.get("count_zero")
                    ):
                        continue
                items.append(("gen", g))
            off += len(L.params)
        if has_fixed:
            items = _conjugate_through_fixed(items)
        for kind, g in items:
            if kind == "gen":
                c[g.name] += 1
                self.gen_objs[g.name] = g
        return c

    def _feedback_counter(self):
        """gen_counter for circuits made of feedback layers only: such layers are never changed or removed, so only the
        new ones are counted (2,000 layers: 0.01 s instead of 15 s). None: not such a circuit."""
        n, last, c, objs = getattr(self, "_fb_count", (0, None, Counter(), {}))
        if n > len(self.layers) or (n and self.layers[n - 1] is not last):
            n, c, objs = 0, Counter(), {}
        for L in self.layers[n:]:
            if L.kind != "feedback" or not L.meta.get("count_zero"):
                return None
            for g, slot, _sc, fa in L.ops:
                if isinstance(g, FixedGate):
                    return None
                if slot is None and fa == 0:
                    continue
                c[g.name] += 1
                objs[g.name] = g
        self._fb_count = (len(self.layers), self.layers[-1], c, objs)
        self.gen_objs = dict(objs)
        return Counter(c)

    def cnots(self):
        """CNOTs of the whole circuit (core/circuit_cost.py), None if an operator has no qubit form. Counted once per
        layer; a layer whose operators change is counted again."""
        from hpcqc.core.circuit_cost import circuit_cnots

        tot = 0
        for L in self.layers:
            key = len(L.ops) if L.kind == "feedback" else tuple(id(o[0]) for o in L.ops)
            seen = L.__dict__.get("_cnots")
            if seen is None or seen[0] != key:
                seen = L.__dict__["_cnots"] = (key, circuit_cnots(L.ops))
            if seen[1] is None:
                return None
            tot += seen[1]
        return tot

    def refresh(self, ctx):
        self.psi = ctx.engine.run(self.ops(), self.params, self.problem.psi0)
        self.E = self.problem.energy(self.psi)
        return self

    def copy(self):
        s = State.__new__(State)
        s.__dict__.update(self.__dict__)
        s.layers = [Layer(list(L.ops), list(L.params), L.name, L.kind, L.trainable, dict(L.meta)) for L in self.layers]
        s.params = self.params.copy()
        s.trainable = self.trainable.copy()
        s.info = dict(self.info)
        return s

    @property
    def n_params(self):
        return int(len(self.params))

    def n_layers(self, kind=None):
        return sum(1 for L in self.layers if kind is None or L.kind == kind)


_CONJ_CACHE = {}


def conjugate_string(x, z, gates, n):
    """W P W^dag for Clifford gates applied in order (nearest first); returns (x', z') (sign dropped)."""
    from hpcqc.core.conventions import wire_bit

    for G in gates:
        nm = G.name
        if nm == "h":
            b = wire_bit(G.wires[0], n)
            xb, zb = x & b, z & b
            x, z = (x & ~b) | zb, (z & ~b) | xb
        elif nm in ("s", "sdg"):
            b = wire_bit(G.wires[0], n)
            if x & b:
                z ^= b
        elif nm in ("cx", "cnot"):
            c, t = (wire_bit(w, n) for w in G.wires)
            if x & c:
                x ^= t
            if z & t:
                z ^= c
        elif nm == "cz":
            a, b = (wire_bit(w, n) for w in G.wires)
            if x & b:
                z ^= a
            if x & a:
                z ^= b
        elif nm == "swap":
            a, b = (wire_bit(w, n) for w in G.wires)
            for m in ("x", "z"):
                v = x if m == "x" else z
                va, vb = bool(v & a), bool(v & b)
                v = (v & ~(a | b)) | (b if va else 0) | (a if vb else 0)
                if m == "x":
                    x = v
                else:
                    z = v
        elif nm in ("x", "z"):
            pass
        else:
            raise ValueError(f"cannot conjugate through {nm}")
    return x, z


def _conjugate_through_fixed(items):
    from hpcqc.core.generators import PauliSum, pauli_name

    out = []
    fixed_after = []
    for kind, g in reversed(items):
        if kind == "fixed":
            fixed_after.append(g)
            continue
        if not fixed_after:
            out.append((kind, g))
            continue
        if getattr(g, "kind", "") != "pauli" or len(g.terms) != 1:
            out.append((kind, g))  # non-Pauli generator: left unconjugated (documented limitation)
            continue
        _, x, z = g.terms[0]
        n = g.n
        xx, zz = conjugate_string(int(x), int(z), list(reversed(fixed_after)), n)
        key = (xx, zz, n)
        if key not in _CONJ_CACHE:
            _CONJ_CACHE[key] = PauliSum(pauli_name(xx, zz, n), n, [(1.0, xx, zz)])
        out.append((kind, _CONJ_CACHE[key]))
    return list(reversed(out))


@dataclass
class Candidate:
    name: str
    gens: list  # generators to append (one; several for MVP-CEO)
    with_cost: bool = False
    meta: dict = field(default_factory=dict)


class Ctx:
    """Everything a policy needs besides the state."""

    def __init__(
        self,
        problem,
        engine=sv,
        budget=None,
        tracker=None,
        logger=None,
        trace=None,
        opt_spec=None,
        rng=None,
        params=None,
        diagnostics=None,
    ):
        from hpcqc.core.budget import BudgetCounter

        self.problem = problem
        self.engine = engine
        self.budget = budget or BudgetCounter(None)
        self.tracker = tracker
        self.logger = logger
        self.trace = trace
        self.opt_spec = opt_spec
        self.rng = rng or np.random.default_rng(0)
        self.params = params or {}
        self.diag = diagnostics or {}
        self.t0 = time.time()

    def optimize(self, s: State, spec=None, obj_scale=1.0):
        """obj_scale: optimise obj_scale * E (same minimiser; makes absolute optimiser tolerances relative)."""
        from hpcqc.core.optim import minimize

        ops = s.ops()
        pr = self.problem

        progress.phase("optimising", step=s.step + 1, params=len(s.params), evals=0)
        nev = [0]

        def fg(x):
            E, g = self.engine.energy_grad(ops, x, pr.psi0, pr.H)
            nev[0] += 1
            progress.tick(evals=nev[0], E=float(E))
            return (E, g) if obj_scale == 1.0 else (obj_scale * E, obj_scale * np.asarray(g))

        res = minimize(fg, s.params, spec or self.opt_spec, self.budget, mask=s.trainable, rng=self.rng)
        s.params = res.x
        s.refresh(self)
        s.info["opt"] = res.summary()
        return res


class Policy:
    """Base class: override the hooks. `name`, `family` are set by the registry."""

    # which operators generate the ansatz algebra (written into every result); subclasses override
    dla_rule = "{H_C (if cost layer)} + distinct selected operators; removed with the last copy (spec 8.1)"
    name = "base"
    family = 0
    defaults: dict = {}

    def __init__(self, **params):
        self.p = {**self.defaults, **params}

    def init_state(self, ctx) -> State:
        return State(ctx.problem)

    def propose(self, s, ctx):
        return []

    def score(self, s, cands, ctx):
        return np.zeros(len(cands))

    def select(self, s, cands, scores, ctx):
        if not cands:
            return [], "no candidates"
        return [cands[int(np.argmax(scores))]], None

    def accept(self, s, chosen, ctx) -> State:
        return s

    def post_accept(self, s, ctx) -> State:
        return s

    def done(self, s, ctx):
        return False, None

    def describe(self):
        return {"name": self.name, "family": self.family, "params": _jsonable(self.p)}

    def hint_generators(self, ctx):
        """Generators that may appear (for choosing the DLA backend). Default: cost + pool."""
        out = []
        pr = ctx.problem
        if getattr(self, "cost_layer", False):
            out.append(pr.HC)
        try:
            out += pr.pool(self.p.get("pool"))
        except Exception:
            pass
        return out


def _jsonable(d):
    out = {}
    for k, v in d.items():
        if isinstance(v, (int, float, str, bool, type(None))):
            out[k] = v
        elif isinstance(v, (list, tuple)) and all(isinstance(a, (int, float, str, bool)) for a in v):
            out[k] = list(v)
        else:
            out[k] = str(v)
    return out


def grow(policy: Policy, ctx: Ctx, max_steps: int = 1_000_000):
    """Run a policy to completion. Returns the final State (logger holds the record)."""
    progress.phase("preparing the start state", step=0)
    s = policy.init_state(ctx)
    gens_prev = Counter()
    _after_step(policy, s, ctx, gens_prev, initial=True)
    gens_prev = s.gen_counter()
    reason = None
    while s.step < max_steps:
        stop, why = policy.done(s, ctx)
        if stop:
            reason = why
            break
        if ctx.budget.exhausted():
            reason = "budget"
            break
        if ctx.diag.get("max_wall_s") and time.time() - ctx.t0 > ctx.diag["max_wall_s"]:
            reason = "time_limit"
            break
        ctx.budget.step = s.step + 1
        b0 = ctx.budget.snapshot()
        progress.phase("proposing candidates", step=s.step + 1)
        cands = policy.propose(s, ctx)
        s.info["n_candidates"] = len(cands)
        progress.phase("scoring candidates", step=s.step + 1, total=len(cands))
        scores = policy.score(s, cands, ctx)
        progress.phase("selecting", step=s.step + 1, total=len(cands))
        chosen, why = policy.select(s, cands, scores, ctx)
        if not chosen:
            reason = why or "converged"
            break
        sel_units = ctx.budget.used - b0["used"]
        progress.phase("adding to the circuit", step=s.step + 1, chosen=", ".join(c.name for c in chosen)[:120])
        s = policy.accept(s, chosen, ctx)
        progress.phase("pruning check", step=s.step + 1)
        s = policy.post_accept(s, ctx)
        s.step += 1
        s.info["budget_step"] = ctx.budget.used - b0["used"]
        s.info["budget_sel"] = sel_units
        s.info["chosen"] = [c.name for c in chosen]
        gens_prev = _after_step(policy, s, ctx, gens_prev)
    else:
        reason = "max_steps"
    s.info["stop_reason"] = reason
    progress.phase("finishing", step=s.step, stop=str(reason))
    if ctx.tracker is not None:
        ctx.tracker.close(wait_s=ctx.diag.get("dla_wait_at_end_s", 0.0))
    if ctx.logger is not None:
        ctx.logger.finish(s, ctx, reason)
    if ctx.trace is not None:
        ctx.trace.finish(s, ctx, reason)
    return s


def _after_step(policy, s, ctx, gens_prev, initial=False):
    """DLA update, metrics, logging and trace after a structural change."""
    pr = ctx.problem
    gens_now = s.gen_counter()
    dla = None
    if ctx.tracker is not None and ctx.tracker.enabled:
        progress.phase("Lie algebra (dim g)", step=s.step)
        added = [g for g in gens_now if g not in gens_prev]
        removed = [g for g in gens_prev if g not in gens_now]
        for gname in removed:
            dla = ctx.tracker.remove(gname)
        for gname in added:
            dla = ctx.tracker.add(gname, s.gen_objs[gname])
        if dla is None:
            dla = ctx.tracker.current()
        if removed:
            dla["removed"] = removed
    progress.phase("measuring (metrics, rank)", step=s.step)
    m = pr.metrics(s.psi)
    rank = None
    if ctx.diag.get("metric_rank", True) and s.n_params and s.n_params <= ctx.diag.get("metric_rank_max_params", 400):
        # incremental forward-mode tangents (exact): reused while the circuit only grows and old angles are fixed
        # (feedback methods); recomputed otherwise. FALQON test T12: 57 s of 59 s were O(L^2)-per-step recomputation.
        cache = getattr(ctx, "_tangents", None)
        if cache is None:
            cache = ctx._tangents = sv.TangentCache()
        try:
            rank = sv.metric_rank_cached(cache, s.ops(), s.params, pr.psi0, s.n_params)
        except Exception:
            rank = None
    try:  # circuit cost: Pauli-gadget CNOTs on qubit problems; the problem's own hardware circuit where it has one
        hw = getattr(pr, "circuit_cnots", None)  # e.g. TSP tour encoding: the one-hot circuit (tsp_circuits.py)
        cnots = hw(s.ops())[0] if hw is not None else (s.cnots() if pr.kind != "feasible" else None)
    except Exception:
        cnots = None
    all_gates = None
    if s.idle is not None and cnots is not None:  # a paper that leaves gates of angle zero out is counted without them
        from hpcqc.core.circuit_cost import circuit_cnots

        off, all_gates = s.idle(s), cnots
        ops = [o for o in s.ops() if o.param is None or not off[o.param]]
        cnots = hw(ops)[0] if hw is not None else circuit_cnots(ops)
    dH = None
    try:  # energy spread dH = sqrt(<H^2> - <H>^2): 0 exactly at an eigenstate (diagnostic, not charged)
        from hpcqc.sim import device as _D

        _xp = _D.xp_of(s.psi)
        v = pr.H.matvec(s.psi)
        e = float(_xp.vdot(s.psi, v).real)
        dH = float(np.sqrt(max(float(_xp.vdot(v, v).real) - e * e, 0.0)))
    except Exception:
        dH = None
    rec = {
        "step": s.step,
        "E": m["E"],
        "dH": dH,
        "metrics": m,
        "n_params": s.n_params,
        "n_layers": len(s.layers),
        "cnots": cnots,
        **({} if all_gates is None else {"cnots_all_gates": all_gates}),
        "n_cost_layers": sum(1 for L in s.layers if L.kind == "qaoa" or L.meta.get("cost")),
        "budget": ctx.budget.used,
        "budget_step": s.info.get("budget_step", 0),
        "budget_sel": s.info.get("budget_sel", 0),
        "wall_s": round(time.time() - ctx.t0, 4),
        "chosen": s.info.get("chosen", []),
        "selection": s.info.pop("selection", None),
        "n_candidates": s.info.pop("n_candidates", None),
        "opt": s.info.pop("opt", None),
        "prune": s.info.pop("prune", None),
        "feedback": s.info.pop("feedback", None),
        "extra": s.info.pop("extra", None),
        "dla": dla,
        "metric_rank": rank,
        "n_generators": len(gens_now),
        "gens_added": [g for g in gens_now if g not in gens_prev],  # what `hpcqc add-dla` needs to log dim g later
        "gens_removed": [g for g in gens_prev if g not in gens_now],
        "reached": pr.reached(m),
    }
    if ctx.diag.get("noise") and ctx.diag.get("noise_every_step"):  # opt-in: the same circuit with gate errors
        progress.phase("running the circuit with noise", step=s.step)
        rec["noise"] = ctx.diag["noise"](s)
    s.history.append(rec)
    if ctx.logger is not None:
        ctx.logger.step(rec, psi=s.psi)
    if ctx.trace is not None:
        ctx.trace.step(rec, s, ctx, initial=initial)
    return gens_now
