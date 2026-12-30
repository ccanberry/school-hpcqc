"""Static controls (family 0): fixed-depth QAOA, layerwise QAOA (spec control), HEA-VQE.

qaoa            all p layers at once, optimised together. param_init:
                linear_ramp (default, alias conventional): gamma_l = (l+1)/p * dt, beta_l = (1 - l/p) * dt, the
                    annealing-inspired start that avoids the flat region around zero angles;
                heuristic: every gamma = gamma, beta = beta; random: U(0, 2pi) (seeded);
                    random_pi: U(-pi, pi); small: U(-0.1, 0.1).
                multi_angle (default off): one angle per term of H_C and of the mixer (ma-QAOA, Herrman 2022),
                the rival in the AHWO-QAOA paper.
qaoa_layerwise  one layer per step with the fixed mixer; new layer (0.01, 0); re-optimise all; 3 init seeds:
                first-layer angles U(-0.1, 0.1) (spec 5.2). No selection cost.
hea_vqe         StronglyEntangling-style ansatz: per layer Rot(phi, theta, omega) = RZ RY RZ on every
                qubit, then a CNOT ring; L layers, all optimised together.
"""

from __future__ import annotations

import numpy as np

from hpcqc.core.conventions import wire_bit
from hpcqc.core.generators import PauliSum, pauli_masks
from hpcqc.core.ir import FixedGate
from hpcqc.core.policy import Candidate, Layer, Policy, State
from hpcqc.methods.grow.adapt import AdaptPolicy
from hpcqc.problems import pools as P


def _mixer(pr, name):
    if name in (None, "auto", "standard", "default"):
        return pr.mixer
    if name in ("x", "sumx"):
        return P.sum_x(pr.n)
    return pr.pool(name)[0]


def single_terms(g):
    """the terms of a Pauli sum as generators of their own"""
    if not isinstance(g, PauliSum):
        raise ValueError("multi_angle needs a cost and a mixer made of Pauli terms")
    return [PauliSum(f"{g.name}{k}", g.n, [t], generic=True) for k, t in enumerate(g.terms) if t[1] or t[2]]


class QaoaPolicy(Policy):
    """Fixed-depth QAOA, all layers optimised together."""

    dla_rule = "fixed set {H_C, mixer(s)} (spec 8.1)"
    defaults = dict(p=2, mixer="auto", param_init="linear_ramp", gamma=0.01, beta=0.01, dt=0.75, seed=0,
                    multi_angle=False)  # fmt: skip

    def init_state(self, ctx):
        self.built = False
        return State(ctx.problem)

    def hint_generators(self, ctx):
        gens = [ctx.problem.HC, _mixer(ctx.problem, self.p["mixer"])]
        return [t for g in gens for t in single_terms(g)] if self.p["multi_angle"] else gens

    def done(self, s, ctx):
        return (True, f"p={self.p['p']} optimised") if self.built else (False, None)

    def propose(self, s, ctx):
        return [Candidate(f"QAOA(p={self.p['p']})", [])]

    def select(self, s, cands, scores, ctx):
        return cands, None

    def accept(self, s, chosen, ctx):
        pr = ctx.problem
        M = _mixer(pr, self.p["mixer"])
        p = self.p["p"]
        rng = np.random.default_rng(self.p["seed"])
        init = self.p["param_init"]
        for l in range(p):
            if init == "heuristic":
                g, b = self.p["gamma"], self.p["beta"]
            elif init == "random":
                g, b = rng.uniform(0, 2 * np.pi, 2)
            elif init in ("conventional", "linear_ramp"):
                g, b = (l + 1) / p * self.p["dt"], (1 - l / p) * self.p["dt"]
            elif init == "random_pi":
                g, b = rng.uniform(-np.pi, np.pi, 2)
            elif init == "small":
                g, b = rng.uniform(-0.1, 0.1, 2)
            else:
                raise ValueError(init)
            if self.p["multi_angle"]:
                C, X = single_terms(pr.HC), single_terms(M)
                x = [g] * len(C) + [b] * len(X)
                if init == "small":
                    x = rng.uniform(-0.1, 0.1, len(x)).tolist()
                s.add_layer(Layer([(t, k, 1.0, 0.0) for k, t in enumerate(C + X)], x, name=f"L{l + 1}", kind="qaoa",
                                  meta={"cost": True}))  # fmt: skip
                continue
            s.add_layer(
                Layer(
                    [(pr.HC, 0, 1.0, 0.0), (M, 1, 1.0, 0.0)], [g, b], name=f"L{l + 1}", kind="qaoa", meta={"cost": True}
                )
            )
        ctx.optimize(s)
        self.built = True
        return s


class LayerwisePolicy(AdaptPolicy):
    """Layerwise QAOA control: fixed mixer only, one layer per step, re-optimise all (spec 7)."""

    dla_rule = "fixed set {H_C, mixer(s)} (spec 8.1)"
    defaults = dict(AdaptPolicy.defaults, mixer="auto", init_seed=None, stop_at_target=True)

    def init_state(self, ctx):
        s = super().init_state(ctx)
        self.cost_layer = True
        M = _mixer(ctx.problem, self.p["mixer"])
        self.cands = [Candidate(M.name, [M])]
        self.rng = np.random.default_rng(self.p["init_seed"] if self.p["init_seed"] is not None else 0)
        return s

    def hint_generators(self, ctx):
        return [ctx.problem.HC, _mixer(ctx.problem, self.p["mixer"])]

    def score(self, s, cands, ctx):
        return np.ones(len(cands))

    def select(self, s, cands, scores, ctx):
        s.info["selection"] = None
        return [cands[0]], None

    def accept(self, s, chosen, ctx):
        first = not s.layers
        if first and self.p["init_seed"] is not None:
            g, b = self.rng.uniform(-0.1, 0.1, 2)
            self.p_init = (g, b)
            old = (self.p["init_gamma"], self.p["init_beta"])
            self.p["init_gamma"], self.p["init_beta"] = g, b
            s = super().accept(s, chosen, ctx)
            self.p["init_gamma"], self.p["init_beta"] = old
            return s
        return super().accept(s, chosen, ctx)


class HeaVqePolicy(Policy):
    """Hardware-efficient VQE: L layers of Rot + CNOT ring, optimised together."""

    dla_rule = "gate-level: rotations conjugated through later Clifford gates (plan 4.6)"
    defaults = dict(layers=2, seed=0, init_scale=0.1)

    def init_state(self, ctx):
        self.built = False
        return State(ctx.problem)

    def hint_generators(self, ctx):
        n = ctx.problem.n
        return [P.single(n, f"{o}{q}") for q in range(n) for o in "YZ"]

    def done(self, s, ctx):
        return (True, f"L={self.p['layers']} optimised") if self.built else (False, None)

    def propose(self, s, ctx):
        return [Candidate(f"HEA(L={self.p['layers']})", [])]

    def select(self, s, cands, scores, ctx):
        return cands, None

    def accept(self, s, chosen, ctx):
        pr = ctx.problem
        n = pr.n
        rng = np.random.default_rng(self.p["seed"])
        Z = [P.single(n, f"Z{q}") for q in range(n)]
        Y = [P.single(n, f"Y{q}") for q in range(n)]
        for l in range(self.p["layers"]):
            for q in range(n):
                ops = [(Z[q], 0, 0.5, 0.0), (Y[q], 1, 0.5, 0.0), (Z[q], 2, 0.5, 0.0)]
                s.add_layer(Layer(ops, list(rng.normal(0, self.p["init_scale"], 3)), name=f"Rot{l}.{q}", kind="gate"))
            r = l % (n - 1) + 1 if n > 1 else 0
            for q in range(n if n > 2 else n - 1):
                s.add_layer(
                    Layer([(FixedGate("cx", (q, (q + r) % n), n), None, 1.0, 0.0)], [], name=f"CX{q}", kind="gate")
                )
        ctx.optimize(s)
        self.built = True
        return s


class UccsdPolicy(Policy):
    """UCCSD as a fixed circuit, the rival of ADAPT-VQE in Grimsley 2019: every spin-conserving single and double
    excitation from an occupied to an empty orbital once
    (one Trotter step), doubles first, all angles trained together, start from the Hartree-Fock state (angles 0)."""

    dla_rule = "fixed set: all pool operators"
    defaults = dict(pool="fermionic", seed=0)

    def init_state(self, ctx):
        self.built = False
        return State(ctx.problem)

    def hint_generators(self, ctx):
        return ctx.problem.pool(self.p["pool"])

    def done(self, s, ctx):
        return (True, "UCCSD optimised") if self.built else (False, None)

    def propose(self, s, ctx):
        return [Candidate("UCCSD", [])]

    def select(self, s, cands, scores, ctx):
        return cands, None

    def accept(self, s, chosen, ctx):
        pool = list(ctx.problem.pool(self.p["pool"]))
        for g in sorted(pool, key=lambda g: (getattr(g, "meta", None) or {}).get("type") == "single"):
            s.add_layer(Layer([(g, 0, 1.0, 0.0)], [0.0], name=g.name, kind="vqe"))
        ctx.optimize(s)
        self.built = True
        return s


class HvaPolicy(Policy):
    """Hamiltonian variational ansatz for spin models (Wiersema 2020): a fixed pattern, all angles trained together.
    layers = 0: one more layer per step;
    layers = p: a circuit with p layers, trained once from small random angles.
    Ising model: the bonds, then the field, from the ground state of the field. Heisenberg model: neighbours are first
    joined into singlets (0,1), (2,3), ...; every layer
    turns the bonds between the pairs and then the bonds inside the pairs, XX + YY and ZZ with one angle each. Bonds of
    different strength keep their strength in the layer, as
    the weights of a graph do in QAOA. A new layer starts with small random angles, because all slopes are zero at the
    angles 0. free = True: every bond has its own angles."""

    dla_rule = "fixed set: the parts of the Hamiltonian"
    defaults = dict(layers=0, p_max=20, init_scale=0.2, seed=0, stop_at_target=True, free=False)

    def init_state(self, ctx):
        pr = ctx.problem
        n, s = pr.n, State(pr)
        self.rng, self.parts = np.random.default_rng(self.p["seed"]), []

        def word(x, z):
            on = [(q, bool(x & wire_bit(q, n)), bool(z & wire_bit(q, n))) for q in range(n)]
            return [(q, "Y" if a and b else "X" if a else "Z") for q, a, b in on if a or b]

        # strength of every bond, relative to the strongest one; all strings of a bond get the strength of its largest
        # string
        size = {}
        for c, x, z in pr.H.terms:
            w = word(x, z)
            k = tuple(q for q, _ in w)
            size[k] = max(size.get(k, 0.0), abs(c)) if "Z" not in w[0][1] or len(w) == 1 else size.get(k, abs(c))
        most = {m: max(v for k, v in size.items() if len(k) == m) for m in {len(k) for k in size}}
        W = [word(x, z) for _, x, z in pr.H.terms]

        def part(name, words):
            groups = (
                [words]
                if not self.p["free"]
                else [
                    [w for w in words if tuple(q for q, _ in w) == k]
                    for k in dict.fromkeys(tuple(q for q, _ in w) for w in words)
                ]
            )
            for i, g in enumerate(groups):
                terms = [
                    (
                        round(size[tuple(q for q, _ in w)] / most[len(w)], 12),
                        *pauli_masks("".join(f"{o}{q}" for q, o in w), n),
                    )
                    for w in g
                ]
                self.parts.append(PauliSum(name + (f"_{i}" if self.p["free"] else ""), n, terms))

        if "heisenberg" in pr.tags:
            inside = lambda w: w[0][0] % 2 == 0 and w[1][0] == w[0][0] + 1  # noqa: E731
            for where, test in (("between", lambda w: not inside(w)), ("inside", inside)):
                B = [w for w in W if len(w) == 2 and test(w)]
                part(f"flips_{where}", [w for w in B if w[0][1] in "XY"])
                part(f"zz_{where}", [w for w in B if w[0][1] == "Z"])
            join = [P.single(n, f"X{q}Y{q + 1}") for q in range(0, n, 2)]
            best = min((np.pi / 4, -np.pi / 4), key=lambda a: self._pairs(pr, join, a, ctx).E)
            s = self._pairs(pr, join, best, ctx)
        else:
            part("bonds", [w for w in W if len(w) == 2])
            part("field", [w for w in W if len(w) == 1])
        return s

    @staticmethod
    def _pairs(pr, join, angle, ctx):
        s = State(pr)
        s.add_layer(Layer([(g, None, 1.0, angle) for g in join], [], name="pairs", kind="static"))
        s.refresh(ctx)
        return s

    def hint_generators(self, ctx):
        return [ctx.problem.H]

    def done(self, s, ctx):
        if self.p["stop_at_target"] and s.history and s.history[-1]["reached"]:
            return True, "target reached"
        if self.p["layers"]:
            return (True, f"{self.p['layers']} layers optimised") if s.step else (False, None)
        return (True, f"p_max={self.p['p_max']}") if s.step >= self.p["p_max"] else (False, None)

    def propose(self, s, ctx):
        return [Candidate("HVA layer", [])]

    def select(self, s, cands, scores, ctx):
        return cands, None

    def accept(self, s, chosen, ctx):
        k = len(self.parts)
        for j in range(self.p["layers"] or 1):
            s.add_layer(
                Layer(
                    [(g, i, 1.0, 0.0) for i, g in enumerate(self.parts)],
                    list(self.rng.normal(0, self.p["init_scale"], k)),
                    name=f"HVA{s.step + j + 1}",
                    kind="vqe",
                )
            )
        ctx.optimize(s)
        return s


class MaQaoaPolicy(Policy):
    """Multi-angle QAOA (Herrman 2022, 2109.11455): the circuit of QAOA, but every edge and every node has its own
    angle in every layer. layers = 0: one more layer per step;
    layers = p: p layers, trained once. start = "small": random angles within +- init_scale (equal angles would stay
    equal on symmetric graphs); "ramp": the linear ramp of
    plain QAOA plus the same small random numbers; "eighths": random multiples of pi/8 between -pi and pi (2404.10743).
    There an edge has the cost (1 - ZZ)/2, so its angle
    counts half, and the weight of an edge is divided out."""

    dla_rule = "fixed set: every term of the cost and of the mixer"
    defaults = dict(layers=0, p_max=20, start="small", init_scale=0.1, dt=0.75, seed=0, stop_at_target=True)

    def init_state(self, ctx):
        if self.p["start"] not in ("small", "ramp", "eighths"):
            raise ValueError("start must be small, ramp or eighths")
        pr = ctx.problem
        self.rng, self.cost, self.mix = (
            np.random.default_rng(self.p["seed"]),
            single_terms(pr.HC),
            single_terms(pr.mixer),
        )
        s, size = State(pr), np.array([float(np.real(t.c[0])) for t in self.cost + self.mix])
        # Herrman 2022, Sec. II: "all unitary operators with an angle of zero may be excluded from the optimized
        # circuit" (zero after three decimals)
        s.idle = lambda s: np.round((np.asarray(s.params).reshape(-1, len(size)) * size).ravel(), 3) == 0
        return s

    def hint_generators(self, ctx):
        return single_terms(ctx.problem.HC) + single_terms(ctx.problem.mixer)

    def done(self, s, ctx):
        if self.p["stop_at_target"] and s.history and s.history[-1]["reached"]:
            return True, "target reached"
        if self.p["layers"]:
            return (True, f"{self.p['layers']} layers optimised") if s.step else (False, None)
        return (True, f"p_max={self.p['p_max']}") if s.step >= self.p["p_max"] else (False, None)

    def propose(self, s, ctx):
        return [Candidate("ma-QAOA layer", [])]

    def select(self, s, cands, scores, ctx):
        return cands, None

    def accept(self, s, chosen, ctx):
        T, k = self.cost + self.mix, len(self.cost)
        p = self.p["layers"] or 1
        for j in range(p):
            x = self.rng.uniform(-self.p["init_scale"], self.p["init_scale"], len(T))
            if self.p["start"] == "eighths":
                x = (
                    np.pi
                    / 8
                    * self.rng.integers(-8, 9, len(T))
                    * np.r_[[0.5 / t.c[0] for t in self.cost], np.ones(len(self.mix))]
                )
            if self.p["start"] == "ramp":
                x = x + self.p["dt"] * np.r_[np.full(k, (j + 1) / p), np.full(len(T) - k, 1 - j / p)]
            s.add_layer(
                Layer(
                    [(t, i, 1.0, 0.0) for i, t in enumerate(T)],
                    x.tolist(),
                    name=f"ma{s.step + j + 1}",
                    kind="qaoa",
                    meta={"cost": True},
                )
            )
        ctx.optimize(s)
        return s


class XqaoaPolicy(MaQaoaPolicy):
    """XQAOA (Vijendran 2024, 2302.04479): multi-angle QAOA with a rotation about Y on every node after the one about X.
    mixer = "x=y": both share one angle (the best form in the paper); "xy": two angles; "y": only Y. The paper uses one
    layer and random starts. start = "random": anywhere on the circle; "small": random angles within +- init_scale.
    cost = False leaves the edges out: the classical control of the paper (Eq. 23, one angle for every node)."""

    dla_rule = "fixed set: every term of the cost, X and Y on every node"
    defaults = dict(layers=1, p_max=20, mixer="x=y", start="random", init_scale=0.1, seed=0, cost=True,
                    stop_at_target=True)  # fmt: skip

    def init_state(self, ctx):
        if self.p["mixer"] not in ("x=y", "xy", "y") or self.p["start"] not in ("random", "small"):
            raise ValueError("mixer must be x=y, xy or y; start must be random or small")
        pr = ctx.problem
        self.rng = np.random.default_rng(self.p["seed"])
        self.cost, self.gates = self._one_layer(pr)
        k, n, w = len(self.cost), pr.n, np.array([float(np.real(t.c[0])) for t in self.cost])
        self.period = np.pi * np.r_[1 / np.abs(w), np.ones(n * (2 if self.p["mixer"] == "xy" else 1))]
        s, size = State(pr), len(self.period)

        def idle(s):
            """Vijendran 2024, Sec. IV B: an edge gate that ends at a multiple of a quarter turn is no gate, or two
            gates on single qubits (Z and Z), so it needs no CNOT (three decimals, as for multi-angle QAOA)"""
            x = np.asarray(s.params).reshape(-1, size)[:, :k] * w / (np.pi / 2)
            off = np.zeros((len(s.params) // size, size), bool)
            off[:, :k] = np.abs(x - np.round(x)) * np.pi / 2 < 5e-4
            return off.ravel()

        s.idle = idle
        return s

    def _one_layer(self, pr):
        """the terms of the cost, and the gates of one layer as (operator, number of its angle, factor, offset)"""
        cost, n = single_terms(pr.HC) if self.p["cost"] else [], pr.n
        k, X, Y = len(cost), [P.single(n, f"X{q}") for q in range(n)], [P.single(n, f"Y{q}") for q in range(n)]
        gates = [(t, i, 1.0, 0.0) for i, t in enumerate(cost)]
        gates += [] if self.p["mixer"] == "y" else [(g, k + q, 1.0, 0.0) for q, g in enumerate(X)]
        gates += [(g, k + q + (n if self.p["mixer"] == "xy" else 0), 1.0, 0.0) for q, g in enumerate(Y)]
        return cost, gates

    def hint_generators(self, ctx):  # may be called before init_state (DLA tracker setup)
        return [g for g, *_ in self._one_layer(ctx.problem)[1]]

    def propose(self, s, ctx):
        return [Candidate("XQAOA layer", [])]

    def accept(self, s, chosen, ctx):
        for j in range(self.p["layers"] or 1):
            x = self.rng.uniform(0, 1, len(self.period)) * self.period
            if self.p["start"] == "small":
                x = self.rng.uniform(-self.p["init_scale"], self.p["init_scale"], len(self.period))
            name, meta = f"x{s.step + j + 1}", {"cost": bool(self.cost)}
            s.add_layer(Layer(list(self.gates), x.tolist(), name=name, kind="qaoa", meta=meta))
        ctx.optimize(s)
        return s
