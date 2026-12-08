"""Static controls (family 0): fixed-depth QAOA, layerwise QAOA (spec control), HEA-VQE.

qaoa            all p layers at once, optimised together. param_init:
                linear_ramp (default, alias conventional): gamma_l = (l+1)/p * dt, beta_l = (1 - l/p) * dt, the
                    annealing-inspired start that avoids the flat region around zero angles;
                heuristic: every gamma = gamma, beta = beta; random: U(0, 2pi) (seeded).
qaoa_layerwise  one layer per step with the fixed mixer; new layer (0.01, 0); re-optimise all; 3 init seeds:
                first-layer angles U(-0.1, 0.1) (spec 5.2). No selection cost.
hea_vqe         StronglyEntangling-style ansatz: per layer Rot(phi, theta, omega) = RZ RY RZ on every
                qubit, then a CNOT ring; L layers, all optimised together.
"""

from __future__ import annotations

import numpy as np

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


class QaoaPolicy(Policy):
    """Fixed-depth QAOA, all layers optimised together."""

    dla_rule = "fixed set {H_C, mixer(s)} (spec 8.1)"
    defaults = dict(p=2, mixer="auto", param_init="linear_ramp", gamma=0.01, beta=0.01, dt=0.75, seed=0)

    def init_state(self, ctx):
        self.built = False
        return State(ctx.problem)

    def hint_generators(self, ctx):
        return [ctx.problem.HC, _mixer(ctx.problem, self.p["mixer"])]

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
            else:
                raise ValueError(init)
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
