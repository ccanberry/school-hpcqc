"""Family 3: feedback-based growth (no classical optimiser).

FALQON (Magann 2022; spec 7): layer k = exp(-i beta_k dt H_d) exp(-i dt H_p), beta_1 = 0,
    beta_{k+1} = -A_k,  A_k = <i[H_d, H_p]> = 2 Im <psi|H_p H_d|psi>   (1 unit per layer)
FQA (Larsen, Grace, Baczewski, Magann 2023, arXiv:2303.02917; checked 2026-12-08):
    fqa        one driver: H_d = H_1 (one-body part of the molecular Hamiltonian, Sec. 3.2) or H_d = T (hopping
               term of Fermi-Hubbard, Sec. 3.1); H_p = H; beta_k = -A_{k-1} (Eq. 16-17); start in the ground state
               of the driver in the N, S_z sector (problem option start=driver, presets h2d / h4d / hubbard2x2d);
               dt = 0.01 (the paper's runs). Bound: dt <= 1 / (4 ||H_p|| ||H_d||^2) (Eq. 18).
    fqa_multi  App. B: the driver split into groups of mutually commuting terms, one feedback angle per group,
               beta^j_k = -<i[H_j, H]> (Eq. 43). (The paper's groups are the four hopping sets Hh1, Hv1, Hh2, Hv2;
               here a greedy partition of the driver's Pauli terms into commuting groups.)
    fqa_pool   OUR variant (the pre-2026-12-08 `fqa`): one feedback angle per pool operator (city swaps for the
               feasible TSP, fermionic excitations, exchange, X_i). Not Larsen's algorithm.
FALQON-C: methods/feedback/__init__.py.
Feedback layers are not trainable: their angles are stored as parameters with trainable = False.
"""

from __future__ import annotations

import numpy as np

from hpcqc.core.policy import Candidate, Layer, Policy, State


class FalqonPolicy(Policy):
    """FALQON / multi-driver FQA: feedback law beta_{k+1} = -A_k, one layer per step."""

    dla_rule = "fixed set {H_C, mixer(s)} (spec 8.1)"
    defaults = dict(dt=0.05, layers=400, drivers=None, stop_at_target=False, hp="H", center=True)

    def init_state(self, ctx):
        pr = ctx.problem
        self.Hp = pr.H
        drv = self.p.get("drivers")
        if drv is None:
            self.drivers = [pr.mixer]
        elif isinstance(drv, str):
            self.drivers = pr.pool(drv)
        else:
            self.drivers = list(drv)
        self.betas = np.zeros(len(self.drivers))
        if self.p.get("center") and pr.kind == "feasible":
            # spec 7: TSP feasible uses diag(L) - mean (only a global phase in the layer; signal unchanged)
            pass
        return State(pr)

    def hint_generators(self, ctx):
        pr = ctx.problem
        drv = self.p.get("drivers")
        return [pr.H] + ([pr.mixer] if drv is None else (pr.pool(drv) if isinstance(drv, str) else list(drv)))

    def done(self, s, ctx):
        if s.step >= self.p["layers"]:
            return True, f"layers={self.p['layers']}"
        if self.p["stop_at_target"] and s.history and s.history[-1]["reached"]:
            return True, "target reached"
        return False, None

    def propose(self, s, ctx):
        return [Candidate("layer", self.drivers)]

    def select(self, s, cands, scores, ctx):
        return cands, None

    def accept(self, s, chosen, ctx):
        dt = self.p["dt"]
        ops = [(self.Hp, 0, 1.0, 0.0)]
        params = [dt]
        for j, D in enumerate(self.drivers):
            ops.append((D, len(params), 1.0, 0.0))
            params.append(self.betas[j] * dt)
        L = Layer(
            ops,
            params,
            name=f"falqon{s.step + 1}",
            kind="feedback",
            trainable=[False] * len(params),
            meta={"cost": True, "count_zero": True},
        )
        s.add_layer(L)
        # apply only the new layer to the current state (exact, O(1) per layer)
        s.psi, s.E, A = ctx.engine.feedback_step(self.Hp, self.drivers, self.betas, dt, s.psi, ctx.problem.H)
        ctx.budget.charge("falqon_feedback", 2 * len(self.drivers))  # each value is the slope of one driver
        self.betas.copy()
        self.betas = -A
        fb = (
            {"A": float(A[0]), "beta_next": float(self.betas[0])}
            if len(A) == 1
            else {"A_max": float(np.max(np.abs(A))), "beta_next": [round(float(b), 5) for b in self.betas]}
        )
        s.info["feedback"] = fb
        return s


class FqaPoolPolicy(FalqonPolicy):
    """Our multi-driver variant: one feedback angle per pool operator (not Larsen's FQA)."""

    defaults = dict(FalqonPolicy.defaults, drivers="auto")

    def init_state(self, ctx):
        pr = ctx.problem
        if self.p.get("drivers") in (None, "auto"):
            if pr.kind == "feasible":
                self.p["drivers"] = "city"
            elif pr.kind == "molecule":
                self.p["drivers"] = "fermionic"
            elif "hubbard" in pr.tags:
                self.p["drivers"] = "exchange"
            else:
                self.p["drivers"] = "x_single"
        return super().init_state(ctx)


def commuting_groups(Hd):
    """Greedy partition of a PauliSum's terms into groups of pairwise commuting strings, as PauliSums."""
    from hpcqc.core.generators import PauliSum

    groups = []
    for c, x, z in Hd.terms:
        if not (x or z):
            continue
        for g in groups:
            if all(not (bin((int(x) & int(z2)) ^ (int(z) & int(x2))).count("1") & 1) for _, x2, z2 in g):
                g.append((c, x, z))
                break
        else:
            groups.append([(c, x, z)])
    return [PauliSum(f"{Hd.name}_{k}", Hd.n, g) for k, g in enumerate(groups)]


class FqaPolicy(FalqonPolicy):
    """FQA (Larsen 2023): FALQON-type feedback with the fermionic driver H_1 or T, from the driver ground state."""

    defaults = dict(FalqonPolicy.defaults, dt=0.01, drivers=None, split=False)

    def init_state(self, ctx):
        pr = ctx.problem
        if not hasattr(pr, "fqa_driver"):
            raise ValueError("fqa needs a molecule or Fermi-Hubbard problem (driver H_1 or T)")
        Hd = pr.fqa_driver()
        self.Hp = pr.H
        self.drivers = commuting_groups(Hd) if self.p["split"] else [Hd]
        self.betas = np.zeros(len(self.drivers))
        from hpcqc.core.policy import State

        if ctx.trace:
            ctx.trace.method_line(
                f"fqa: driver {Hd.name} ({len(Hd.terms)} terms) as {len(self.drivers)} "
                f"controlled group(s); start: {pr.meta.get('start', 'problem default')}",
                1,
            )
        return State(pr)

    def hint_generators(self, ctx):
        pr = ctx.problem
        Hd = pr.fqa_driver()
        return [pr.H] + (commuting_groups(Hd) if self.p["split"] else [Hd])
