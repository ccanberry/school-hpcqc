"""PECT, parameter-efficient circuit training (Sim et al. 2021, arXiv:2010.00629, Sec. II, Alg. 1, Eq. 1), checked
against the paper 2026-12-08 (FINDINGS 3.6).

A fixed multi-layer ansatz with N parameters; only a subset of M = (1 - s) N parameters (global sparsity s) is
active. Inactive gates are the identity (angle 0).
    init      per layer l, M_l = (1 - s) N_l positions sampled uniformly; their values uniform in [-0.1, 0.1]
              (`init="small"`, the paper's rule for UCC-type layers) or in [0, 4 pi] (`init="wide"`, LDCA).
    round     local optimisation of the active parameters (others frozen at 0), then reallocation:
              1. prune every active parameter with |theta| < H (set to 0, deactivated); K_l pruned, R_l survived;
              2. threshold update (Alg. 1): K > (1 + delta) N_p -> H / 2;  K < (1 - delta) N_p -> 2 H;  else keep;
              3. grow K slots: layer l gets G_l = R_l / sum R * K (Eq. 1; rounded so the total is K, overflow beyond
                 a layer's free slots goes to random other layers), at random inactive positions, value 0.
    stop      |Delta E| < tol over `patience` rounds, oscillating energies in the last 4 rounds (signs of the
              changes alternate), or `rounds`.
Defaults: delta = 0.1 and H0 = 0.01 as in the paper; s = 0.5 and N_p = max(1, round(0.1 M)) are our choices (the
paper tunes them per ansatz, Table I).
Ansatz: QAOA with p = 10 layers (cost problems), or `reps` copies of the problem's pool in pool order (molecules:
the fermionic excitations, i.e. a UCC-like sequence; each copy is one layer).
Generators of the algebra: gates with active or nonzero parameters.
Before 2026-12-08: a fixed k_p smallest pruned per round, uniform regrowth, all angles started at 0.
"""

from __future__ import annotations

import numpy as np

from hpcqc.core.policy import Candidate, Layer, Policy, State
from hpcqc.problems.base import default_cost_layer


class PectPolicy(Policy):
    """PECT: train a fixed large ansatz with a rotating active parameter subset (adaptive pruning threshold)."""

    dla_rule = "gates with active or nonzero parameters"
    defaults = dict(
        ansatz="auto",
        sparsity=0.5,
        Np=None,
        H0=0.01,
        delta=0.1,
        init="small",
        rounds=60,
        tol=1e-7,
        patience=4,
        p=10,
        reps=2,
        pool=None,
        seed=0,
    )

    def init_state(self, ctx):
        pr = ctx.problem
        s = State(pr)
        self.rng = np.random.default_rng(self.p["seed"])
        cost = default_cost_layer(pr) if self.p["ansatz"] == "auto" else self.p["ansatz"] == "qaoa"
        if cost:
            for l in range(self.p["p"]):
                s.add_layer(
                    Layer(
                        [(pr.HC, 0, 1.0, 0.0), (pr.mixer, 1, 1.0, 0.0)],
                        [0.0, 0.0],
                        f"L{l + 1}",
                        "qaoa",
                        trainable=[False, False],
                        meta={"cost": True},
                    )
                )
        else:
            pool = pr.pool(self.p["pool"] or pr.default_pool)
            for r in range(self.p["reps"]):
                ops = [(g, j, 1.0, 0.0) for j, g in enumerate(pool)]
                s.add_layer(Layer(ops, [0.0] * len(pool), f"rep{r + 1}", "vqe", trainable=[False] * len(pool)))
        self.layer_of = np.concatenate([np.full(len(L.params), l) for l, L in enumerate(s.layers)])
        N = s.n_params
        M = max(1, int(round((1 - self.p["sparsity"]) * N)))
        self.M = M
        self.Np = self.p["Np"] or max(1, int(round(0.1 * M)))
        self.H = self.p["H0"]
        # M_l = (1 - s) N_l per layer, rounded so that the total is M
        Nl = np.bincount(self.layer_of)
        want = (1 - self.p["sparsity"]) * Nl
        Ml = np.floor(want).astype(int)
        for l in np.argsort(-(want - Ml))[: M - Ml.sum()]:
            Ml[l] += 1
        act = np.concatenate(
            [
                self.rng.choice(np.flatnonzero(self.layer_of == l), size=Ml[l], replace=False)
                for l in range(len(Nl))
                if Ml[l] > 0
            ]
        )
        s.trainable[:] = False
        s.trainable[act] = True
        # Sec. II: gates outside the active subset "are replaced by the identity operation, resulting in shorter
        # circuits"
        s.idle = lambda s: ~s.trainable & (s.params == 0)
        lo, hi = (-0.1, 0.1) if self.p["init"] == "small" else (0.0, 4 * np.pi)
        s.params[act] = self.rng.uniform(lo, hi, size=len(act))
        s.refresh(ctx)
        self.best = [s.E]
        return s

    def hint_generators(self, ctx):
        pr = ctx.problem
        if default_cost_layer(pr) and self.p["ansatz"] in ("auto", "qaoa"):
            return [pr.HC, pr.mixer]
        return pr.pool(self.p["pool"] or pr.default_pool)

    def done(self, s, ctx):
        if s.step >= self.p["rounds"]:
            return True, f"rounds={self.p['rounds']}"
        pat = self.p["patience"]
        if len(self.best) > pat and abs(self.best[-pat - 1] - self.best[-1]) < self.p["tol"]:
            return True, f"|dE| < {self.p['tol']:g} over {pat} rounds"
        if len(self.best) >= 5:
            d = np.diff(self.best[-5:])
            if np.all(np.abs(d) > self.p["tol"]) and np.all(np.sign(d[1:]) == -np.sign(d[:-1])):
                return True, "oscillating energies over the last 4 rounds"
        return False, None

    def propose(self, s, ctx):
        return [Candidate("round", [])]

    def select(self, s, cands, scores, ctx):
        return cands, None

    def accept(self, s, chosen, ctx):
        # One round of Alg. 1 = reallocate (prune + grow, from the previous round's trained angles), then train.
        # The first round only trains. Training last means every recorded step, and so the final result, is a trained
        # circuit; before 2026-12-21 the order was train -> prune -> grow, so a run that stopped right after a prune
        # reported the untrained circuit (maxcut10, seed 9002: r 0.81 instead of 0.90; FINDINGS 23.1).
        rec = self._reallocate(s, ctx) if len(self.best) > 1 else {"active": int(s.trainable.sum()), "pruned": 0}
        ctx.optimize(s)
        self.best.append(s.E)
        s.info["extra"] = {"pect": rec}
        return s

    def _reallocate(self, s, ctx):
        act = np.flatnonzero(s.trainable)
        nl = int(self.layer_of.max()) + 1
        prune = act[np.abs(s.params[act]) < self.H]
        K = len(prune)
        H_old = self.H
        if K > (1 + self.p["delta"]) * self.Np:
            self.H /= 2
        elif K < (1 - self.p["delta"]) * self.Np:
            self.H *= 2
        rec = {"active": len(act), "pruned": K, "H": H_old, "H_next": self.H}
        if K > 0:
            surv = np.bincount(self.layer_of[act[np.abs(s.params[act]) >= H_old]], minlength=nl).astype(float)
            s.params[prune] = 0.0
            s.trainable[prune] = False
            share = surv / surv.sum() * K if surv.sum() > 0 else np.full(nl, K / nl)
            G = np.floor(share).astype(int)
            for l in np.argsort(-(share - G))[: K - G.sum()]:
                G[l] += 1
            grown = []
            free = {
                l: list(self.rng.permutation(np.flatnonzero((self.layer_of == l) & ~s.trainable))) for l in range(nl)
            }
            extra = 0
            for l in range(nl):
                take = min(G[l], len(free[l]))
                grown += [free[l].pop() for _ in range(take)]
                extra += G[l] - take
            while extra > 0:  # overflow: random other layers with free slots
                ls = [l for l in range(nl) if free[l]]
                if not ls:
                    break
                grown.append(free[int(self.rng.choice(ls))].pop())
                extra -= 1
            grown = np.array(grown, dtype=int)
            if len(grown):
                s.trainable[grown] = True
                s.params[grown] = 0.0
            s.refresh(ctx)
            names = self._names(s)
            rec.update(pruned_names=[names[i] for i in prune], regrown=[names[i] for i in grown])
        return rec

    def _names(self, s):
        out = []
        for L in s.layers:
            for j in range(len(L.params)):
                out.append(f"{L.name}[{j}]")
        return out
