"""AMA-QAOA+, adaptive mixer allocation (Ni et al. 2024, arXiv:2412.19621, Algorithm 1, Eq. 12-15, Table I).

    layer 1   exp(-i gamma H), then the moves M_v on floor(n/2) + 1 random nodes, one angle for all; train
    layer i   no cost layer; add moves one after the other: score = (1 - f1) (-mean E) + f1 mean |dE/dbeta| over 10
              random angles, all moves of the layer share the angle; stop at `add` moves or when the largest mean slope
              is below `grad`; then a random angle, train everything
    end       when the energy changed by at most 0.1 in each of the last two layers
Table I: add = floor(n/2), floor(n/3), floor(n/4), ...; grad = 0.01, 0.1, 0.1, ... for the layers 2, 3, 4 and later.
Training as in the paper: Adam until the energy changes by less than 0.01 in three steps in a row (train = "paper"), or
the optimiser of the config to the end (train = "full"). NOT in the paper, our choices: learning rate 0.1, random angles
from 0 to 2 pi, slopes averaged by size (it says that a larger average slope means a larger change); signed = True
averages them with their sign, the letter of Eq. 15."""

from __future__ import annotations

import numpy as np

from hpcqc.core.policy import Candidate, Layer, Policy, State


class AmaPolicy(Policy):
    """AMA-QAOA+: layers of constraint-keeping moves, chosen by average slope and average energy."""

    defaults = dict(pool="mis_moves", f1=1 / 3, samples=10, delta=0.1, train="paper", lr=0.1, inner_tol=0.01, seed=0,
                    p_max=30, signed=False)  # fmt: skip

    def init_state(self, ctx):
        if self.p["train"] not in ("paper", "full"):
            raise ValueError("train must be paper or full")
        self.rng, self.pool = np.random.default_rng(self.p["seed"]), ctx.problem.pool(self.p["pool"])
        self.E, self.stop = [], None
        return State(ctx.problem)

    def hint_generators(self, ctx):
        return [ctx.problem.HC, *ctx.problem.pool(self.p["pool"])]

    def done(self, s, ctx):
        if len(self.E) > 2 and max(abs(self.E[-1] - self.E[-2]), abs(self.E[-2] - self.E[-3])) <= self.p["delta"]:
            return True, f"energy changed by at most {self.p['delta']} in two layers"
        return (True, f"p_max={self.p['p_max']}") if s.step >= self.p["p_max"] else (False, None)

    def propose(self, s, ctx):
        return [Candidate(g.name, [g]) for g in self.pool]

    def score(self, s, cands, ctx):
        return np.zeros(len(cands))  # the moves of a layer are chosen one after the other, see select

    def _layer(self, s, ctx):
        """the moves of the next layer and the scores of each choice"""
        n, i, H, psi = ctx.problem.n, s.step + 1, ctx.problem.H, s.psi
        if i == 1:
            k = min(len(self.pool), n // 2 + 1)
            return sorted(self.rng.choice(len(self.pool), size=k, replace=False).tolist()), []
        most, least = max(1, n // min(i, 4)), 0.01 if i == 2 else 0.1
        B, free, take, log = self.rng.uniform(0, 2 * np.pi, self.p["samples"]), list(range(len(self.pool))), [], []
        # state and its derivative by the shared angle, for each random angle
        V = [(psi, np.zeros_like(psi)) for _ in B]
        while free and len(take) < most:
            rows = []
            for j in free:
                g, E, D = self.pool[j], [], []
                for b, (v, dv) in zip(B, V):
                    w = g.expm(b, v)
                    dw = g.expm(b, dv) - 1j * g.matvec(w)
                    Hw = H.matvec(w)
                    E.append(np.vdot(w, Hw).real)
                    slope = 2 * np.vdot(Hw, dw).real
                    D.append(slope if self.p["signed"] else abs(slope))
                rows.append((-(1 - self.p["f1"]) * np.mean(E) + self.p["f1"] * np.mean(D), np.mean(D), j))
            ctx.budget.charge("pool_candidate", 3 * len(B) * len(free))  # an energy and a slope (two energies) each
            if max(r[1] for r in rows) < least:
                break
            sc, d, j = max(rows)
            take.append(j)
            free.remove(j)
            log.append([self.pool[j].name, float(sc), float(d)])
            g = self.pool[j]
            for k, (b, (v, dv)) in enumerate(zip(B, V)):
                w = g.expm(b, v)
                V[k] = (w, g.expm(b, dv) - 1j * g.matvec(w))
        return take, log

    def select(self, s, cands, scores, ctx):
        take, log = self._layer(s, ctx)
        rule = "ama: average energy and slope at random angles"
        s.info["selection"] = {"top": log[:10], "rule": rule} if log else None
        return ([cands[j] for j in take], None) if take else ([], "no move has a slope")

    def accept(self, s, chosen, ctx):
        ops, params = [], []
        if not s.layers:
            ops, params = [(ctx.problem.HC, 0, 1.0, 0.0)], [float(self.rng.uniform(0, 2 * np.pi))]
        k = len(params)
        ops += [(c.gens[0], k, 1.0, 0.0) for c in chosen]
        params.append(float(self.rng.uniform(0, 2 * np.pi)))
        s.add_layer(Layer(ops, params, name=f"L{s.step + 1}", kind="qaoa", meta={"cost": not k == 0}))
        if self.p["train"] == "full":
            ctx.optimize(s)
        else:
            self._adam(s, ctx)
        self.E.append(s.E)
        s.info["extra"] = {"ama": f"{len(chosen)} moves: " + ", ".join(c.name for c in chosen)}
        return s

    def _adam(self, s, ctx, most=2000):
        ops, x, H = s.ops(), np.array(s.params, dtype=float), ctx.problem.H
        m, v, last, calm = np.zeros_like(x), np.zeros_like(x), None, 0
        for t in range(1, most + 1):
            E, g = ctx.engine.energy_grad(ops, x, ctx.problem.psi0, H)
            calm = calm + 1 if last is not None and abs(E - last) < self.p["inner_tol"] else 0
            if calm >= 3:
                break
            last, m, v = E, 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
            x = x - self.p["lr"] * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
        ctx.budget.charge("optimizer", t * (1 + 2 * len(x)))
        s.params = x
        s.refresh(ctx)
        s.info["opt"] = {"nit": t, "fun": float(s.E), "message": "Adam, energy calm"}
