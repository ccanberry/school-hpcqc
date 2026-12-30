"""AHWO-QAOA, Adaptive Hamming Weight Operator QAOA (Hao, Ding, Yuan, Wang 2026, arXiv:2601.01516, Sec. III C,
Fig. 2), checked against the paper 2026-12-08 (FINDINGS 3.6).

Ansatz (Eq. 12, full-parameter / multi-angle form used for all the paper's simulations, Sec. II):
    |psi> = prod_{l=1..p} [ prod_t exp(-i beta_{l,t} M_t) prod_k exp(-i gamma_{l,k} c_k Z_k) ] |psi_s>
    H_c = the cost WITHOUT penalty (constraints live in the mixer), |psi_s> feasible (problem tag feasible_start),
    H_m = sum_{i not constrained} X_i + sum of the selected Hamming Weight Operators M_t (TSP one-hot: every qubit
    is constrained, so H_m holds only the selected M_t).
Iteration (Fig. 2): with the current optimised state psi', score every unused M_i in the pool by the energy of
    the exchanged state, E_i = <psi'| M_i H_c M_i |psi'> / <psi'| M_i^2 |psi'>  (the figure's
    argmin <psi'|M_i^dag H_c M_i|psi'>, normalised; 2 units per candidate), add the argmin to H_m (its new angles
    start uniform in (-0.1, 0.1) like all angles in the paper), re-optimise all angles. Stop when the energy gain of
    an iteration is below `tol`, the pool is used up, or p_max iterations.
    select = "optimized" (option): score each candidate by the optimised energy with it added (expensive; the
    "contribution to lowering the cost" reading of Sec. III C).
Pool: `hw_chain` (default: rectangle exchanges between adjacent positions) or `hw_rect` (all rectangles). The paper
    builds a sparse connected chain for one weighted linear constraint (App. A) and tests portfolio optimisation and
    jet clustering; the TSP (row and column constraints) is OUR application.
"""

from __future__ import annotations

import numpy as np

from hpcqc.core.generators import PauliSum
from hpcqc.core.policy import Candidate, Layer, Policy, State
from hpcqc.core.ties import ranking


class AhwoPolicy(Policy):
    """AHWO-QAOA: multi-angle QAOA whose mixer sum grows by Hamming Weight Operators (energy-based selection)."""

    defaults = dict(p=2, pool="hw_chain", select="energy", ties=None, tol=1e-6, p_max=None, seed=0, init_range=0.1)

    def init_state(self, ctx):
        pr = ctx.problem
        parts = getattr(pr, "parts", None)
        if not parts:
            raise ValueError("ahwo_qaoa needs a one-hot problem with a separate cost part")
        self.rng = np.random.default_rng(self.p["seed"])
        Hc = parts["cost"]
        # one Pauli string each: the real coefficient only rescales it, so generic weights are exact in the DLA
        self.cost_terms = [PauliSum(f"c{k}", Hc.n, [t], generic=True) for k, t in enumerate(Hc.terms)]
        self.Hc = Hc
        self.pool = pr.pool(self.p["pool"])
        self.mix = []  # selected M_t
        self.p_max = self.p["p_max"] or len(self.pool)
        L = self.p["p"]
        r = self.p["init_range"]
        self.gam = self.rng.uniform(-r, r, size=(L, len(self.cost_terms)))
        self.bet = np.zeros((L, 0))
        s = self._build(pr)
        ctx.optimize(s)
        self._read(s)
        self.E_last = s.E
        self.stop = None
        return s

    def hint_generators(self, ctx):  # may be called before init_state (DLA tracker setup)
        Hc = ctx.problem.parts["cost"]
        terms = [PauliSum(f"c{k}", Hc.n, [t], generic=True) for k, t in enumerate(Hc.terms)]
        return terms + list(ctx.problem.pool(self.p["pool"]))

    def _build(self, pr):
        s = State(pr)
        for l in range(self.p["p"]):
            ops, params = [], []
            for k, g in enumerate(self.cost_terms):
                ops.append((g, len(params), 1.0, 0.0))
                params.append(self.gam[l, k])
            for t, M in enumerate(self.mix):
                ops.append((M, len(params), 1.0, 0.0))
                params.append(self.bet[l, t])
            s.add_layer(Layer(ops, params, name=f"L{l + 1}", kind="qaoa", meta={"cost": True}))
        return s

    def _read(self, s):
        nc, nm = len(self.cost_terms), len(self.mix)
        for l in range(self.p["p"]):
            x = s.layer_params(l)
            self.gam[l] = x[:nc]
            self.bet[l, :nm] = x[nc : nc + nm]

    def done(self, s, ctx):
        if self.stop:
            return True, self.stop
        if s.step >= self.p_max:
            return True, f"p_max={self.p_max}"
        return False, None

    def propose(self, s, ctx):
        used = {M.name for M in self.mix}
        return [Candidate(M.name, [M]) for M in self.pool if M.name not in used]

    def score(self, s, cands, ctx):
        if self.p["select"] == "optimized":
            out = []
            for c in cands:
                s2 = self._with(ctx, c.gens[0])
                out.append(-s2.E)
            return np.array(out)
        psi = s.psi
        sc = []
        for c in cands:
            v = c.gens[0].matvec(psi)
            nrm = float(np.vdot(v, v).real)
            sc.append(-np.inf if nrm < 1e-12 else -float(np.vdot(v, self.Hc.matvec(v)).real) / nrm)
        ctx.budget.charge("pool_candidate", 2 * len(cands))
        return np.array(sc)

    def _with(self, ctx, M):
        r = self.p["init_range"]
        self.mix.append(M)
        old = self.bet
        self.bet = np.concatenate([old, self.rng.uniform(-r, r, size=(self.p["p"], 1))], axis=1)
        s2 = self._build(ctx.problem)
        ctx.optimize(s2)
        self.mix.pop()
        self.bet = old
        return s2

    def select(self, s, cands, scores, ctx):
        if not cands:
            return [], "pool used up"
        draw = self.rng.permutation(len(cands)) if self.p["ties"] == "random" else None
        order = ranking(scores, self.p["ties"], draw)
        s.info["selection"] = {
            "top": [[cands[i].name, float(-scores[i]), 0.0] for i in order[:10]],
            "rule": f"ahwo {self.p['select']}: lowest energy",
        }
        if not np.isfinite(scores[order[0]]):
            return [], "no candidate acts on the state"
        return [cands[int(order[0])]], None

    def accept(self, s, chosen, ctx):
        pr = ctx.problem
        M = chosen[0].gens[0]
        r = self.p["init_range"]
        self.mix.append(M)
        self.bet = np.concatenate([self.bet, self.rng.uniform(-r, r, size=(self.p["p"], 1))], axis=1)
        s2 = self._build(pr)
        ctx.optimize(s2)
        self._read(s2)
        s2.step, s2.history = s.step, s.history
        gain = self.E_last - s2.E
        s2.info["extra"] = {"ahwo": f"H_m += {M.name} ({len(self.mix)} operators); E {self.E_last:.6f} -> {s2.E:.6f}"}
        if gain < self.p["tol"]:
            self.stop = f"energy gain {gain:.3g} < {self.p['tol']:g}"
        self.E_last = s2.E
        return s2
