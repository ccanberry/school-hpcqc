"""HA-ADAPT-VQE, Hamiltonian-aware ADAPT with problem-adaptive pruning (He et al. 2026, arXiv:2606.13118),
implemented from Sec. 3, Steps 1-7 (checked against the paper 2026-12-08, FINDINGS 3.6).

Step 1  pool P = fermionic singles/doubles tau_i (occupied -> virtual, the paper's {tau_i^a, tau_ij^ab}). For each
        tau_i: the sub-Hamiltonian H_i = the terms of the second-quantised H that share an orbital index with
        tau_i ("sub-Hamiltonian technique" of Param-ADAPT-VQE), and h_i = the integral of the term directly
        associated with tau_i (the coefficient of a^+_a a_i, or of a^+_a a^+_b a_j a_i summed over the equivalent
        operator orderings with their signs, i.e. the antisymmetrised integral).
Step 2  for every tau_i: theta*_i = argmin_theta <psi| e^{-theta tau_i} H_i e^{theta tau_i} |psi>   (Eq. 11)
        (local 1-D minimisation from theta = 0; the curve is a degree-2 trigonometric polynomial for
        tau^3 = -tau, reconstructed from 5 energies: 4 units per candidate).
Step 3  stop when ||theta*||_2 < eps (paper: 1e-4).
Step 4  score |h_i sin(2 theta*_i)|; append the best operator with theta*_i as warm start.
Step 5  global re-optimisation of all parameters.
Step 6  operators with |theta| < tol that lie before the last operator with |theta| > tol are redundant: remove all
        of them, re-optimise; if the energy rose by more than 1e-7 Ha, halve tol (paper: tol0 = 5e-4).
Paper settings: eps = 1e-4, ansatz size cap 120, tol0 = 5e-4, energy tolerance 1e-7 Ha.
"""

from __future__ import annotations

import itertools

import numpy as np
from scipy.optimize import minimize

from hpcqc.core.policy import Candidate
from hpcqc.core.ties import ranking
from hpcqc.methods.grow.adapt import AdaptPolicy
from hpcqc.methods.grow.rules.prune import _remove_with_merge


def _perm_sign(seq, target):
    """Sign of the permutation taking seq to target (both lists of the same distinct items)."""
    idx = [target.index(x) for x in seq]
    sgn = 1
    for i, j in itertools.combinations(range(len(idx)), 2):
        if idx[i] > idx[j]:
            sgn = -sgn
    return sgn


class HaAdaptPolicy(AdaptPolicy):
    """HA-ADAPT-VQE (He 2026): Hamiltonian-aware score from 1-D sub-Hamiltonian VQE, adaptive pruning."""

    defaults = dict(
        AdaptPolicy.defaults, cost_layer=False, pool="fermionic", ha_eps=1e-4, ha_tol0=5e-4, ha_dE=1e-7, p_max=120
    )

    def init_state(self, ctx):
        s = super().init_state(ctx)
        pr = ctx.problem
        if not hasattr(pr, "fermionic"):
            raise ValueError("ha_adapt needs a molecular problem (second-quantised Hamiltonian)")
        from hpcqc.problems.molecules import jw_pauli

        fterms = pr.fermionic()
        self.tol = self.p["ha_tol0"]
        self.sub, self.h = [], []
        for c in self.cands:
            g = c.gens[0]
            cre, ann = g.meta["cre"], g.meta["ann"]
            orb = set(cre) | set(ann)
            sub = [(v, ops) for v, ops in fterms if orb & {w for w, _ in ops}]
            self.sub.append(jw_pauli(sub, pr.n, f"H[{g.name}]"))
            h = 0.0
            for v, ops in fterms:
                cr = [w for w, t in ops if t == "+"]
                an = [w for w, t in ops if t == "-"]
                if sorted(cr) == sorted(cre) and sorted(an) == sorted(ann) and len(cr) == len(cre):
                    h += v * _perm_sign(cr, list(cre)) * _perm_sign(an, list(ann))
            self.h.append(h)
        if ctx.trace:
            ctx.trace.method_line("ha: h_i = " + ", ".join(f"{c.name}:{h:.4g}" for c, h in zip(self.cands, self.h)), 2)
        return s

    def _theta_star(self, psi, gen, Hi):
        def f_exact(t):
            ph = gen.expm(t, psi)
            return float(np.vdot(ph, Hi.matvec(ph)).real)

        ts = 2 * np.pi * np.arange(5) / 5
        Es = np.array([f_exact(t) for t in ts])
        a0 = Es.mean()
        a1, b1 = 0.4 * np.sum(Es * np.cos(ts)), 0.4 * np.sum(Es * np.sin(ts))
        a2, b2 = 0.4 * np.sum(Es * np.cos(2 * ts)), 0.4 * np.sum(Es * np.sin(2 * ts))

        def f(t):
            t = float(np.atleast_1d(t)[0])
            return a0 + a1 * np.cos(t) + b1 * np.sin(t) + a2 * np.cos(2 * t) + b2 * np.sin(2 * t)

        r = minimize(f, x0=[0.0], method="BFGS", options={"gtol": 1e-12})
        return float(r.x[0])

    def score(self, s, cands, ctx):
        gens = [c.gens[0] for c in cands]
        self._theta = np.array([self._theta_star(s.psi, g, self.sub[i]) for i, g in enumerate(gens)])
        ctx.budget.charge("pool_candidate", 4 * len(cands))  # 1-D sub-Hamiltonian VQE per candidate (selection)
        self._g = np.zeros(len(cands))
        return np.abs(np.array(self.h) * np.sin(2 * self._theta))

    def select(self, s, cands, scores, ctx):
        nrm = float(np.linalg.norm(self._theta))
        order = ranking(scores, self.p["ties"], self._draw(s, len(cands)))
        s.info["selection"] = {
            "top": [[cands[i].name, float(scores[i]), float(self._theta[i])] for i in order[:10]],
            "rule": "ha: |h sin 2 theta*|",
            "theta_norm": nrm,
        }
        if nrm < self.p["ha_eps"]:
            return [], f"||theta*|| = {nrm:.3g} < {self.p['ha_eps']:g}"
        j = int(order[0])
        return [Candidate(cands[j].name, cands[j].gens, meta={"theta0": float(self._theta[j])})], None

    def accept(self, s, chosen, ctx):
        from hpcqc.core.policy import Layer

        c = chosen[0]
        L = Layer([(c.gens[0], 0, 1.0, 0.0)], [c.meta["theta0"]], name=c.name, kind="vqe", meta={"cost": False})
        s.add_layer(L)
        self.used_names.add(c.name)
        ctx.optimize(s)
        return s

    def post_accept(self, s, ctx):
        th = np.array([abs(float(s.layer_params(i)[0])) for i in range(len(s.layers))])
        big = np.flatnonzero(th > self.tol)
        rec = {"rule": "ha_adapt", "tol": self.tol}
        if len(big) == 0:
            s.info["prune"] = dict(rec, removed=False)
            return s
        last = int(big[-1])
        red = [i for i in range(last) if th[i] <= self.tol]
        if not red:
            s.info["prune"] = dict(rec, removed=False)
            return s
        names = [s.layers[i].name for i in red]
        E_before = s.E
        for i in sorted(red, reverse=True):
            _remove_with_merge(s, i)
        ctx.optimize(s)
        rec.update(removed=True, candidates=names, dE=float(s.E - E_before))
        if s.E > E_before + self.p["ha_dE"]:
            self.tol /= 2
            rec["tol_halved_to"] = self.tol
        s.info["prune"] = rec
        if ctx.trace:
            ctx.trace.method_line(f"prune[ha_adapt] {rec}", 2)
        return s
