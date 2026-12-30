"""Quantum dropout for QAOA (Wang et al. 2023, arXiv:2203.10101, App. D, Eq. 6-7), checked against the paper
2026-12-08 (FINDINGS 3.6).

Fixed-depth QAOA whose driving layer l uses a thinned cost Hamiltonian H_C^(l) = sum_{i in C'_l} H_i while the
objective stays the full H_C:
    1. low-lying excited states {s_ex}: the paper takes them from repeated simulated annealing; here they are the
       `n_ex` (default 4: two Z2 pairs) lowest-energy basis states above the ground level, found by enumerating
       the diagonal of H_C (exact,
       affordable at simulation sizes; an SA run would return a subset of them).
    2. C0 = clauses violated by at least one s_ex are always kept; the others are dropout candidates
       (`subset="compatible"`, the paper's heuristic) - or every clause is a candidate (`subset="all"`, our variant).
       A clause = problem.clauses[i] if the problem has clauses (NAE3SAT: three pairs together), else one term of H_C;
       violated = its contribution is positive.
    3. C'_l = C0 U Dropout_R(candidates) with |Dropout_R(x)| = (1 - R) |x| (exactly; R = 0.5 in the paper).
       mode = isotropic: the same C' in every layer ("uniform" in the paper); random: a new draw per layer.
    4. optimise the QAOA angles on the full H_C (Eq. 7). Start angles: gamma, beta (param_init = heuristic), or uniform
       in (-pi, pi) as in the paper's Fig. 6 (param_init = random), or the ramp of plain QAOA (linear_ramp, dt).
Each distinct thinned H_C is its own generator in the DLA (spec rule extension).
Before 2026-12-08: Bernoulli dropping with p = 0.3 from all clauses (tensorcircuit-tutorial style).
"""

from __future__ import annotations

import numpy as np

from hpcqc.core.generators import PauliSum
from hpcqc.core.policy import Candidate, Layer, Policy, State


def thinned(HC, mask, tag):
    terms = [t for t, keep in zip(HC.terms, mask) if keep]
    g = PauliSum(f"HC~{tag}", HC.n, terms, generic=HC.generic)
    if HC.generic:
        ids = [i for i, keep in enumerate(mask) if keep]
        g.weight_ids = [HC.weight_ids[i] for i in ids] if HC.weight_ids is not None else ids
        g.by_value = getattr(HC, "by_value", False)
    return g


def kept_clauses(clauses, HC, mask, tag):
    """The sum of the kept clauses (each a PauliSum); equal pairs of several clauses are added up."""
    both = {}
    for g, keep in zip(clauses, mask):
        for c, x, z in g.terms if keep else ():
            both[int(x), int(z)] = both.get((int(x), int(z)), 0.0) + c
    return PauliSum(f"HC~{tag}", HC.n, [(c, x, z) for (x, z), c in both.items()], generic=HC.generic)


def _term_values(HC, states):
    """c_i <s|P_i|s> for diagonal (Z-string) terms, rows = clauses, columns = basis states."""
    out = np.zeros((len(HC.terms), len(states)))
    for i, (c, x, z) in enumerate(HC.terms):
        if x:
            raise ValueError("quantum dropout needs a diagonal cost Hamiltonian (Z strings)")
        par = np.array([bin(int(s) & int(z)).count("1") & 1 for s in states])
        out[i] = np.real(c) * (1 - 2 * par)
    return out


class DropoutPolicy(Policy):
    """Quantum dropout: QAOA with clause-thinned driving layers (compatible subset, ratio R)."""

    dla_rule = "each distinct thinned H_C is a generator"
    defaults = dict(p=4, R=0.5, subset="compatible", n_ex=4, mode="isotropic", seed=0, gamma=0.01, beta=0.01,
                    param_init="heuristic", dt=0.75)  # fmt: skip

    def init_state(self, ctx):
        self.built = False
        return State(ctx.problem)

    def hint_generators(self, ctx):
        return [ctx.problem.HC, ctx.problem.mixer]

    def done(self, s, ctx):
        return (True, "optimised") if self.built else (False, None)

    def propose(self, s, ctx):
        return [Candidate("dropout-QAOA", [])]

    def select(self, s, cands, scores, ctx):
        return cands, None

    def _candidates(self, HC, clauses=None):
        m = len(clauses or HC.terms)
        if self.p["subset"] == "all":
            return np.arange(m), [], "all clauses are candidates"
        diag = np.real(HC.diag) if getattr(HC, "diag", None) is not None else np.real(HC.dense().diagonal())
        E = np.round(diag, 10)
        e0 = E.min()
        order = np.argsort(E, kind="stable")
        ex = [int(b) for b in order if E[b] > e0][: self.p["n_ex"]]
        vals = _term_values(HC, ex) if clauses is None else np.array([_term_values(g, ex).sum(0) for g in clauses])
        violated = np.any(vals > 1e-12, axis=1)
        cand = np.flatnonzero(~violated)
        return (
            cand,
            ex,
            f"{len(ex)} low-lying excited states; {int(violated.sum())} clauses kept (C0), "
            f"{len(cand)} dropout candidates",
        )

    def accept(self, s, chosen, ctx):
        pr = ctx.problem
        HC = pr.HC
        rng = np.random.default_rng(self.p["seed"])
        clauses = getattr(pr, "clauses", None)
        m = len(clauses or HC.terms)
        cand, ex, why = self._candidates(HC, clauses)
        n_keep = int(round((1 - self.p["R"]) * len(cand)))

        def draw():
            mask = np.ones(m, dtype=bool)
            if len(cand):
                drop = rng.choice(cand, size=len(cand) - n_keep, replace=False)
                mask[drop] = False
            if not mask.any():
                mask[rng.integers(m)] = True
            return mask

        p, dt, init = self.p["p"], self.p["dt"], self.p["param_init"]
        if init not in ("heuristic", "random", "linear_ramp"):
            raise ValueError(init)
        base = draw()
        lines = [why]
        for l in range(self.p["p"]):
            mask = base if self.p["mode"] == "isotropic" else draw()
            tag = "".join("1" if b else "0" for b in mask)
            if mask.all():
                G = HC
            else:
                G = thinned(HC, mask, tag) if clauses is None else kept_clauses(clauses, HC, mask, tag)
            lines.append(f"L{l + 1}: dropped clauses {[i for i, b in enumerate(mask) if not b]}")
            if init == "random":
                angles = rng.uniform(-np.pi, np.pi, 2).tolist()
            elif init == "linear_ramp":
                angles = [(l + 1) / p * dt, (1 - l / p) * dt]
            else:
                angles = [self.p["gamma"], self.p["beta"]]
            s.add_layer(
                Layer(
                    [(G, 0, 1.0, 0.0), (pr.mixer, 1, 1.0, 0.0)],
                    angles,
                    f"L{l + 1}",
                    "qaoa",
                    meta={"cost": True, "mask": tag},
                )
            )
        ctx.optimize(s)
        self.built = True
        s.info["extra"] = {"dropout": "; ".join(lines)}
        return s
