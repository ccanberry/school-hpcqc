"""The ADAPT core loop with pluggable rules (Family 1 and 2 share it).

One policy class, many methods (registry entries in methods/grow/__init__.py):
    cost_layer  True: layer = exp(-i b A) exp(-i g H_C) (ADAPT-QAOA type); False: layer = exp(-i t A) (ADAPT-VQE)
    select      gradient | random | geometric_full | geometric_diag | visibility | dla_weight | algebra_aware
    step_rule   single | tetris | dynamic   (dynamic = Dynamic-ADAPT-QAOA, Yanakiev 2024 Alg. 1; see _dynamic_scores)
    reopt       all (re-optimise every angle, spec 5.2) | none (NoVa-ADAPT: non-variational angle)
    prune       None | pruned_adapt | pruned_adapt_spec | ha_adapt_placeholder | algebraic   (post_accept hook)
    sat_stop    None | reuse | feedback   (plan P4d, needs the DLA tracker inline): when dim g has not changed for
                sat_s steps (or has hit its known bound, status "saturated") and the target is not reached,
                  reuse:    skip the pool scan for sat_q steps and add the next operators of the last ranking
                            (re-optimise as usual), then scan again;
                  feedback: switch for good to FALQON-type layers exp(-i dt H) prod_j exp(-i beta_j dt G_j) over
                            the distinct operators selected so far, beta_j <- -A_j, A_j = 2 Im<psi|H G_j psi>
                            (1 unit per driver, no optimiser; up to sat_fb_max layers beyond p_max).
    stall_escape None | energy   (FINDINGS 13; needs stop_rule: relative): when the selection is stalled, i.e.
                max_j s_j < stall_tau while dH / dH0 > stall_delta (all gradients vanish far from an eigenstate),
                score the involutory candidates G = c P by their exact 1-D energy drop at the trial state instead
                of |g|: E(phi) = E0 - A + A cos 2phi + B sin 2phi (phi = c theta), A = (E0 - <P psi'|H|P psi'>) / 2,
                B = g / (2c); drop = A + sqrt(A^2 + B^2), new angle at the exact minimiser (1 unit per candidate;
                non-involutory candidates score 0). Off by default.
Scores are computed on the trial state psi' = exp(-i gamma0 H_C) psi (cost layer) or psi (VQE):
    g_j = 2 Im <psi'| H G_j |psi'>                                       (2 units per candidate)
    Geo-ADAPT full: nu = (F + eps I)^-1 g, F_jk = Re<G_j G_k> - <G_j><G_k>  (4 units per independent element)
    Geo-ADAPT diag: nu_j = g_j / (F_jj + eps)                              (1 unit per candidate)
    visibility:     |g_j| / dG_j, dG_j = sqrt(F_jj) (our rule, rules/select.visibility_scores) (1 unit per candidate)
"""

from __future__ import annotations

import numpy as np

from hpcqc.core.policy import Candidate, Layer, Policy, State
from hpcqc.core.ties import best as best_of
from hpcqc.core.ties import not_smaller, ranking
from hpcqc.problems.base import default_cost_layer, default_pmax
from hpcqc.sim import numpy_sv as sv


def energy_var(H, psi):
    """(<H>, Var H) at psi from one application of H."""
    v = H.matvec(psi)
    E = float(np.vdot(psi, v).real)
    return E, float(np.vdot(v, v).real) - E * E


def _diagonal(H) -> bool:
    """Diagonal in the computational basis: Var H comes from the same samples as <H>."""
    return H.kind == "diag" or (H.kind == "pauli" and all(int(x) == 0 for _, x, _ in H.terms))


class AdaptPolicy(Policy):
    """ADAPT-type growth from a pool (configurable selection, step, angle and pruning rules)."""

    defaults = dict(
        pool=None,
        cost_layer="auto",
        select="gradient",
        ties=None,  # equally good operators: None = rounding, "first" = first in the pool, "random" (core/ties.py)
        first_operator="best",  # "drawn": the first one is drawn (seed), with a chance proportional to its slope
        step_rule="single",
        gamma0=0.01,
        init_gamma=0.01,
        init_beta=0.0,
        eps=None,
        # stop_rule abs: max|g| < eps. relative: |g_j| = 2 dH ||G_j|| s_j splits the gradient into a convergence factor
        # dH (energy std) and a visibility factor s_j in [0, 1]; stop "converged" if dH / dH0 < stop_delta, "stalled"
        # if max_j s_j < stop_tau (dH0 = dH at the first selection). Both are invariant under H -> aH.
        stop_rule="abs",
        stop_tau=1e-2,
        stop_delta=1e-2,
        gamma0_unit="abs",
        # opt_unit dH0: cost-layer angles are parametrised as gamma~ = gamma * dH0 (op scale 1 / dH0) and the inner
        # optimiser minimises E / dH0, so absolute optimiser tolerances (BFGS gtol) become relative as well
        opt_unit="H",  # abs | dH0: gamma0, init_gamma in units of 1 / dH(psi0) (scale-free trial angle)
        p_max=None,
        reopt="all",
        stop_err=1e-6,
        stop_at_target=False,
        geo_eps=0.0,
        geo_rcond=1e-6,
        vis_tol=1e-8,  # select visibility: candidates with Var(G_j) <= vis_tol ||G_j||^2 score 0
        geo_skip_repeat=True,
        geo_inner="qngd",
        geo_stop="nu",
        geo_kappa=5,
        geo_eta=0.1,
        tetris_eps=1e-6,
        seed=0,
        pool_filter=None,
        dla_c=0.5,
        dla_lambda=1.0,
        dla_d0=None,
        dla_delta="full",
        dla_delta_cap_s=2.0,
        dla_cap_c=1.0,
        dla_cap_power=2.0,
        dla_cap_abs=None,
        dla_cap_finish_s=600.0,
        prune=None,
        prune_m=4,
        prune_kappa=0.1,
        prune_alpha=10.0,
        prune_zero_tol=1e-8,
        prune_undo_tol=1e-6,
        prune_cycle_stop=False,
        ha_alpha=0.1,
        angle_rule="gradient_step",
        nova_eta=1.0,
        repeat=True,
        sat_stop=None,
        sat_s=3,
        sat_q=5,
        sat_dt=0.05,
        sat_fb_max=200,
        ceo_variant=None,
        ceo_zero_tol=1e-8,
        dyn_gamma=0.1,
        dyn_delta1=1e-10,
        dyn_delta2=1e-6,
        dyn_eps_E=0.0,
        dyn_swaps=False,  # the test of Dynamic-ADAPT-QAOA also for a swap of two cities (see _dynamic_scores)
        stall_escape=None,
        stall_tau=1e-4,
        stall_delta=0.01,
    )

    # ------------------------------------------------------------ setup
    def init_state(self, ctx):
        pr = ctx.problem
        cl = self.p["cost_layer"]
        self.cost_layer = default_cost_layer(pr) if cl == "auto" else bool(cl)
        pool_name = self.p["pool"] or pr.default_pool
        self.pool_name = pool_name
        gens = pr.pool(pool_name)
        self.cands = [Candidate(g.name, [g]) for g in gens]
        self.cands = self._filter(self.cands, ctx)
        self.eps = self.p["eps"] if self.p["eps"] is not None else (1e-3 if self.cost_layer else 1e-4)
        if (
            self.p["stop_rule"] not in ("abs", "relative")
            or self.p["gamma0_unit"] not in ("abs", "dH0")
            or self.p["opt_unit"] not in ("H", "dH0")
        ):
            raise ValueError(f"stop_rule / gamma0_unit / opt_unit: {self.p['stop_rule']!r} {self.p['gamma0_unit']!r} "
                             f"{self.p['opt_unit']!r}")  # fmt: skip
        self._gunit, self._cscale, self._oscale = 1.0, 1.0, 1.0  # trial-angle unit, cost-op scale, objective scale
        if self.cost_layer and "dH0" in (self.p["gamma0_unit"], self.p["opt_unit"]):
            _, var0 = energy_var(pr.HC, pr.psi0)
            unit = 1.0 / max(np.sqrt(var0), 1e-12)
            self._gunit = unit if self.p["gamma0_unit"] == "dH0" else 1.0
            self._cscale = unit if self.p["opt_unit"] == "dH0" else 1.0
        if self.p["opt_unit"] == "dH0":
            _, var0 = energy_var(pr.H, pr.psi0)
            self._oscale = 1.0 / max(np.sqrt(var0), 1e-12)
        self._norms = {}  # candidate name -> ||G|| (relative stop rule)
        self._rel = None
        self._dH0 = None
        self.p_max = self.p["p_max"] or default_pmax(pr, pool_name)
        self.rng = np.random.default_rng(self.p["seed"])
        self.used_names = set()
        self._sat_on = False  # saturation mode active
        self._sat_after = 0  # only history records with step > this count for the next detection
        self._reuse_left = 0
        self._last_order = None
        self._fb = None  # feedback mode: (drivers, betas)
        self._drawn = (None, None)
        return State(pr)

    def _draw(self, s, count):
        """ties = "random": one random order of the candidates per step, the same for every rule of this step"""
        if self.p["ties"] != "random":
            return None
        if self._drawn[0] != (s.step, count):
            self._drawn = ((s.step, count), self.rng.permutation(count))
        return self._drawn[1]

    # ------------------------------------------------------------ saturation stop (P4d)
    def _check_saturation(self, s, ctx):
        mode = self.p["sat_stop"]
        if not mode or self._sat_on or not s.history or s.history[-1].get("reached"):
            return
        if mode == "reuse" and self._last_order is None:
            return  # random growth has no ranking to reuse
        last = s.history[-1].get("dla") or {}
        k = self.p["sat_s"]
        recent = [h for h in s.history if h["step"] > self._sat_after]
        dims = [(h.get("dla") or {}).get("dim") for h in recent[-(k + 1) :]]
        hit = last.get("status") == "saturated" and s.step > self._sat_after
        why = f"dim g = {last.get('dim')} at its bound"
        if not hit and len(dims) == k + 1 and None not in dims and len(set(dims)) == 1:
            hit, why = True, f"dim g = {dims[-1]} unchanged for {k} steps"
        if not hit:
            return
        self._sat_on = True
        if mode == "reuse":
            self._reuse_left = self.p["sat_q"]
            self._reuse_idx = 1
            msg = f"saturation ({why}): reuse the last ranking for {self.p['sat_q']} steps (no pool scan)"
        else:
            seen, drivers = set(), []
            for L in s.layers:
                for g in L.gens():
                    if g is not ctx.problem.HC and g is not ctx.problem.H and g.name not in seen:
                        seen.add(g.name)
                        drivers.append(g)
            self._fb = (drivers, np.zeros(len(drivers)))
            msg = f"saturation ({why}): switch to feedback layers on {len(drivers)} drivers"
        s.info["extra"] = {"saturation": msg}

    def _feedback_layer(self, s, ctx):
        pr = ctx.problem
        Hp = pr.HC if self.cost_layer else pr.H
        dt = self.p["sat_dt"]
        drivers, betas = self._fb
        ops, params = [(Hp, 0, 1.0, 0.0)], [dt]
        for j, D in enumerate(drivers):
            ops.append((D, len(params), 1.0, 0.0))
            params.append(betas[j] * dt)
        s.add_layer(
            Layer(
                ops,
                params,
                name=f"feedback{s.step + 1}",
                kind="feedback",
                trainable=[False] * len(params),
                meta={"cost": True, "count_zero": True},
            )
        )
        s.psi, s.E, A = ctx.engine.feedback_step(Hp, drivers, betas, dt, s.psi, pr.H)
        ctx.budget.charge("falqon_feedback", 2 * len(drivers))  # each value is the slope of one driver
        self._fb = (drivers, -A)
        s.info["feedback"] = {"A_max": float(np.max(np.abs(A))) if len(A) else 0.0, "drivers": len(drivers)}
        return s

    def hint_generators(self, ctx):
        pr = ctx.problem
        cl = self.p["cost_layer"]
        cost = default_cost_layer(pr) if cl == "auto" else bool(cl)
        out = [pr.HC] if cost else []
        return out + pr.pool(self.p["pool"] or pr.default_pool)

    def _filter(self, cands, ctx):
        f = self.p.get("pool_filter")
        if not f:
            return cands
        from hpcqc.methods.grow.rules.select import symmetry_filter

        kept = symmetry_filter(cands, ctx.problem, f)
        if ctx.trace:
            ctx.trace.method_line(f"pool filter {f}: kept {len(kept)} of {len(cands)}", 1)
        return kept

    # ------------------------------------------------------------ hooks
    def done(self, s, ctx):
        if getattr(self, "_prune_stop", None):
            return True, self._prune_stop
        if self._fb is not None and s.step < self.p_max + self.p["sat_fb_max"]:
            pass  # feedback mode: up to sat_fb_max extra (cheap) layers
        elif s.step >= self.p_max:
            return True, f"p_max={self.p_max}"
        pr = ctx.problem
        if s.history:
            m = s.history[-1]["metrics"]
            if "molecule" in pr.tags or "spin" in pr.tags:
                if "err" in m and m["err"] < self.p["stop_err"]:
                    return True, f"error < {self.p['stop_err']:.0e}"
            if self.p["stop_at_target"] and s.history[-1]["reached"]:
                return True, "target reached"
            if (
                self.p["step_rule"] == "dynamic"
                and self.p["dyn_eps_E"] > 0
                and len(s.history) >= 2
                and abs(s.history[-2]["E"] - s.history[-1]["E"]) < self.p["dyn_eps_E"]
            ):
                return True, f"|E_(p-1) - E_p| < {self.p['dyn_eps_E']:g}"
        return False, None

    def propose(self, s, ctx):
        if self.p.get("repeat", True):
            return self.cands
        return [c for c in self.cands if c.name not in self.used_names]

    def trial_state(self, s, ctx):
        if self.cost_layer:
            return ctx.engine.step(ctx.problem.HC, self.p["gamma0"] * self._gunit, s.psi)
        return s.psi

    def score(self, s, cands, ctx):
        from hpcqc.methods.grow.rules import select as RS

        pr = ctx.problem
        sel = self.p["select"]
        self._g = None
        self._check_saturation(s, ctx)
        if self._sat_on and (self._fb is not None or self._reuse_left > 0):
            return np.zeros(len(cands))  # no pool scan, no budget charge
        if self._sat_on:  # reuse window over: scan again, detect anew from here
            self._sat_on = False
            self._sat_after = s.step
        if sel == "random" or not cands:
            return np.zeros(len(cands))
        gens = [c.gens[0] for c in cands]
        if self.p["step_rule"] == "dynamic" and self.cost_layer:
            return self._dynamic_scores(s, cands, gens, ctx)
        psi_t = self.trial_state(s, ctx)
        g = ctx.engine.cand_grads(psi_t, pr.H, gens)
        ctx.budget.charge("pool_candidate", 2 * len(cands))
        self._g = g
        self._relative(psi_t, np.abs(g), cands, s, ctx)
        self._esc = None
        if self.p["stall_escape"] == "energy" and self._stalled():
            return self._energy_scores(psi_t, gens, g, cands, s, ctx)
        if sel == "gradient":
            return np.abs(g)
        if sel.startswith("geometric"):
            return RS.geometric_scores(self, psi_t, gens, g, ctx, full=(sel == "geometric_full"))
        if sel == "visibility":
            return RS.visibility_scores(self, psi_t, gens, g, ctx)
        if sel in ("dla_weight", "algebra_aware"):
            return RS.dla_scores(self, s, cands, g, ctx, mode=sel)
        if sel == "dla_cap":
            return np.abs(g)  # ranked by |g|; the cap is applied in select() (dla_cap_pick)
        raise ValueError(f"unknown select rule {sel}")

    def _stalled(self):
        if self._rel is None or not self._dH0:
            if self.p["stall_escape"] and self.p["stop_rule"] != "relative":
                raise ValueError("stall_escape needs stop_rule: relative (it reads the shares s_j and dH / dH0)")
            return False
        return float(np.max(self._rel)) < self.p["stall_tau"] and self._dH > self.p["stall_delta"] * self._dH0

    def _energy_scores(self, psi_t, gens, g, cands, s, ctx):
        """Exact 1-D energy drop per involutory candidate at the trial state (see stall_escape in the docstring)."""
        H = ctx.problem.H
        E0 = float(np.vdot(psi_t, H.matvec(psi_t)).real)
        drop = np.zeros(len(gens))
        theta = np.zeros(len(gens))
        n_eval = 0
        for j, G in enumerate(gens):
            if not getattr(G, "involutory", False) and not (getattr(G, "kind", "") == "pauli" and len(G.terms) == 1):
                continue
            c = float(G.terms[0][0]) if getattr(G, "kind", "") == "pauli" else 1.0  # tour swaps: G = P
            v = G.matvec(psi_t) / c  # P psi'
            EP = float(np.vdot(v, H.matvec(v)).real)
            n_eval += 1
            A = 0.5 * (E0 - EP)
            B = float(g[j]) / (2.0 * c)
            R = float(np.hypot(A, B))
            drop[j] = A + R
            theta[j] = (0.5 * (np.arctan2(B, A) + np.pi)) / c
        if not n_eval:
            return np.abs(g)  # no operator of this pool has the closed form: go on with the gradient
        ctx.budget.charge("expectation", n_eval)
        self._esc = {"theta": theta, "drop": drop}
        j = best_of(drop, self.p["ties"], self._draw(s, len(cands)))
        s.info["extra"] = {"stall_escape": f"stalled (max s = {float(np.max(self._rel)):.2e}, dH/dH0 = "
                           f"{self._dH / self._dH0:.3g}): energy scores on {n_eval} candidates, best "
                           f"{cands[j].name} drop {drop[j]:.4g} at theta = {theta[j]:.4g}"}
        return drop

    def _dynamic_scores(self, s, cands, gens, ctx):
        """Dynamic-ADAPT-QAOA (Yanakiev, Mertig, Long, Arvidsson-Shukur 2024, arXiv:2309.00047, Alg. 1, Eq. 16-18):
        1. G_p(0; A) = <psi|[iA, H]|psi> at the current state (no new cost layer); A_p = argmax |G_p(0; A)|.
        2. If A_p is a single Pauli string: split H = H- + H+ (H+ = terms anticommuting with A_p) and measure
             B = <i A_p H+>,  C = <A_p H+^2>,  D = <i A_p H+^3>                         (3 units)
           |C| <= delta1 and B * D > delta2  =>  gamma* = 0 is a local minimum: append the mixer only.
        3. Otherwise re-score every A at psi_+- = exp(-+ i gamma~ H) psi (gamma~ = 0.1; 4 units per candidate),
           A_p = argmax max(|G(+gamma~)|, |G(-gamma~)|), append cost + mixer (new gamma starts at the winning
           +-gamma~, beta at 0), then re-optimise everything.
        Paper settings: delta1 = 0, delta2 in (0, 1e-4) tuned per graph. Here delta1 = 1e-10 and delta2 = 1e-6: with
        delta2 = 0 rounding noise (B * D about 1e-17 instead of 0) passes the test and all cost layers are dropped
        (FINDINGS 22.1; any delta2 from 1e-8 to 1e-4 gives the same runs). Stop when |E_(p-1) - E_p| < eps
        (eps = 0, depth P = 12). The max|g| < eps stop is ours.
        The paper makes the test for Pauli strings only ("if A_p is a Pauli-string"). On valid tours the operators swap
        two cities, so there it is never made and every step gets a cost layer. The proof (App. B) uses only A^2 = 1
        and that H = H- + H+ splits into parts that commute and anticommute with A, and with each other. This also holds
        for a swap P and a diagonal H, with H+ = (H - P H P) / 2: dyn_swaps = True makes the test there, too (ours)."""
        pr = ctx.problem
        H = pr.HC
        g0 = ctx.engine.cand_grads(s.psi, H, gens)
        ctx.budget.charge("pool_candidate", 2 * len(cands))
        jm = best_of(np.abs(g0), self.p["ties"], self._draw(s, len(cands)))
        A = gens[jm]
        info, Hp = None, None
        if getattr(A, "kind", "") == "pauli" and len(A.terms) == 1 and getattr(H, "kind", "") == "pauli":
            _, xa, za = A.terms[0]
            plus = [(c, x, z) for c, x, z in H.terms if (bin((int(xa) & int(z)) ^ (int(za) & int(x))).count("1") & 1)]
            if plus:
                from hpcqc.core.generators import PauliSum

                Hp = PauliSum("H+", H.n, plus)
        elif self.p["dyn_swaps"] and A.kind == "perm" and A.involutory and H.kind == "diag":
            from hpcqc.core.generators import Diagonal

            h = (H.diag - H.diag[A.perm]) / 2
            Hp = Diagonal("H+", h) if np.any(h) else None
        if Hp is not None:
            psi = s.psi
            v = Hp.matvec(psi)
            w = Hp.matvec(v)
            u = Hp.matvec(w)
            Apsi = A.matvec(psi)
            B = float((1j * np.vdot(Apsi, v)).real)
            C = float(np.vdot(Apsi, w).real)
            Dd = float((1j * np.vdot(Apsi, u)).real)
            ctx.budget.charge("expectation", 3)
            info = f"A_p={A.name} B={B:.4g} C={C:.4g} D={Dd:.4g}"
            if abs(C) <= self.p["dyn_delta1"] and B * Dd > self.p["dyn_delta2"]:
                self._dyn = {"with_cost": False}
                self._g = g0
                self._relative(s.psi, np.abs(g0), cands, s, ctx)
                s.info["extra"] = {"dynamic": info + " -> gamma* = 0 is a local minimum: mixer only"}
                sc = np.zeros(len(cands))
                sc[jm] = abs(g0[jm])
                return sc
        gt = self.p["dyn_gamma"]
        gp = ctx.engine.cand_grads(ctx.engine.step(H, gt, s.psi), H, gens)
        gm = ctx.engine.cand_grads(ctx.engine.step(H, -gt, s.psi), H, gens)
        ctx.budget.charge("pool_candidate", 4 * len(cands))
        sc = np.maximum(np.abs(gp), np.abs(gm))
        self._relative(s.psi, sc, cands, s, ctx)
        j = best_of(sc, self.p["ties"], self._draw(s, len(cands)))
        plus = not_smaller(np.abs(gp), np.abs(gm), self.p["ties"])
        self._g = np.where(plus, gp, gm)
        self._dyn = {"with_cost": True, "gamma_init": gt if plus[j] else -gt}
        s.info["extra"] = {
            "dynamic": (info or f"A_p={A.name} not a Pauli string / no anticommuting terms")
            + f" -> cost + mixer, re-scored at gamma = +-{gt:g}: {cands[j].name}"
        }
        return sc

    def _relative(self, psi, gabs, cands, s, ctx):
        """Scale-free gradient shares s_j = |g_j| / (2 dH ||G_j||) in [0, 1] (Robertson: |<[H, G]>| <= 2 dH dG
        <= 2 dH ||G||), with dH the energy standard deviation at the state the gradients were taken at. Invariant under
        H -> aH and G -> bG. Charge: free for a diagonal H (same samples as <H>), else one expectation (<H^2>)."""
        self._rel = None
        pr = ctx.problem
        if self.p["stop_rule"] != "relative":
            # diagnostic only (not charged, no effect on the run): dH at the scoring state, for the gradient split
            try:
                self._dH_diag = float(np.sqrt(max(energy_var(pr.H, psi)[1], 0.0)))
            except Exception:  # noqa: BLE001
                self._dH_diag = None
            return
        _, var = energy_var(pr.H, psi)
        if not _diagonal(pr.H):
            ctx.budget.charge("expectation", 1)
        nrm = np.array([self._norms.setdefault(c.name, c.gens[0].op_norm()) for c in cands])
        dH = float(np.sqrt(max(var, 0.0)))
        den = 2.0 * dH * nrm
        self._rel = np.where(den > 1e-300, gabs / np.where(den > 1e-300, den, 1.0), 0.0)
        self._dH = dH
        if self._dH0 is None:
            self._dH0 = dH

    def _log_split(self, s, cands, j, g):
        """Gradient split of the chosen operator, |g_j| = 2 dH ||G_j|| s_j (FINDINGS 3.12), as a diagnostic:
        dH = energy spread at the scoring state, s_j in [0, 1] = how much of the possible slope operator j sees."""
        dH = self._dH if self._rel is not None else getattr(self, "_dH_diag", None)
        if dH is None:
            return
        try:
            c = cands[int(j)]
            nrm = self._norms.setdefault(c.name, c.gens[0].op_norm())
            den = 2.0 * dH * nrm
            s.info["selection"].update(dH=dH, s_chosen=float(abs(g[int(j)]) / den) if den > 1e-300 else 0.0)
        except Exception:  # noqa: BLE001 - diagnostic only
            pass

    def select(self, s, cands, scores, ctx):
        if not cands:
            return [], "empty pool"
        if self._sat_on and self._fb is not None:
            return [Candidate("feedback", [])], None
        if self._sat_on and self._reuse_left > 0:
            order = self._last_order
            while self._reuse_idx < len(order) and order[self._reuse_idx] >= len(cands):
                self._reuse_idx += 1
            if self._reuse_idx >= len(order):
                return [], "saturation: ranking exhausted"
            c = cands[int(order[self._reuse_idx])]
            self._reuse_idx += 1
            self._reuse_left -= 1
            s.info["selection"] = {"top": [[c.name, 0.0, 0.0]], "rule": "reuse last ranking (saturation)"}
            return [c], None
        sel = self.p["select"]
        if sel == "random":
            j = int(self.rng.integers(len(cands)))
            s.info["selection"] = {"top": [[cands[j].name, 0.0, 0.0]], "rule": "random"}
            return [cands[j]], None
        g = self._g
        # geo_stop: "nu" = sqrt(g^T F^-1 g) (Sohail 2026), "max_nu" = max |nu_j| = max score (spec 7), "grad" = max|g|
        geo_stop = self.p["geo_stop"] if sel.startswith("geometric") else "grad"
        conv_val = {
            "nu": getattr(self, "_geo_norm", 0.0),
            "max_nu": float(np.max(np.abs(scores))),
            "grad": float(np.max(np.abs(g))),
        }[geo_stop]
        conv_name, conv_eps = {"nu": "||nu||_F", "max_nu": "max|nu|", "grad": "max|g|"}[geo_stop], self.eps
        converged = None
        if self._rel is not None:  # stop_rule = relative (replaces the absolute test for every selection rule)
            if self._dH0 and self._dH < self.p["stop_delta"] * self._dH0:
                converged = f"converged: dH/dH0 = {self._dH / self._dH0:.3g} < {self.p['stop_delta']:g}"
            conv_val, conv_name, conv_eps = (
                float(np.max(self._rel)),
                "stalled: max |g|/(2 dH ||G||)",
                self.p["stop_tau"],
            )
        key = scores
        if "dH0" in (self.p["gamma0_unit"], self.p["opt_unit"]):
            # symmetry ties (e.g. T(1,2) ~ T(3,4) under tour reversal) are broken by rounding noise, which depends on
            # the cost scale: treat scores equal to 10 relative digits as tied (stable sort: first index wins)
            key = np.round(scores / (float(np.max(np.abs(scores))) or 1.0), 10)
        order = ranking(key, self.p["ties"], self._draw(s, len(cands)))
        drawn = self.p["first_operator"] == "drawn" and not s.layers
        if drawn:  # by the slopes, not by the scores: Dynamic-ADAPT-QAOA gives a score to its best operator only
            w = np.nan_to_num(np.abs(np.asarray(g, float)), posinf=0.0)
            k = int(self.rng.choice(len(w), p=w / w.sum())) if w.sum() > 0 else int(order[0])
            order = np.concatenate([[k], order[order != k]])
        self._last_order = order
        top = [[cands[i].name, float(scores[i]), float(g[i])] for i in order[:10]]
        rule = sel + (", first operator drawn" if drawn else "")
        s.info["selection"] = {"top": top, "rule": rule, "max_grad": float(np.max(np.abs(g))),
                               "grad_norm": float(np.linalg.norm(g))}
        if self._rel is not None:
            s.info["selection"].update(max_rel=float(np.max(self._rel)), dH=self._dH, dH0=self._dH0)
        self._log_split(s, cands, order[0], g)
        if sel == "visibility" and getattr(self, "_geo_info", None):
            gi = self._geo_info
            s.info["selection"].update(c_max=gi["c_max"], argmax_g=gi["argmax_g"], agree=gi["agree_with_gradient"])
        if ctx.trace and ctx.trace.v >= 3:
            s.info["selection"]["all"] = [(c.name, float(v)) for c, v in zip(cands, scores)]
        if converged:
            return [], converged
        if self.p["step_rule"] == "dynamic" and self.cost_layer:
            if self._rel is not None:
                if conv_val < conv_eps:
                    return [], f"{conv_name} < {conv_eps:g}"
            elif np.max(np.abs(scores)) < self.eps:
                return [], f"max|g| < {self.eps:g}"
            c = cands[int(order[0])]
            d = self._dyn
            return [Candidate(c.name, c.gens, with_cost=d["with_cost"], meta={"gamma_init": d.get("gamma_init")})], None
        # with the way out on, a stall ends the run only when no operator lowers the energy either (FINDINGS 13)
        wait = self.p["stall_escape"] and self._rel is not None
        if wait and self._esc is not None:
            wait = np.max(self._esc["drop"]) > 1e-10
        if conv_val < conv_eps and not wait:
            return [], f"{conv_name} < {conv_eps:g}"
        if (
            sel.startswith("geometric")
            and self.p["geo_skip_repeat"]
            and cands[int(order[0])].name == getattr(self, "_last_name", None)
        ):
            # Sohail 2026 Alg. 1 line 11: the same operator again adds nothing; skip the append, optimise only.
            # With a converged inner optimiser (BFGS) the re-optimisation changes nothing and the same operator wins
            # forever (found on maxcut6, FINDINGS 3.7): stop when a re-optimisation left E unchanged.
            prev = getattr(self, "_reopt_E", None)
            if prev is not None and abs(prev - s.E) < 1e-10:
                return [], f"stalled: {cands[int(order[0])].name} wins again and re-optimisation did not change E"
            self._reopt_E = s.E
            s.info["extra"] = {"geo": f"{cands[int(order[0])].name} selected twice in a row: not appended"}
            return [Candidate("reoptimize", [])], None
        self._reopt_E = None
        if self.p["step_rule"] == "tetris":
            from hpcqc.methods.grow.rules.step import tetris_pick

            chosen = tetris_pick(cands, g, order, self.p["tetris_eps"])
            s.info["extra"] = {"tetris": ", ".join(f"{c.name}{list(c.gens[0].support)}" for c in chosen)}
            if self.p["ceo_variant"] == "mixed":  # CEO-ADAPT-VQE* with all its parts (Ramoa 2025, Sec. II C 3)
                chosen = [self._ceo_mvp(s, c, ctx) for c in chosen]
            return chosen, None
        best = cands[int(order[0])]
        if sel == "dla_cap":
            from hpcqc.methods.grow.rules.select import dla_cap_pick

            best, why = dla_cap_pick(self, s, cands, g, order, ctx)
            if best is None:
                return [], why
        if getattr(self, "_esc", None) is not None:
            best = Candidate(best.name, best.gens, meta={"beta_init": float(self._esc["theta"][int(order[0])])})
            s.info["selection"]["rule"] = "energy (stall escape)"
        if self.p["ceo_variant"] == "mixed":
            best = self._ceo_mvp(s, best, ctx)
        return [best], None

    def _ceo_mvp(self, s, c, ctx):
        """CEO-ADAPT-VQE* (Ramoa 2025 Sec. II B 4): after the OVP-CEO with the largest gradient is found, append
        instead the MVP-CEO on the same orbitals made of the QEs with nonzero gradient (one parameter each), if
        there is more than one such QE; otherwise keep the OVP-CEO (equivalent on the state, cheaper circuit).
        QE gradients are linear combinations of the OVP gradients already measured, so no budget is charged."""
        qes = c.gens[0].meta.get("qes") or []
        if len(qes) < 2:
            return c
        gq = ctx.engine.cand_grads(self.trial_state(s, ctx), ctx.problem.H, qes)
        nz = [q for q, v in zip(qes, gq) if abs(v) > self.p["ceo_zero_tol"]]
        info = s.info.get("extra") or {}
        if len(nz) < 2:
            info["ceo"] = f"OVP {c.name} (QE gradients {[round(float(v), 6) for v in gq]})"
            s.info["extra"] = info
            return c
        name = "MVP[" + ",".join(q.name for q in nz) + "]"
        info["ceo"] = f"{name} instead of {c.name} (QE gradients {[round(float(v), 6) for v in gq]})"
        s.info["extra"] = info
        return Candidate(name, nz)

    def accept(self, s, chosen, ctx):
        pr = ctx.problem
        if chosen and chosen[0].name == "feedback" and self._fb is not None:
            return self._feedback_layer(s, ctx)
        if chosen and chosen[0].name == "reoptimize":
            self._inner(s, ctx)
            return s
        with_cost = self.cost_layer and (self.p["step_rule"] != "dynamic" or chosen[0].with_cost)
        ops, params = [], []
        if self.cost_layer and with_cost:
            # angle = cscale * theta; theta starts at init_gamma (in units of 1 / dH0 if gamma0_unit = dH0)
            ops.append((pr.HC, 0, self._cscale, 0.0))
            g0 = chosen[0].meta.get("gamma_init") if chosen[0].meta else None
            params.append((self.p["init_gamma"] * self._gunit if g0 is None else g0) / self._cscale)
        for c in chosen:
            b0 = c.meta.get("beta_init") if c.meta else None
            for g in c.gens:
                ops.append((g, len(params), 1.0, 0.0))
                params.append(b0 if b0 is not None else (self.p["init_beta"] if self.cost_layer else 0.0))
            self.used_names.add(c.name)
        kind = "qaoa" if with_cost else ("mixer" if self.cost_layer else "vqe")
        L = Layer(ops, params, name="+".join(c.name for c in chosen), kind=kind, meta={"cost": with_cost})
        s.add_layer(L)
        self._last_name = chosen[-1].name
        if self.p["reopt"] == "none":
            from hpcqc.methods.feedback.nova import set_new_angles

            set_new_angles(self, s, L, ctx)
        else:
            self._inner(s, ctx)
        return s

    def _inner(self, s, ctx):
        """Inner optimisation: the configured optimiser, or for Geo-ADAPT (geo_inner = qngd) kappa steps of quantum
        natural gradient descent theta <- theta - eta F(theta)^+ grad E (Sohail 2026 Eq. 7; paper: kappa = 5,
        eta = 0.1, the full Fubini-Study metric at every step). Budget: 2 units per gradient component and 4 per
        independent metric element."""
        if not (self.p["select"].startswith("geometric") and self.p["geo_inner"] == "qngd"):
            ctx.optimize(s, obj_scale=self._oscale)
            return
        pr = ctx.problem
        ops = s.ops()
        m = np.flatnonzero(s.trainable)
        x = s.params.copy()
        for _ in range(self.p["geo_kappa"]):
            E, grad = ctx.engine.energy_grad(ops, x, pr.psi0, pr.H)
            G, _ = sv.fubini_study(ops, x, pr.psi0, len(x))
            Gm = G[np.ix_(m, m)]
            x[m] -= self.p["geo_eta"] * (
                np.linalg.pinv(Gm, rcond=self.p["geo_rcond"], hermitian=True) @ np.asarray(grad)[m]
            )
            ctx.budget.charge("gradient_component", 2 * len(m))
            ctx.budget.charge("qngd_metric", 4 * len(m) * (len(m) + 1) // 2)
        s.params = x
        s.refresh(ctx)
        s.info["opt"] = {"method": "qngd", "steps": self.p["geo_kappa"], "eta": self.p["geo_eta"]}

    def post_accept(self, s, ctx):
        rule = self.p["prune"]
        if not rule:
            return s
        from hpcqc.methods.grow.rules import prune as RP

        return RP.apply(rule, self, s, ctx)
