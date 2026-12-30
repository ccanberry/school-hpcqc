"""The rules of the papers, calculated again (used by tests/integration/test_audit.py and experiments/04_benchmark/scripts/audit_methods.py).

check_run(run, steps) runs a method once more, keeps the state after every step, and calculates every decision with the second calculator
(audit_own.py): the choice of an operator, a new angle, a removal, a stop, the price. `run` is a stored run file or a dictionary with
problem_spec, method (name, params), optimizer, budget_B and problem (the summary of the problem).
"""

from __future__ import annotations

import collections
import warnings

import numpy as np
from audit_own import Own


# ------------------------------------------------------------------ running a method again
class Recorder:
    """stands in for the trace: keeps a copy of the state after every step"""

    v = 0

    def __init__(self):
        self.snap = []

    def step(self, rec, s, ctx, initial=False):
        self.snap.append((s.copy(), rec))

    def method_line(self, *a, **k):
        pass

    def finish(self, *a, **k):
        pass


def again(run, steps):
    from hpcqc.core.budget import BudgetCounter
    from hpcqc.core.policy import Ctx, grow
    from hpcqc.methods.registry import make_policy
    from hpcqc.problems import make_problem

    pr = make_problem(dict(run["problem_spec"]))
    par = {k: v for k, v in run["method"]["params"].items() if v != "None"}
    pol, rec, before = make_policy(run["method"]["name"], **par), Recorder(), []
    old = pol.post_accept

    def hook(s, ctx):  # the state before anything is removed
        before.append(s.copy())
        return old(s, ctx)

    pol.post_accept = hook
    ctx = Ctx(pr, budget=BudgetCounter(run.get("budget_B")), trace=rec, opt_spec=run["optimizer"],
              rng=np.random.default_rng(par.get("seed") or 0), diagnostics={"metric_rank": False})  # fmt: skip
    s = grow(pol, ctx, max_steps=steps)
    return pr, pol, ctx, rec.snap, before, s.info.get("stop_reason")


# ------------------------------------------------------------------ the rules of the papers, calculated again
class Audit:
    def __init__(self, run, pr, pol, ctx, snap, before, stop, own):
        self.run, self.pr, self.pol, self.ctx, self.own = run, pr, pol, ctx, own
        self.snap, self.before, self.stop, self.p = snap, before, stop, pol.p
        self.n = self.wrong = self.acts = 0
        self.notes = collections.Counter()
        self.size = max(1.0, float(abs(own.H).max()))
        self.psi = {}

    def check(self, ok, what):
        self.n += 1
        if not ok:
            self.wrong += 1
            self.notes["WRONG: " + what] += 1

    def note(self, what, k=1):
        self.notes[what] += k

    def state(self, k):
        if k not in self.psi:
            s = self.snap[k][0]
            self.psi[k] = self.own.state(s.ops(), s.params)
        return self.psi[k]

    # -------- choosing from a list (ADAPT-VQE, ADAPT-QAOA and their relatives)
    def choice(self, scores, chosen, names, what, tol=None, fine=None):
        """is the chosen one the best? With "ties: first" also: is it the first of the equally good ones? fine: the same
        scores with 14 digits, because a difference of energies cannot tell equal from nearly equal"""
        best = max(scores)
        tol = 2e-6 * self.size if tol is None else tol
        if self.p.get("ties") == "random":  # there a difference of 1e-5 counts as equal (core/ties.py)
            tol = max(tol, 1.1e-5 * best)
        good = [i for i, v in enumerate(scores) if v >= best - tol]
        k = names.index(chosen)
        self.check(k in good, f"{what}: {chosen} has {scores[k]:.6g}, the best {names[int(np.argmax(scores))]} {best:.6g}")
        if fine is not None:
            self.check(np.abs(np.asarray(fine) - scores).max() < tol, f"{what}: difference of energies and commutator")
            top = max(fine)
            same = [i for i, v in enumerate(fine) if v >= top * (1 - 3e-10)]
            if len(same) > 1:
                self.note("steps with equally good operators")
                if self.p.get("ties") == "first":
                    self.check(k <= same[0], f"{what}: not the first of the equally good ones")

    def trial(self, k):
        psi = self.state(k)
        if self.pol.cost_layer:
            psi = self.own.gate(self.pr.HC, self.p["gamma0"], psi)
        return psi

    def grow_steps(self):
        o, pol, p = self.own, self.pol, self.p
        gens = [c.gens[0] for c in pol.cands]
        names = [c.name for c in pol.cands]
        for k in range(1, len(self.snap)):
            s, rec = self.snap[k]
            chosen = rec["chosen"]
            if chosen == ["reoptimize"]:
                self.note("steps that only train again")
                continue
            if p["step_rule"] == "dynamic" and pol.cost_layer:
                self._dynamic(k, gens, names, chosen)
            else:
                psi = self.trial(k - 1)
                g = np.array([o.slope(x, psi) for x in gens])
                if p["step_rule"] == "tetris":
                    self._tetris(g, gens, names, chosen, drawn=k == 1 and p.get("first_operator") == "drawn")
                elif p["select"].startswith("geometric"):
                    self._geometric(k, psi, g, gens, names, chosen)
                elif p["select"] == "random":
                    self.check(chosen[0] in names, "random operator from the list")
                    self.acts += 1
                elif p.get("ceo_variant") == "mixed":
                    self._ceo(psi, g, gens, names, chosen, rec)
                elif k == 1 and p.get("first_operator") == "drawn":  # the new starts: drawn with a chance like its slope
                    self.check(abs(g[names.index(chosen[0])]) > 0, "the first operator, drawn, has a slope")
                else:
                    self.choice(np.abs(g), chosen[0], names, "largest slope", fine=np.abs([o.exact_slope(x, psi) for x in gens]))
                    self.acts += 1
                if p["reopt"] == "none":
                    self._nova(k, psi, dict(zip(names, gens))[chosen[0]])
            if p.get("prune") == "pruned_adapt":
                self._pruned(k)
        if self.stop and self.stop.startswith("max|g|"):  # the end: is there really no operator with a slope?
            psi = self.state(len(self.snap) - 1) if p["step_rule"] == "dynamic" else self.trial(len(self.snap) - 1)
            top = max(abs(o.slope(x, psi)) for x in gens)
            self.check(top < pol.eps + 1e-6 * self.size, f"stopped although an operator has the slope {top:.2g}")
            self.note("stops checked")

    def _tetris(self, g, gens, names, chosen, drawn=False):
        used, g = set(), np.abs(g)
        where = {a: self.own.touches(x) for a, x in zip(names, gens)}
        for c in chosen:  # each one is the best of those that fit beside the others
            if c.startswith("MVP["):  # CEO-ADAPT: the parts of a coupled exchange, each with its own angle
                parts = c[4:-1].split(",")
                own = [i for i, x in enumerate(gens) if set(parts) <= {q.name for q in x.meta.get("qes") or []}]
                c = names[max(own, key=lambda i: g[i])]
                self.note("coupled exchanges added as separate parts")
            fits = [i for i, a in enumerate(names) if not where[a] & used]
            if drawn and not used:
                self.check(g[names.index(c)] > 0, "the first operator, drawn, has a slope")
                used |= where[c]
                continue
            self.choice([g[i] for i in fits], c, [names[i] for i in fits], "TETRIS, best that fits")
            used |= where[c]
        rest = [g[i] for i, a in enumerate(names) if not where[a] & used]
        self.check(not rest or max(rest) <= self.p["tetris_eps"] + 2e-6 * self.size, "TETRIS left out one that fits")
        self.acts += len(chosen) > 1

    def _geometric(self, k, psi, g, gens, names, chosen):
        V = np.array([self.own.op(x) @ psi for x in gens])
        mean = np.array([np.vdot(psi, v).real for v in V])
        eps = self.p["geo_eps"]
        if self.p["select"] == "geometric_diag":
            var = np.einsum("ij,ij->i", V.conj(), V).real - mean**2
            nu = np.abs(g) / (var + eps)
        else:
            F = (V.conj() @ V.T).real - np.outer(mean, mean)
            nu = np.abs((np.linalg.pinv(F, rcond=self.p["geo_rcond"], hermitian=True) if eps == 0
                         else np.linalg.inv(F + eps * np.eye(len(g)))) @ g)  # fmt: skip
        self.choice(nu, chosen[0], names, "largest natural slope", tol=1e-4 * max(1.0, max(nu)))
        self.acts += names[int(np.argmax(nu))] != names[int(np.argmax(np.abs(g)))]

    def _dynamic(self, k, gens, names, chosen):
        """Yanakiev 2024, Alg. 1 with Eq. 16 and 17; H+ is the part of H that changes its sign under the operator"""
        o, p, psi, H = self.own, self.p, self.state(k - 1), self.own.H
        g = np.abs([o.slope(x, psi) for x in gens])
        first = [i for i in range(len(g)) if g[i] >= max(g) - 2e-6 * self.size]
        with_cost, layer = [], self.snap[k][0].layers[-1]
        for i in first:  # with equally good operators any of them may be tested
            A = o.op(gens[i])
            single = gens[i].kind == "pauli" and len(gens[i].terms) == 1
            swap = p.get("dyn_swaps") and gens[i].kind == "perm" and gens[i].mask is None
            if single or swap:
                Hp = (H - A @ H @ A) / 2
                b, c, d = (np.vdot(psi, A @ (Hp @ x)) for x in (psi, Hp @ psi, Hp @ (Hp @ psi)))
                B, C, D = (1j * b).real, c.real, (1j * d).real
                skip = abs(C) <= p["dyn_delta1"] + 1e-9 * self.size**2 and B * D > p["dyn_delta2"]
            else:
                skip = False
                self.note("no test: the operator is not a Pauli string")
            with_cost.append(not skip)
            if skip and names[i] == chosen[0] and not layer.meta.get("cost"):
                break
        has = bool(layer.meta.get("cost"))
        if k == 1 and p.get("first_operator") == "drawn":
            self.check(g[names.index(chosen[0])] > 0, "the first operator, drawn, has a slope")
            return
        self.check(has in with_cost, f"cost layer {has}, the test says {with_cost[-1]}")
        self.acts += not has
        if has:
            a = self.p["dyn_gamma"]
            up, down = o.gate(self.pr.HC, a, psi), o.gate(self.pr.HC, -a, psi)
            sc = [max(abs(o.slope(x, up)), abs(o.slope(x, down))) for x in gens]
            self.choice(sc, chosen[0], names, "largest slope behind a cost layer")
        else:
            self.choice(g, chosen[0], names, "largest slope without a cost layer")

    def _ceo(self, psi, g, gens, names, chosen, rec):
        """the best coupled exchange; if more than one of its parts has a slope, the parts are added instead"""
        g = np.abs(g)
        good = [i for i in range(len(g)) if g[i] >= max(g) - 2e-6 * self.size]
        ok = False
        for i in good:
            parts = gens[i].meta.get("qes") or []
            nz = [q.name for q in parts if abs(self.own.slope(q, psi)) > 1e-7]
            want = names[i] if len(parts) < 2 or len(nz) < 2 else "MVP[" + ",".join(nz) + "]"
            ok |= want == chosen[0]
        self.check(ok, f"CEO: {chosen[0]}")
        self.acts += chosen[0].startswith("MVP")

    def _nova(self, k, psi, gen):
        """Tang 2024, Eq. 4 to 10: the new angle is minus gamma times the slope, or the slope divided by the curvature (ours:
        by its size, and the first rule where it is zero)"""
        o, h, A = self.own, 1e-3, self.own.op(gen)
        g, eta = o.exact_slope(gen, psi), self.p["nova_eta"]
        want = -eta * g
        if self.p["angle_rule"] == "newton":
            up, mid, down = (o.E(o.gate(gen, a, psi)) for a in (h, 0.0, -h))
            v = A @ psi
            bend = 2 * (o.E(v) - np.vdot(o.H @ psi, A @ v).real)
            self.check(abs((up - 2 * mid + down) / h**2 - bend) < 1e-3 * self.size, "NoVa: curvature by differences of energies")
            if abs(bend) < 1e-5:
                self.note("curvature zero: step of the first rule")
            else:
                want = -g / abs(bend)
                self.note("curvature negative", int(bend < 0))
        got = float(self.snap[k][0].params[-1])
        self.check(abs(got - want) <= 1e-5 + 2e-3 * abs(want), f"NoVa angle {got:.6g}, should be {want:.6g}")
        self.acts += 1

    def _pruned(self, k):
        """Vaquero-Sabater 2025, Eq. 2 to 5"""
        a, b = self.before[k - 1], self.snap[k][0]
        slot = [1 if L.meta.get("cost") else 0 for L in a.layers]
        th = np.array([abs(a.layer_params(i)[slot[i]]) for i in range(len(a.layers))])
        n = len(th)
        if n < 2:
            return
        f = np.exp(-self.p["prune_alpha"] * np.arange(1, n + 1) / n) / np.maximum(th, 1e-150) ** 2
        i = int(np.argmax(f))
        go = th[i] < self.p["prune_kappa"] * th[-self.p["prune_m"] :].mean()
        names = [L.name for L in a.layers]
        want = names[:i] + names[i + 1 :] if go else names
        self.check([L.name for L in b.layers] == want, f"removal of layer {i + 1}: should be {go}")
        self.acts += go

    # -------- feedback
    def feedback(self):
        o, p, name = self.own, self.p, self.run["method"]["name"]
        dt, Hp, drivers = p["dt"], self.pol.Hp, self.pol.drivers
        HP, HD, L = o.op(Hp), [o.op(d) for d in drivers], None
        if name == "falqon_c":
            cost, pen = self._parts()
            self.check(abs(HP - cost).max() < 1e-9 * self.size, "FALQON-C: the circuit has the cost only")
            HP, L = cost, cost + float(self.run["problem"]["penalty"] if p["gamma"] is None else p["gamma"]) * pen
        psi = np.array(self.pr.psi0, complex)
        beta, E0 = np.zeros(len(HD)), o.E(psi)
        from scipy.sparse.linalg import expm_multiply

        def layer(psi, beta):
            psi = expm_multiply(-1j * dt * HP, psi)
            for b, D in zip(beta, HD):
                psi = expm_multiply(-1j * b * dt * D, psi) if b else psi
            return psi

        s = self.snap[-1][0]
        for k in range(len(s.layers)):
            got = np.array(s.layers[k].params, float)
            back = 0
            new = layer(psi, beta)
            if name == "bls_falqon":  # Huang 2026, Alg. 3, lines 3 to 7: the angle times tau until the energy does not rise
                while o.E(new) > E0 + 1e-12 * max(1.0, abs(E0)) and back < p["tries"]:
                    beta, back = p["tau"] * beta, back + 1
                    new = layer(psi, beta)
                self.acts += back > 0
            self.check(abs(got[0] - dt) < 1e-12 and np.allclose(got[1:], beta * dt, atol=2e-6 * dt * self.size),
                       f"layer {k + 1}: angles {got[1:] / dt}, should be {beta}")  # fmt: skip
            # go on with the angles of the run, so that rounding does not add up. BLS-FALQON measures the slope for the
            # next layer before any correction (line 9)
            seen = layer(psi, got[1:] / dt / p["tau"] ** back) if back else None
            psi = layer(psi, got[1:] / dt)
            E1 = o.E(psi)
            self.note("energy rises", int(E1 > E0 + 1e-9 * self.size))
            E0 = E1
            A = np.array([o.slope(D, psi if seen is None else seen, L) for D in HD])
            beta = -A * (p["K"] if name == "falqon_c" else 1.0)
            if name == "so_falqon":  # Arai 2024, Eq. 9 to 11 and the text below: the sign turns if B < 0
                D = HD[0]
                C1 = D @ HP - HP @ D
                B = np.vdot(psi, (C1 @ D - D @ C1) @ psi).real / 2
                C = np.vdot(psi, (C1 @ HP - HP @ C1) @ psi).real
                second = -(A[0] + dt * C) / (2 * dt * abs(B)) if abs(B) > 1e-13 else np.inf
                if abs(second) <= abs(A[0]):
                    beta = np.array([second])
                    self.acts += 1
                self.note("curvature not positive", int(B < 0))
        if name in ("falqon", "fqa", "fqa_multi", "falqon_c"):
            self.acts += len(s.layers)

    def _parts(self):
        """the length and the broken rules of the usual encoding, from the map"""
        import copy

        a, b = copy.deepcopy(self.run), copy.deepcopy(self.run)
        a["problem"]["penalty"], b["problem"]["penalty"] = 0.0, 1.0
        x, y = Own(a, self.pr).H, Own(b, self.pr).H
        return x, y - x

    # -------- the price: 1 per energy, 2 per slope, the same for everybody
    def price(self):
        p, name = self.p, self.run["method"]["name"]
        if name == "vans":  # tries a changing number of gates in every round (checked in tests/unit)
            return
        M = len(getattr(self.pol, "cands", []) or [])
        for k in range(1, len(self.snap)):
            s, rec = self.snap[k]
            opt, trained = rec["opt"] or {}, self.before[k - 1] if len(self.before) >= k else s
            want = 0
            if name in ("falqon", "fqa", "fqa_multi", "falqon_c"):
                want = 2 * len(self.pol.drivers)
            elif name == "so_falqon":
                want = 4
            elif name == "bls_falqon":
                want = 2 + rec["feedback"]["steps_back"]
            elif name == "ama_qaoa_plus":
                n = len(self.pol.pool)
                tried = 0 if k == 1 else rec["budget_sel"]  # the last look, which adds nothing, is not written down
                want = tried + opt["nit"] * (1 + 2 * len(s.params))
                self.check(k == 1 or tried % (3 * p["samples"]) == 0 and tried <= 3 * p["samples"] * n * n, "price of AMA")
            else:
                if name == "ahwo_qaoa":
                    want = 2 * (len(self.pol.pool) - (k - 1))
                elif name == "ha_adapt":
                    want = 4 * M
                elif "select" in p and p["select"] != "random" and name != "qaoa_layerwise":
                    want = 2 * M  # every operator of the list is tried: one slope each
                    if p["select"] == "geometric_diag":
                        want += M
                    if p["select"] == "geometric_full":
                        want += 4 * M * (M + 1) // 2
                    if p["step_rule"] == "dynamic" and self.pol.cost_layer:
                        want += 3 * ("B=" in rec["extra"]["dynamic"]) + 4 * M * bool(s.layers[-1].meta.get("cost"))
                if opt.get("method") == "qngd":
                    a = int(trained.trainable.sum())
                    want += opt["steps"] * (2 * a + 4 * a * (a + 1) // 2)
                elif opt:
                    want += opt["nfev"] + 2 * int(trained.trainable.sum()) * opt["njev"]
                if p.get("angle_rule") == "newton" and p.get("reopt") == "none":
                    want += 2
                if (rec.get("prune") or {}).get("removed"):
                    if name == "ha_adapt":
                        continue  # trains twice in this step
                    want += 1
            self.check(rec["budget_step"] == want, f"price of step {k}: {rec['budget_step']}, should be {want}")
        self.note("prices checked", len(self.snap) - 1)

    def vans(self):
        """Bilkis 2023: the circuit begins in |0..0>, and the energy that is kept never goes up by itself"""
        first = self.snap[0][0].layers[0]
        psi = np.array(self.pr.psi0, complex)
        if first.name == "to |0..0>":
            from hpcqc.core.ir import Op

            psi = self.own.state([Op(g, None) for g, *_ in first.ops], [])
        self.check(abs(abs(psi[0]) - 1) < 1e-9, "VAns does not begin in |0..0>")
        E = [r["E"] for _, r in self.snap]
        self.acts += sum(y < min(E[: i + 1]) - 1e-7 * self.size for i, y in enumerate(E[1:]))

    def hva(self):
        """Wiersema 2020: the layers are the parts of the energy, each made of operators that commute"""
        from audit_own import word

        H = self.own.H.toarray().ravel()
        P = [self.own.op(g).toarray() for g in self.pol.parts]
        if self.run["problem_spec"].get("h") and self.run["problem_spec"]["type"] == "heisenberg":
            P.append(sum(word(f"Z{q}", self.pr.n) for q in range(self.pr.n)).toarray())
            keeps = all(np.abs(P[-1] @ a - a @ P[-1]).max() < 1e-9 for a in P)
            self.check(keeps, "HVA: a layer changes the number of spins up")
            self.note("the field is not in the circuit: it does nothing to a state with a fixed number of spins up")
        x, *_ = np.linalg.lstsq(np.array([a.ravel() for a in P]).T, H, rcond=None)
        self.check(np.abs(sum(c * a.ravel() for c, a in zip(x, P)) - H).max() < 1e-9 * self.size, "HVA: parts do not add up")
        for g in self.pol.parts:
            t = [self.own._from_masks(type(g)("t", g.n, [u])) for u in g.terms]
            self.check(all(abs(a @ b - b @ a).max() < 1e-12 for i, a in enumerate(t) for b in t[i + 1 :]), "HVA: a part does not commute")
        self.acts += len(self.snap[-1][0].layers)

    # -------- PECT
    def pect(self):
        p = self.p
        M = int(self.snap[0][0].trainable.sum())
        self.check(M == self.pol.M, "PECT: number of trained angles")
        H = p["H0"]
        for k in range(1, len(self.snap)):
            s = self.snap[k][0]
            self.check(not np.any(s.params[~s.trainable]), "PECT: an angle that is not trained is not zero")
            self.check(int(s.trainable.sum()) == M, "PECT: the number of trained angles changed")
            if k == 1:
                continue
            old, x = self.snap[k - 1][0], self.snap[k][1]["extra"]["pect"]
            weak = np.flatnonzero(old.trainable & (np.abs(old.params) < H))
            self.check(x["pruned"] == len(weak), f"PECT: {x['pruned']} removed, should be {len(weak)}")
            kept = old.trainable & (np.abs(old.params) >= H)
            self.check(np.all(s.trainable[kept]), "PECT: a strong angle was removed")
            K, N = len(weak), self.pol.Np
            H = H / 2 if K > (1 + p["delta"]) * N else 2 * H if K < (1 - p["delta"]) * N else H
            self.check(abs(x["H_next"] - H) < 1e-15, "PECT: new threshold")
            self.acts += K > 0

    # -------- fixed circuits: built again from the formula of the paper
    def fixed(self):
        o, pr, p, name, n = self.own, self.pr, self.p, self.run["method"]["name"], self.pr.n
        s = self.snap[-1][0]
        x, psi, k = list(s.params), np.array(pr.psi0, complex), 0
        from audit_own import word

        def turn(M, a, psi):
            from scipy.sparse.linalg import expm_multiply

            return expm_multiply(-1j * a * M, psi)

        if name == "qaoa_layerwise":
            M = o.op(self.pol.cands[0].gens[0])
            for a, b in zip(x[::2], x[1::2]):
                psi = turn(M, b, turn(o.H, a, psi))
        elif name in ("ma_qaoa", "xqaoa"):
            terms = [(float(np.real(t.c[0])), t) for t in self.pol.cost]
            Z = [w * word("".join(f"Z{q}" for q in range(n) if int(t.terms[0][2]) >> (n - 1 - q) & 1), n)
                 for w, t in terms]  # fmt: skip
            if Z:
                self.check(abs(sum(Z) - o.H).max() < 1e-9 * self.size, "the edges do not add up to the cost")
            while k < len(x):
                for M in Z:
                    psi, k = turn(M, x[k], psi), k + 1
                if name == "ma_qaoa":
                    for q in range(n):
                        psi, k = turn(word(f"X{q}", n), x[k], psi), k + 1
                    continue
                both = {"x=y": (0, 0), "xy": (0, n), "y": (None, 0)}[p["mixer"]]
                for q in range(n):  # X first, then Y (Vijendran 2024: the Y rotation comes after the X rotation)
                    if both[0] is not None:
                        psi = turn(word(f"X{q}", n), x[k + q], psi)
                for q in range(n):
                    psi = turn(word(f"Y{q}", n), x[k + both[1] + q], psi)
                k += n * (2 if p["mixer"] == "xy" else 1)
        elif name == "hea_vqe":
            for l in range(p["layers"]):
                for q in range(n):  # RZ RY RZ with half angles
                    for a in "ZYZ":
                        psi, k = turn(word(f"{a}{q}", n), x[k] / 2, psi), k + 1
                for q in range(n if n > 2 else n - 1):
                    psi = o.cnot(q, (q + l % (n - 1) + 1) % n, psi)
        elif name == "uccsd":
            from audit_own import excitation

            pool = {g.name: g for g in pr.pool(p["pool"])}
            self.check(len(s.layers) == len(pool), "UCCSD: every excitation once")
            for L, a in zip(s.layers, x):
                psi = turn(excitation(pool[L.name].meta["cre"], pool[L.name].meta["ann"], n), a, psi)
        else:
            return
        got = self.snap[-1][1]["E"]
        self.check(abs(o.E(psi) - got) < 1e-7 * self.size, f"circuit of the paper: {o.E(psi):.8f}, run {got:.8f}")
        self.acts += 1
        self.note("circuit built again from the formula")

    # -------- the constrained methods
    def ama(self):
        """Ni 2024, Alg. 1: the score of every added move, at the same random angles"""
        o, p, pol = self.own, self.p, self.pol
        for k in range(1, min(len(self.snap) - 1, 4)):
            s, psi = self.snap[k][0], self.state(k)
            seed = 100 + k
            pol.rng, rng = np.random.default_rng(seed), np.random.default_rng(seed)
            take, log = pol._layer(s, self.ctx)
            B, base = rng.uniform(0, 2 * np.pi, p["samples"]), []
            for j, (nm, sc, _) in zip(take, log):
                best, mine = -np.inf, None
                for i in range(len(pol.pool)):
                    if i in base:
                        continue

                    def at(a, moves=(*base, i), v=psi):  # all moves of the layer share the angle a
                        for m in moves:
                            v = o.gate(pol.pool[m], a, v)
                        return o.E(v)

                    E = [at(b) for b in B]
                    D = [(at(b + 1e-4) - at(b - 1e-4)) / 2e-4 for b in B]
                    size = np.mean(D) if p["signed"] else np.mean(np.abs(D))
                    v = -(1 - p["f1"]) * np.mean(E) + p["f1"] * size
                    best, mine = max(best, v), v if i == j else mine
                self.check(abs(mine - sc) < 1e-5 and mine > best - 1e-5, f"AMA: score of {nm} {sc:.6f}, {mine:.6f}, best {best:.6f}")
                base.append(j)
                self.acts += 1

    def ahwo(self):
        """Hao 2026, Fig. 2: the operator that gives the lowest cost when it acts once on the state"""
        o, used = self.own, []
        cost, _ = self._parts()
        for k in range(1, len(self.snap)):
            psi = self.state(k - 1)
            rest = [g for g in self.pol.pool if g.name not in used]
            val = []
            for g in rest:
                v = o.op(g) @ psi
                nn = np.vdot(v, v).real
                val.append(-np.inf if nn < 1e-12 else -np.vdot(v, cost @ v).real / nn)
            self.choice(val, self.snap[k][1]["chosen"][0], [g.name for g in rest], "AHWO: lowest cost")
            used.append(self.snap[k][1]["chosen"][0])
            self.acts += 1

    def ha(self):
        """He 2026, Step 2 to 6: best angle for the part of the energy that touches the orbitals, score |h sin 2 theta|"""
        import scipy.sparse as sp
        from audit_own import hop, ladder_down
        from scipy.optimize import minimize

        pol, n, H = self.pol, self.pr.n, self.pr.fermionic()

        def part(terms):
            M = sp.csr_matrix((1 << n, 1 << n), dtype=complex)
            for v, ops in terms:
                T = sp.identity(1 << n, format="csr", dtype=complex)
                for w, t in ops:
                    a = ladder_down(w, n)
                    T = T @ (a.conj().T if t == "+" else a)
                M = M + v * T
            return M

        subs, h = [], []
        for c in pol.cands:
            cre, ann = c.gens[0].meta["cre"], c.gens[0].meta["ann"]
            on, T = set(cre) | set(ann), hop(cre, ann, n)
            subs.append(part([t for t in H if on & {w for w, _ in t[1]}]))
            same = [t for t in H if sorted(w for w, a in t[1] if a == "+") == sorted(cre)
                    and sorted(w for w, a in t[1] if a == "-") == sorted(ann)]  # fmt: skip
            h.append(float((T.conj().T @ part(same)).diagonal().sum().real / (T.conj().T @ T).diagonal().sum().real))
        for k in range(1, len(self.snap)):
            psi, best = self.state(k - 1), []
            for c, S in zip(pol.cands, subs):
                def f(t, g=c.gens[0], S=S, psi=psi):
                    return self.own.E(self.own.gate(g, float(np.atleast_1d(t)[0]), psi), S)

                best.append(float(minimize(f, [0.0], method="BFGS", options={"gtol": 1e-9}).x[0]))
            sc = np.abs(np.array(h) * np.sin(2 * np.array(best)))
            self.choice(sc, self.snap[k][1]["chosen"][0], [c.name for c in pol.cands], "HA: |h sin 2 theta|", tol=1e-5)
            self.acts += 1

    def fqa_start(self):
        """Larsen 2024: the start is the ground state of the driver with the right number of electrons"""
        D, b = self.own.op(self.pol.drivers[0]).toarray(), self.own.bits()
        up, down, psi = b[::2].sum(0), b[1::2].sum(0), np.array(self.pr.psi0)
        k = int(np.argmax(np.abs(psi)))
        same = np.flatnonzero((up == up[k]) & (down == down[k]))
        low = np.linalg.eigvalsh(D[np.ix_(same, same)])[0]
        at = float(np.vdot(psi, D @ psi).real)
        self.note("start is the ground state of the driver" if abs(at - low) < 1e-8 else "start is NOT the ground state of the driver")


FEEDBACK = {"falqon": 120, "so_falqon": 120, "bls_falqon": 120, "falqon_c": 60, "fqa": 60, "fqa_multi": 60}  # layers to check


def check_run(run, steps):
    """run a method again and check every decision; returns the numbers for one row of the table"""
    warnings.filterwarnings("ignore")
    name = run["method"]["name"]
    pr, pol, ctx, snap, before, stop = again(run, FEEDBACK.get(name, steps))
    own = Own(run, pr)
    a = Audit(run, pr, pol, ctx, snap, before, stop, own)
    own_H = own._from_masks(pr.H) if pr.H.kind == "pauli" else None
    if own_H is not None:
        a.check(abs(own_H - own.H).max() < 1e-9 * a.size, "the cost of the program is not the cost of the raw data")
    else:
        a.check(np.abs(own.H.diagonal() - pr.H.diag).max() < 1e-9 * a.size, "lengths of the tours")
    old = [h["E"] for h in run.get("steps") or []]
    same = sum(abs(s[1]["E"] - e) < 1e-7 * a.size for s, e in zip(snap, old))
    ks = sorted({0, 1, 2, 3, len(snap) // 2, len(snap) - 1} & set(range(len(snap))))
    far = max(abs(own.E(a.state(k)) - snap[k][1]["E"]) for k in ks)
    a.check(far < 1e-7 * a.size, f"energy differs by {far:.2g}")
    E = [r["E"] for _, r in snap]
    rises = sum(y > x + 1e-8 * a.size for x, y in zip(E, E[1:]))
    rule = {"pect": a.pect, "ama_qaoa_plus": a.ama, "ahwo_qaoa": a.ahwo, "ha_adapt": a.ha, "vans": a.vans, "hva": a.hva}
    if name in FEEDBACK:
        a.feedback()
        if name == "fqa":
            a.fqa_start()
    elif name in ("qaoa_layerwise", "ma_qaoa", "xqaoa", "hea_vqe", "uccsd"):
        a.fixed()
    elif name in rule:
        rule[name]()
    elif hasattr(pol, "cands") and "select" in pol.p:
        a.grow_steps()
    if len(snap) > 1:
        a.price()
    return dict(steps=len(snap) - 1, compared=min(len(snap), len(old)), same=same, decisions=a.n, wrong=a.wrong, acts=int(a.acts), rises=rises,
                energy_off=f"{far:.1e}", taken=" ".join(sorted(own.taken))[:80], notes="; ".join(f"{k} ({v})" for k, v in a.notes.items() if v))  # fmt: skip
