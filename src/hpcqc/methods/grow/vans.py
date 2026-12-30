"""VAns, variable ansatz (Bilkis et al. 2023, arXiv:2103.06712, Sec. II, Alg. 1), with the concrete choices of the
authors' code github.com/matibilkis/qvans (main.py, utilities/idinserter.py, simplifier.py, unitary_killer.py,
evaluator.py). Checked against both 2026-12-08 (FINDINGS 3.6).

One iteration (qvans main.py loop = paper Alg. 1 lines 6-10):
    1. insertion: int(Exp(scale = rate) + 1) identity-resolved blocks (rate 1.5), each two-qubit with
       probability 0.8, else single-qubit; position uniform after the first n gates (our choice where the rules
       left fewer than n gates, e.g. H6 from Hartree-Fock: at the end of the circuit); qubits drawn with
       p ~ exp(T (1 - c_q / sum c)) where c_q + 1 = gate count on qubit q (two-qubit blocks: CNOT count), so weakly
       connected qubits are preferred (paper Sec. II B); T = 1 if the current energy is within 10 % of the best,
       else 10 (qvans scheduler_selector_temperature).
         single-qubit block  RZ RX RZ on q;  two-qubit block  CNOT(i,j) RZ_i RX_i RZ_i RX_j RZ_j RX_j CNOT(i,j)
       new angles: +-epsilon (epsilon = 0.1, random signs), the qvans "epsilon" initialisation.
    2. simplification rules 1-5 (paper Sec. II C; |0..0> input):
         r1 CNOT whose control is still |0> at the start of the circuit is removed
         r2 two consecutive identical CNOTs cancel
         r3 RZ acting on a qubit still in |0> is removed
         r4 consecutive rotations of the same axis on a qubit merge (angles add); "consecutive" also across a CNOT
            the rotation commutes with: RZ on its control, RX on its target (qvans rules 6-9)
         r5 a run of >= 4 rotations on one qubit (nothing else on that qubit in between) is compiled into
            RZ RX RZ with the same action (Euler angles; the paper's ">= 3" would rewrite a 3-run into itself)
    3. optimise all angles (BFGS).
    4. accept (qvans evaluator.accept_energy): (E - E_best) / |E_best| < a, a = 0.01, a *= 0.9 at every new best
       energy. (The paper describes a Metropolis step exp(-beta dC/C0); the code uses this threshold.)
    5. if accepted, rule 6 (qvans unitary_killer): try removing each rotation at its current angle (1 unit each);
       a removal is admissible if E_new <= E_ref or with probability exp(-|E_new - E_ref| / |E_ref| * w),
       w = 2 / a; take the admissible one with the lowest energy, simplify (rules 1-5), repeat until none is
       admissible. E_ref = the energy after step 3.
    6. back to the best circuit after `wait` (25) iterations without a new best (qvans wait_to_get_back).
Start state |0..0> on every problem, because rules r1 and r3 are only true there ("Here we assume that the circuit is
initialized to |0>", Sec. II C). A problem with another product start (|+..+> of MaxCut, Hartree-Fock) gets fixed gates
in front that turn it back into |0..0>; an entangled start (a mixture of valid tours) is refused. Until 2026-12-28 the
circuit started in the state of the problem. On MaxCut and one-hot problems the rules then destroyed the state in every
round, so that only the first training counted (FINDINGS 25.78).
Start circuit: RZ RX RZ on every qubit. "Randomly initialize the parameters" (Alg. 1): 4 pi N(0, 1) as in qvans
(variational.py), so anywhere on the circle. Until 2026-12-28 they were +-epsilon like those of a new block; without
CNOTs the signs do not matter for a cost of Z terms, so all seeds began at the same point.
disturb: qvans adds 4 pi N(0, 1) min(1, |N(0, 0.5)|) to all angles before a training with probability 0.5. The paper
does not mention it, so it is off (0) here. At the end the best circuit found is returned.
The DLA uses the gate-level rule (conjugation through CNOTs).
"""

from __future__ import annotations

import numpy as np

from hpcqc.core.ir import FixedGate
from hpcqc.core.policy import Candidate, Layer, Policy, State
from hpcqc.problems import pools as P


def _rot(axis, t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    if axis == "rx":
        return np.array([[c, -1j * s], [-1j * s, c]])
    return np.array([[np.exp(-1j * t / 2), 0], [0, np.exp(1j * t / 2)]])


def zxz_angles(U):
    """(gamma, beta, alpha) with U = phase * Rz(alpha) Rx(beta) Rz(gamma), i.e. time order rz(gamma), rx(beta),
    rz(alpha)."""
    U = U / np.sqrt(np.linalg.det(U))
    cb = min(1.0, abs(U[0, 0]))
    b = 2 * np.arccos(cb)
    if abs(np.sin(b / 2)) < 1e-12:
        apc, amc = -2 * np.angle(U[0, 0]), 0.0
    elif abs(cb) < 1e-12:
        apc, amc = 0.0, 2 * (np.angle(U[1, 0]) + np.pi / 2)
    else:
        apc = -2 * np.angle(U[0, 0])
        amc = 2 * (np.angle(U[1, 0]) + np.pi / 2)
    a, c = (apc + amc) / 2, (apc - amc) / 2
    return c, b, a


def to_zero(psi0, n):
    """[(gate, qubit)] that turn a start state made of |0>, |1> and |+> into |0..0>; None for any other state"""
    psi, out = np.asarray(psi0, dtype=complex).ravel(), []
    for q in range(n):
        v = psi.reshape(1 << q, 2, -1)
        zero, one = v[:, 0, :], v[:, 1, :]
        if np.abs(one).max() < 1e-9:
            continue
        if np.abs(zero).max() < 1e-9:
            out.append(("x", q))
        elif np.abs(zero - one).max() < 1e-9:
            out.append(("h", q))
        else:
            return None
    return out


class VansPolicy(Policy):
    """VAns: identity-block insertion, simplification, threshold acceptance, informed gate removal (qvans)."""

    dla_rule = "gate-level: rotations conjugated through later Clifford gates (plan 4.6)"
    defaults = dict(
        iterations=40,
        seed=0,
        epsilon=0.1,
        disturb=0.0,
        rate=1.5,
        p_two=0.8,
        accept=0.01,
        accept_decay=0.9,
        wait=25,
        max_gates=300,
        stop_at_target=False,
    )
    start = ()  # fixed gates that turn the start state of the problem into |0..0>
    _cx = {}  # (control, target) -> the gate; every new one would make its own table of 2^n numbers

    def _kick(self):
        e = self.p["epsilon"]
        v = [float(self.rng.choice([-1.0, 1.0]) * e) for _ in range(6)]
        return lambda k: v[k % 6]

    def init_state(self, ctx):
        pr = ctx.problem
        self.n = pr.n
        self.rng = np.random.default_rng(self.p["seed"])
        undo = to_zero(pr.psi0, self.n)
        if undo is None:
            raise ValueError("VAns starts in |0..0>; the start state of this problem is entangled")
        self.start, self._cx = [FixedGate(g, (q,), self.n) for g, q in undo], {}
        self.gates = []
        for q in range(self.n):
            v = [float(x) for x in 4 * np.pi * self.rng.standard_normal(3)]
            self.gates += [["rz", (q,), v[0]], ["rx", (q,), v[1]], ["rz", (q,), v[2]]]
        self._rot = {}
        s = self._build(pr)
        ctx.optimize(s)
        self._read(s)
        self.a = self.p["accept"]
        self.best = (s.E, [list(g) for g in self.gates])
        self.no_improve = 0
        return s

    def hint_generators(self, ctx):
        n = ctx.problem.n
        return [P.single(n, f"{o}{q}") for q in range(n) for o in "XZ"]

    def _rotgen(self, axis, q):
        key = (axis, q)
        if key not in self._rot:
            self._rot[key] = P.single(self.n, f"{axis.upper()}{q}")
        return self._rot[key]

    def _build(self, pr, gates=None, ctx=None):
        """State of the gate list; with ctx the state and energy are computed (otherwise only on optimise)."""
        gates = self.gates if gates is None else gates
        s = State(pr)
        if self.start:
            s.add_layer(Layer([(g, None, 1.0, 0.0) for g in self.start], [], "to |0..0>", "gate"))
        for g in gates:
            if g[0] in ("rx", "ry", "rz"):
                s.add_layer(Layer([(self._rotgen(g[0][1], g[1][0]), 0, 0.5, 0.0)], [g[2]], f"{g[0]}{g[1][0]}", "gate"))
            else:
                if tuple(g[1]) not in self._cx:
                    self._cx[tuple(g[1])] = FixedGate("cx", g[1], self.n)
                s.add_layer(Layer([(self._cx[tuple(g[1])], None, 1.0, 0.0)], [], f"cx{g[1]}", "gate"))
        if ctx is not None:
            s.refresh(ctx)
        return s

    def _read(self, s, gates=None):
        gates = self.gates if gates is None else gates
        k = 0
        for g in gates:
            if g[0] in ("rx", "ry", "rz"):
                g[2] = float(s.params[k])
                k += 1

    def _energy(self, ctx, gates):
        return self._build(ctx.problem, gates, ctx).E

    def done(self, s, ctx):
        if self.p["stop_at_target"] and s.history and s.history[-1]["reached"]:
            return True, "target reached"
        if s.step >= self.p["iterations"]:
            if self.best[0] < s.E - 1e-12:  # return the best circuit found
                self.gates = [list(g) for g in self.best[1]]
                b = self._build(ctx.problem, ctx=ctx)
                s.layers, s.params, s.trainable, s.psi, s.E = b.layers, b.params, b.trainable, b.psi, b.E
            return True, f"iterations={self.p['iterations']}"
        return False, None

    def propose(self, s, ctx):
        return [Candidate("insert", [])]

    def select(self, s, cands, scores, ctx):
        return cands, None

    # ------------------------------------------------------------ insertion (qvans idinserter)
    def _counts(self, gates):
        c = np.ones((self.n, 2))
        for g in gates:
            if g[0] == "cx":
                for w in g[1]:
                    c[w, 1] += 1
            else:
                c[g[1][0], 0] += 1
        return c

    def _pick(self, counts, k, T):
        w = np.exp(T * (1 - counts / counts.sum()))
        return [int(x) for x in self.rng.choice(self.n, size=k, replace=False, p=w / w.sum())]

    def _insert(self, gates, T):
        nb = int(self.rng.exponential(self.p["rate"]) + 1)
        desc = []
        for _ in range(nb):
            c = self._counts(gates)
            if len(gates) < self.n:
                pos = len(gates)
            else:
                pos = self.n - 1 if len(gates) == self.n else int(self.rng.integers(self.n, len(gates) + 1))
            v = self._kick()
            if self.n > 1 and self.rng.random() < self.p["p_two"]:
                i, j = self._pick(c[:, 1], 2, T)
                block = [
                    ["cx", (i, j), 0.0],
                    ["rz", (i,), v(0)],
                    ["rx", (i,), v(1)],
                    ["rz", (i,), v(2)],
                    ["rx", (j,), v(3)],
                    ["rz", (j,), v(4)],
                    ["rx", (j,), v(5)],
                    ["cx", (i, j), 0.0],
                ]
                desc.append(f"2q CNOT({i},{j})@{pos}")
            else:
                q = self._pick(c[:, 0], 1, T)[0]
                block = [["rz", (q,), v(0)], ["rx", (q,), v(1)], ["rz", (q,), v(2)]]
                desc.append(f"1q {q}@{pos}")
            gates[pos:pos] = block
        return desc

    # ------------------------------------------------------------ rule 6 (qvans unitary_killer)
    def _kill(self, ctx, gates, E_ref):
        fired = []
        w = 2 / self.a
        while True:
            best = None
            for k, g in enumerate(gates):
                if g[0] == "cx":
                    continue
                trial = gates[:k] + gates[k + 1 :]
                if not any(t[0] != "cx" for t in trial):
                    continue
                E = self._energy(ctx, trial)
                ctx.budget.charge("expectation", 1)
                ok = E <= E_ref or self.rng.random() < np.exp(-abs(E - E_ref) / max(abs(E_ref), 1e-12) * w)
                if ok and (best is None or E < best[0]):
                    best = (E, k)
            if best is None:
                return fired
            g = gates.pop(best[1])
            fired.append(f"r6 removed {g[0]}{g[1][0]} (E {best[0]:.6f})")
            fired += simplify(gates, self.n)

    def accept(self, s, chosen, ctx):
        pr = ctx.problem
        E_best = self.best[0]
        T = 1.0 if abs(s.E - E_best) < 0.1 * abs(E_best) else 10.0  # relative change, also for E_best = 0
        new = [list(g) for g in self.gates]
        desc = self._insert(new, T)
        fired = simplify(new, self.n)
        s2 = self._build(pr, new)
        if self.p["disturb"] and self.rng.random() < self.p["disturb"]:
            size = min(1.0, abs(self.rng.normal(scale=0.5)))
            s2.params = s2.params + size * 4 * np.pi * self.rng.standard_normal(len(s2.params))
        ctx.optimize(s2)
        self._read(s2, new)
        E_ms = s2.E
        acc = E_ms - E_best < self.a * abs(E_best) and len(new) <= self.p["max_gates"]
        info = f"inserted {', '.join(desc)}; rules: {fired or 'none'}; E {s.E:.6f} -> {E_ms:.6f} (best {E_best:.6f})"
        if acc:
            fired6 = self._kill(ctx, new, E_ms)
            s3 = self._build(pr, new, ctx)
            s3.step, s3.history = s.step, s.history
            s3.info["opt"] = s2.info.get("opt")
            self.gates = new
            if s3.E < E_best - 1e-12:
                self.best = (s3.E, [list(g) for g in new])
                self.a *= self.p["accept_decay"]
                self.no_improve = 0
            else:
                self.no_improve += 1
            s3.info["extra"] = {
                "vans": info + f" ACCEPT; rule 6: {fired6 or 'none'}; gates {len(new)}; "
                f"E = {s3.E:.6f}; a = {self.a:.4g}"
            }
            out = s3
        else:
            self.no_improve += 1
            s.info["extra"] = {"vans": info + " reject"}
            s.info["opt"] = s2.info.get("opt")
            out = s
        if self.no_improve >= self.p["wait"]:
            self.gates = [list(g) for g in self.best[1]]
            b = self._build(pr, ctx=ctx)
            b.step, b.history = out.step, out.history
            b.info = out.info
            b.info["extra"] = {"vans": b.info.get("extra", {}).get("vans", "") + " | back to the best circuit"}
            self.no_improve = 0
            out = b
        return out


def _next_on(gates, k, q, axis):
    """Index of the next gate after k that touches qubit q, skipping CNOTs that commute with a rotation `axis` on q
    (RZ on the control, RX on the target). None if the next touching gate does not commute and is not a rotation."""
    for k2 in range(k + 1, len(gates)):
        h = gates[k2]
        if q not in h[1]:
            continue
        if h[0] == "cx" and ((axis == "rz" and h[1][0] == q) or (axis == "rx" and h[1][1] == q)):
            continue
        return k2
    return None


def simplify(gates, n):
    """Rules r1-r5 (see the module docstring) in place until nothing changes. Returns the list of fired rules."""
    fired = []
    changed = True
    while changed:
        changed = False
        fresh = set(range(n))
        for k, g in enumerate(gates):  # r1, r3
            if g[0] == "cx" and g[1][0] in fresh:
                gates.pop(k)
                fired.append("r1 CNOT on |0> control")
                changed = True
                break
            if g[0] == "rz" and g[1][0] in fresh:
                gates.pop(k)
                fired.append("r3 RZ on |0>")
                changed = True
                break
            for w in g[1]:
                fresh.discard(w)
        if changed:
            continue
        for k, g in enumerate(gates):  # r2
            if g[0] != "cx":
                continue
            for k2 in range(k + 1, len(gates)):
                h = gates[k2]
                if set(h[1]) & set(g[1]):
                    if h[0] == "cx" and tuple(h[1]) == tuple(g[1]):
                        gates.pop(k2)
                        gates.pop(k)
                        fired.append("r2 CNOT pair cancels")
                        changed = True
                    break
            if changed:
                break
        if changed:
            continue
        for k, g in enumerate(gates):  # r4 (also across commuting CNOTs)
            if g[0] not in ("rx", "rz"):
                continue
            k2 = _next_on(gates, k, g[1][0], g[0])
            if k2 is not None and gates[k2][0] == g[0] and gates[k2][1] == g[1]:
                gates[k2][2] += g[2]
                gates.pop(k)
                fired.append("r4 merge rotations")
                changed = True
                break
        if changed:
            continue
        for k, g in enumerate(gates):  # r5: runs of >= 4 rotations on one qubit -> RZ RX RZ
            if g[0] not in ("rx", "rz"):
                continue
            q = g[1][0]
            run = [k]
            for k2 in range(k + 1, len(gates)):
                h = gates[k2]
                if q not in h[1]:
                    continue
                if h[0] in ("rx", "rz"):
                    run.append(k2)
                    continue
                break
            if len(run) >= 4:
                U = np.eye(2, dtype=complex)
                for i in run:
                    U = _rot(gates[i][0], gates[i][2]) @ U
                c, b, a = zxz_angles(U)
                for i in reversed(run):
                    gates.pop(i)
                gates[k:k] = [["rz", (q,), c], ["rx", (q,), b], ["rz", (q,), a]]
                fired.append(f"r5 compile {len(run)} rotations on {q}")
                changed = True
                break
    return fired
