"""The second calculator of the audit (audit_methods.py): operators and states from names and raw data only.

Nothing here comes from hpcqc.core, hpcqc.sim or hpcqc.methods. Operators are sparse matrices made with Kronecker
products, by hand-written Jordan-Wigner, or by moving the cities of a list of tours. A gate is scipy's expm_multiply. A
slope is a difference of two energies, never a formula. So a sign, a factor 2 or a wrong order in our program shows up.
"""

from __future__ import annotations

import itertools
import re

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply

ONE = {"I": sp.identity(2, format="csr", dtype=complex), "X": sp.csr_matrix([[0, 1], [1, 0]], dtype=complex),
       "Y": sp.csr_matrix([[0, -1j], [1j, 0]]), "Z": sp.csr_matrix([[1, 0], [0, -1]], dtype=complex),
       "down": sp.csr_matrix([[0, 1], [0, 0]], dtype=complex)}  # fmt: skip  # down: takes the 1 of a qubit away
WORD = re.compile(r"([XYZ])(\d+)")


def kron(letters):
    """qubit 0 is the leftmost factor"""
    M = sp.identity(1, format="csr", dtype=complex)
    for a in letters:
        M = sp.kron(M, ONE[a], format="csr")
    return M


def word(text, n):
    """'Y0Z3' -> matrix"""
    on = {int(q): a for a, q in WORD.findall(text)}
    return kron([on.get(q, "I") for q in range(n)])


def ladder_down(q, n):
    """Jordan-Wigner: an electron leaves orbital q; the sign counts the electrons in front of it"""
    return kron(["Z"] * q + ["down"] + ["I"] * (n - q - 1))


def hop(cre, ann, n):
    """T = a+_p (a+_q) (a_s) a_r in this order"""
    T = sp.identity(1 << n, format="csr", dtype=complex)
    for q in cre:
        T = T @ ladder_down(q, n).conj().T
    for q in ann:
        T = T @ ladder_down(q, n)
    return T.tocsr()


def excitation(cre, ann, n):
    """G = i (T - T^dagger), so that exp(-i t G) = exp(t (T - T^dagger))"""
    T = hop(cre, ann, n)
    return (1j * (T - T.conj().T)).tocsr()


class Own:
    """the operators of one stored run"""

    def __init__(self, run, pr):
        self.spec, self.P, self.pr = run["problem_spec"], run["problem"], pr
        self.n, self.d, self.kind = pr.n, pr.d, self.spec["type"]
        self.words = run.get("circuit", {}).get("gens") or {}
        self.by_hand, self.taken = set(), set()  # names of operators: built here / matrix taken from the program
        self.made, self.on = {}, {}
        if self.kind == "tsp":
            self._maps()
        self.H = self.hamiltonian()

    # ---------------------------------------------------------------- the cost
    def _maps(self):
        n = self.P["cities"]
        xy = np.array(self.P["coords"], float)
        D = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
        self.D, self.cities = D / D.max() * float(self.P.get("cost_scale") or 1.0), n  # the longest road is 1
        self.tours = list(itertools.permutations(range(1, n)))
        self.where = {t: k for k, t in enumerate(self.tours)}

    def length(self, t):
        way = (0, *t, 0)
        return sum(self.D[a, b] for a, b in zip(way, way[1:]))

    def bits(self):
        b = np.arange(1 << self.n)
        return np.array([(b >> (self.n - 1 - q)) & 1 for q in range(self.n)])

    def hamiltonian(self):
        """the matrix of the energy from the raw data, without the constant that the program leaves out"""
        t, n, P = self.kind, self.n, self.P
        self.by_hand.add("H")
        if t == "maxcut":
            z = 1 - 2 * self.bits()
            return sp.diags(sum(w * z[a] * z[b] for (a, b), w in zip(P["edges"], P["weights"])).astype(complex)).tocsr()
        if t == "qubo" and self.pr.meta.get("raw"):
            raw, x = self.pr.meta["raw"], self.bits()
            v = sum(c * x[k] for k, c in enumerate(raw["linear"]))
            q = raw["quadratic"]
            for a, b, c in (q if not isinstance(q, dict) else [(*map(int, k.split(",")), c) for k, c in q.items()]):
                v = v + c * x[int(a)] * x[int(b)]
            return sp.diags((v - v.mean()).astype(complex)).tocsr()
        if t == "mis":
            return sp.diags((-self.bits().sum(0) + n / 2).astype(complex)).tocsr()
        if t == "tsp" and self.spec.get("encoding") == "feasible":
            return sp.diags(np.array([self.length(t) for t in self.tours], complex)).tocsr()
        if t == "tsp":
            m, x = self.cities - 1, self.bits()
            X = x.reshape(m, m, -1)  # city, position
            v = sum(self.D[0, u + 1] * (X[u, 0] + X[u, m - 1]) for u in range(m)).astype(float)
            for i in range(m - 1):
                for a, b in itertools.permutations(range(m), 2):
                    v = v + self.D[a + 1, b + 1] * X[a, i] * X[b, i + 1]
            lam = float(P["penalty"])
            v = v + lam * (((X.sum(0) - 1) ** 2).sum(0) + ((X.sum(1) - 1) ** 2).sum(0))
            return sp.diags((v - v.mean()).astype(complex)).tocsr()
        if t in ("tfim", "heisenberg"):
            return self._spins()
        # molecules: the Pauli terms of the program (their energies are checked against PySCF in experiment 1)
        self.by_hand.discard("H")
        self.taken.add("H")
        return self._from_masks(self.pr.H)

    def _spins(self):
        s, n = self.spec, self.n
        ring = [(q, q + 1) for q in range(n - 1)] + ([(n - 1, 0)] if s.get("periodic") else [])
        M = sp.csr_matrix((self.d, self.d), dtype=complex)
        if self.kind == "tfim":
            J, h, c = s.get("J", 1.0), s.get("h", 0.5), s.get("coupling", "Z")
            other = "X" if c == "Z" else "Z"
            for a, b in ring:
                M = M - J * word(f"{c}{a}{c}{b}", n)
            for q in range(n):
                M = M - h * word(f"{other}{q}", n)
            return M
        for (a, b), J in zip(ring, self.P.get("bonds") or [1.0] * len(ring)):
            for c, w in (("X", 1.0), ("Y", 1.0), ("Z", s.get("delta", 1.5))):
                M = M + J * w * word(f"{c}{a}{c}{b}", n)
        for q in range(n):
            M = M + s.get("h", 0.0) * word(f"Z{q}", n)
        return M

    def _from_masks(self, g):
        M = sp.csr_matrix((self.d, self.d), dtype=complex)
        for c, x, z in g.terms:
            on = [((int(x) >> (self.n - 1 - q)) & 1, (int(z) >> (self.n - 1 - q)) & 1) for q in range(self.n)]
            M = M + complex(c) * kron(["IXZY"[a + 2 * b] for a, b in on])
        return M

    # ---------------------------------------------------------------- the operators
    def op(self, g):
        if g.name not in self.made:
            self.made[g.name] = self._op(g).tocsr()
        return self.made[g.name]

    def _swap(self, change):
        rows = [self.where[tuple(change(t))] for t in self.tours]
        k = len(rows)
        return sp.csr_matrix((np.ones(k, complex), (rows, range(k))), shape=(k, k))

    def _op(self, g):
        name, n = g.name, self.n
        self.by_hand.add(name)
        tours = self.kind == "tsp" and self.spec.get("encoding") == "feasible"
        if name in ("HC", "H"):
            return self.H
        if tours:
            m = re.match(r"^([STV])\((\d+),(\d+)\)$", name)
            if m:
                k, a, b = m.group(1), int(m.group(2)), int(m.group(3))
                if k == "S":
                    return self._swap(lambda t: [b if c == a else a if c == b else c for c in t])
                if k == "T":
                    return self._swap(lambda t: [t[b - 1] if i == a - 1 else t[a - 1] if i == b - 1 else c
                                                 for i, c in enumerate(t)])  # fmt: skip
                return self._swap(lambda t: [*t[: a - 1], *t[a - 1 : b][::-1], *t[b:]])
            if name == "HM":
                every = itertools.combinations(range(1, self.cities), 2)
                return sum(self._swap(lambda t, a=a, b=b: [b if c == a else a if c == b else c for c in t])
                           for a, b in every)  # fmt: skip
        elif name in ("sumX", "sumY"):
            return sum(word(f"{name[-1]}{q}", n) for q in range(n))
        elif WORD.sub("", name) == "" and name:
            return word(name, n)
        elif self.kind == "mis" and re.match(r"^M\d+$", name):  # node v changes if no neighbour is chosen
            v, x = int(name[1:]), self.bits()
            near = [a + b - v for a, b in self.P["graph_edges"] if v in (a, b)]
            ok = np.all([x[w] == 0 for w in near], axis=0) if near else np.ones(self.d, bool)
            P = sp.diags(ok.astype(complex))
            return P @ word(f"X{v}", n) @ P
        elif self.kind == "tsp" and re.match(r"^M\(", name):  # |1100><0011| on the rectangle of two cities, two places
            u, v, i, j = map(int, re.findall(r"\d+", name))
            m = self.cities - 1
            q = lambda c, p: (c - 1) * m + p - 1  # noqa: E731
            down = lambda k: kron(["down" if r == k else "I" for r in range(n)])  # noqa: E731
            T = down(q(u, j)).conj().T @ down(q(v, i)).conj().T @ down(q(u, i)) @ down(q(v, j))
            return T + T.conj().T
        elif g.meta and "cre" in g.meta and re.match(r"^[sd]\d", name):
            return excitation(g.meta["cre"], g.meta["ann"], n)
        elif name in self.words:  # sums, written out in the run file
            return sum(float(c) * word(w, n) for c, w in (t.split(" ") for t in self.words[name].split(" + ")))
        self.by_hand.discard(name)
        self.taken.add(name)
        return sp.csr_matrix(self._from_masks(g) if g.kind == "pauli" else g.dense())

    def gate(self, g, angle, psi):
        """exp(-i angle G) psi"""
        if angle == 0:
            return psi
        return expm_multiply(-1j * angle * self.op(g), psi)

    def cnot(self, a, b, psi):
        x = psi.reshape((2,) * self.n)
        y = x.copy()
        on = [slice(None)] * self.n
        on[a] = 1
        y[tuple(on)] = np.flip(x[tuple(on)], axis=b if b < a else b - 1)
        return y.reshape(-1)

    def state(self, ops, params, psi=None):
        """the state of a list of gates of the program: (generator, number of the angle, factor, fixed angle)"""
        psi = np.array(self.pr.psi0 if psi is None else psi, complex)
        for o in ops:
            if type(o.gen).__name__ == "FixedGate":
                name, w = o.gen.name, o.gen.wires
                if name in ("cx", "cnot"):
                    psi = self.cnot(*w, psi)
                elif name == "x":
                    psi = word(f"X{w[0]}", self.n) @ psi
                elif name == "h":
                    psi = (word(f"X{w[0]}", self.n) + word(f"Z{w[0]}", self.n)) @ psi / np.sqrt(2)
                else:
                    raise ValueError(name)
            else:
                psi = self.gate(o.gen, o.scale * (params[o.param] if o.param is not None else o.angle), psi)
        return psi

    def E(self, psi, H=None):
        return float(np.vdot(psi, (self.H if H is None else H) @ psi).real)

    def slope(self, g, psi, H=None, h=3e-4):
        """how fast the energy changes if exp(-i t G) is added at t = 0: four energies, error about h^4"""
        A = g if sp.issparse(g) else self.op(g)
        e = {k: self.E(expm_multiply(-1j * k * h * A, psi), H) for k in (-2, -1, 1, 2)}
        return (8 * (e[1] - e[-1]) - (e[2] - e[-2])) / (12 * h)

    def exact_slope(self, g, psi, H=None):
        """the same from the commutator, <i [G, H]>: 14 digits, to tell equally good operators from nearly equal ones"""
        A, H = self.op(g), self.H if H is None else H
        return float((1j * (np.vdot(A @ psi, H @ psi) - np.vdot(H @ psi, A @ psi))).real)

    def touches(self, g):
        """the qubits on which an operator acts: it does not commute with some change of that qubit alone"""
        if self.kind == "tsp" and self.spec.get("encoding") == "feasible":
            k, a, b = g.name[0], *map(int, re.findall(r"\d+", g.name)[:2])
            m = self.cities - 1
            rows, cols = (range(1, m + 1), (a, b)) if k == "T" else ((a, b), range(1, m + 1))
            return {(c, p) for c in rows for p in cols}
        if g.name in self.on:
            return self.on[g.name]
        A, out = self.op(g), set()
        for q in range(self.n):
            for a in "XZ":
                W = word(f"{a}{q}", self.n)
                if abs(A @ W - W @ A).max() > 1e-12:
                    out.add(q)
                    break
        self.on[g.name] = out
        return out
