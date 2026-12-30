"""Quadratic cost of yes/no variables with equality constraints (QCBO; Rahman, Karabacak, Wisniewski 2025, FALQON-C).

    minimise F(x) = sum_i linear[i] x_i + sum_(i<j) c_ij x_i x_j,  x_i in {0, 1},
    so that  G_k(x) = a_k0 + sum_i a_ki x_i = 0  for every constraint k.
    H = F + penalty * sum_k G_k^2   (the constant is dropped and kept as `offset`)

Variable i is wire i. r = (max H - <H>) / (max H - min H), the approximation ratio of the paper; p_opt = chance of the
best valid answer, feas = chance of any valid answer. `parts` holds cost and penalty separately for FALQON-C.

Pools for AHWO-QAOA (Hao et al. 2026, Eq. 9 and 10): a Hamming Weight Operator exchanges the variables of I with
those of J, |1_I 0_J> <-> |0_I 1_J>, when both sides weigh the same in every constraint, so a valid answer stays valid.
A variable without weight gets a plain X. `hw_all` = every such exchange with up to four variables (none that contains
a smaller one); `hw_chain` = O(n) of them: neighbours of equal weight, and one exchange per weight pattern (1 + 2 = 3).
The paper builds its sparse list in an appendix that is not in the arXiv version, so this list is OUR choice.
"""

from __future__ import annotations

import itertools

import numpy as np

from hpcqc.core.conventions import wire_bit
from hpcqc.core.generators import PauliSum, PermInvolution
from hpcqc.problems import pools as P
from hpcqc.problems.base import Problem, register


def bits_table(n):
    """row b = the values x_0 ... x_(n-1) of basis state b (wire 0 = most significant bit)"""
    return (np.arange(1 << n)[:, None] >> np.arange(n - 1, -1, -1)) & 1


def ising(n, const, linear, quadratic):
    """(PauliSum terms, constant) of const + sum linear x + sum quadratic x x, with x = (1 - Z) / 2"""
    c0, z, zz = float(const), np.zeros(n), {}
    for i, a in enumerate(linear):
        c0, z[i] = c0 + a / 2, z[i] - a / 2
    for (i, j), c in quadratic.items():
        c0 += c / 4
        z[i], z[j], zz[i, j] = z[i] - c / 4, z[j] - c / 4, c / 4
    terms = [(float(v), 0, wire_bit(i, n)) for i, v in enumerate(z) if v]
    return terms + [(float(v), 0, wire_bit(i, n) | wire_bit(j, n)) for (i, j), v in zz.items() if v], c0


def squares(n, equalities):
    """sum_k (a_k0 + a_k x)^2 as (const, linear, quadratic); x^2 = x"""
    c0, lin, quad = 0.0, np.zeros(n), {}
    for row in equalities:
        a0, a = float(row[0]), np.asarray(row[1:], dtype=float)
        c0, lin = c0 + a0 * a0, lin + a * a + 2 * a0 * a
        for i in range(n):
            for j in range(i + 1, n):
                quad[i, j] = quad.get((i, j), 0.0) + 2 * a[i] * a[j]
    return c0, lin, {k: v for k, v in quad.items() if v}


def exchanges(n, equalities, sparse):
    """[(I, J), ...]: groups of variables that weigh the same in every constraint (see the top of the file)"""
    A = np.array([row[1:] for row in equalities], dtype=float).reshape(-1, n)
    w = [tuple(A[:, i]) for i in range(n)]
    order, out, seen = sorted(range(n), key=lambda i: (w[i], i)), [], set()
    for size in (1, 2, 3, 4):
        for vs in itertools.combinations(order, size):
            for cut in range(size // 2 + 1):
                for I in itertools.combinations(vs, cut):  # noqa: E741
                    J = tuple(v for v in vs if v not in I)
                    if not np.allclose(A[:, list(I)].sum(1), A[:, list(J)].sum(1)):
                        continue
                    if cut == size - cut and vs[0] in J:
                        continue  # the same exchange, written the other way round
                    if any(({*a} <= {*I} and {*b} <= {*J}) or ({*a} <= {*J} and {*b} <= {*I}) for a, b in out):
                        continue  # made of a smaller exchange
                    if sparse and size == 2 and order.index(J[0]) - order.index(I[0]) != 1:
                        continue
                    pattern = tuple(sorted((tuple(sorted(w[i] for i in I)), tuple(sorted(w[i] for i in J)))))
                    if sparse and size > 2 and pattern in seen:
                        continue
                    seen.add(pattern)
                    out.append((I, J))
    return out


def exchange_operator(n, I, J):  # noqa: E741
    """|1_I 0_J> <-> |0_I 1_J>; X for a single variable without weight"""
    on, off = sum(wire_bit(i, n) for i in I), sum(wire_bit(j, n) for j in J)
    b = np.arange(1 << n)
    src, dst = ((b & on) == on) & ((b & off) == 0), ((b & off) == off) & ((b & on) == 0)
    perm = np.where(src | dst, b ^ (on | off), b)
    g = PermInvolution(f"M({'.'.join(map(str, I))}|{'.'.join(map(str, J))})", perm, src | dst, meta={"type": "hw"})
    g.n = n
    return g


def smallest_penalty(F, W):
    """The smallest whole number with which no invalid answer is as good as the best valid one (3 in the paper)."""
    bad = W > 0
    return float(max(1, np.floor(np.max((F[~bad].min() - F[bad]) / W[bad])) + 1)) if bad.any() else 1.0


def draw(n, seed):
    """A random problem with one constraint: whole numbers, cost -5 ... 5 per variable and -3 ... 3 per pair, constraint
    weights 1 ... 3, and a right-hand side that a random answer fulfils (so a valid answer always exists)."""
    rng = np.random.default_rng(seed)
    lin = rng.integers(-5, 6, n).tolist()
    quad = [[i, j, int(rng.integers(-3, 4))] for i in range(n) for j in range(i + 1, n)]
    a = rng.integers(1, 4, n)
    return lin, [q for q in quad if q[2]], [[-int(a @ rng.integers(0, 2, n)), *a.tolist()]]


@register("qcbo")
def qcbo(n=None, linear=None, quadratic=None, equalities=None, penalty=None, spread=None, seed=9000, target_p=0.5,
         start="plus", name=None):  # fmt: skip
    """linear: [c_0, ...]; quadratic: [[i, j, c], ...] (variables counted from 0); equalities: [[a_0, a_1, ...], ...]
    means a_0 + a_1 x_0 + a_2 x_1 + ... = 0. Without them, a random problem with `n` variables is drawn from `seed`.
    penalty: weight of the squared constraints (default: the smallest whole number that keeps the best valid answer
    lowest). spread: scale the whole problem so that max H - min H has this value (default: no scaling).
    start: plus (all answers) or valid (one valid answer, drawn with the seed), for methods with valid moves only."""
    if start not in ("plus", "valid"):
        raise ValueError("start must be plus or valid")
    if linear is None:
        if n is None:
            raise ValueError("give `linear` (and `quadratic`, `equalities`), or `n` for a random problem")
        label = name or f"qcbo{n}-s{seed}"
        linear, quadratic, equalities = draw(int(n), seed)
    else:
        label = name or f"qcbo{len(linear)}"
    n = len(linear)
    quad = {}
    for i, j, c in quadratic or []:
        if not (0 <= i < n and 0 <= j < n and i != j):
            raise ValueError(f"quadratic term {[i, j, c]}: the variables are 0 ... {n - 1}")
        quad[min(i, j), max(i, j)] = quad.get((min(i, j), max(i, j)), 0.0) + float(c)
    equalities = [[float(v) for v in row] for row in equalities or []]
    if any(len(row) != n + 1 for row in equalities):
        raise ValueError(f"every constraint needs {n + 1} numbers: the constant and one per variable")
    x = bits_table(n)
    zero = np.zeros(1 << n)
    F = x @ np.asarray(linear, dtype=float) + sum((c * x[:, i] * x[:, j] for (i, j), c in quad.items()), zero)
    W = sum(((row[0] + x @ np.asarray(row[1:])) ** 2 for row in equalities), zero)
    ok = W < 1e-9
    if not ok.any():
        raise ValueError("no answer fulfils the constraints")
    lam = smallest_penalty(F, W) if penalty is None else float(penalty)
    s = 1.0 if spread is None else float(spread) / float(np.ptp(F + lam * W))
    F, W = s * F, s * W
    L = F + lam * W
    best = ok & np.isclose(F, F[ok].min())
    near = ok & (F <= F[ok].min() + 0.01 * np.ptp(F[ok]) + 1e-12)

    w0, wl, wq = squares(n, equalities)
    cost, off_c = ising(n, 0.0, [s * float(v) for v in linear], {k: s * v for k, v in quad.items()})
    pen, off_p = ising(n, s * w0, s * wl, {k: s * v for k, v in wq.items()})
    both = {}
    for c, _, z in cost:
        both[z] = both.get(z, 0.0) + c
    for c, _, z in pen:
        both[z] = both.get(z, 0.0) + lam * c
    H = PauliSum("H", n, [(c, 0, z) for z, c in both.items() if abs(c) > 1e-14])
    offset = off_c + lam * off_p

    def metrics(psi):
        p = np.abs(psi) ** 2
        return {"feas": float(p[ok].sum()), "cost": float(p @ F), "r": float((L.max() - p @ L) / np.ptp(L)),
                "p_opt": float(p[best].sum()), "p1": float(p[near].sum())}  # fmt: skip

    psi0, pools = np.full(1 << n, (1 << n) ** -0.5, dtype=complex), P.qubit_pools(n)
    if start == "valid":
        psi0 = np.zeros(1 << n, dtype=complex)
        psi0[np.random.default_rng([int(seed), 1]).choice(np.flatnonzero(ok))] = 1
    for key, sparse in (("hw_chain", True), ("hw_all", False)):
        pools[key] = lambda sparse=sparse: [exchange_operator(n, I, J) for I, J in exchanges(n, equalities, sparse)]
    prob = Problem(
        name=label if start == "plus" else label + "-valid",
        kind="qubit",
        d=1 << n,
        n=n,
        H=H,
        psi0=psi0,
        mixer=P.sum_x(n),
        pools=pools,
        default_pool="multi_qubit",
        E0=float(L.min()) - offset,
        metrics_fn=metrics,
        target_fn=lambda m: m.get("p_opt", 0) >= target_p - 1e-6,
        labels_fn=lambda b: format(b, f"0{n}b"),
        dla={"space": "full", "structure": f"qcbo-{n}"},
        tags={"qcbo"} | ({"feasible_start"} if start == "valid" else set()),
        meta={"linear": [float(v) for v in linear], "quadratic": [[i, j, v] for (i, j), v in quad.items()],
              "equalities": equalities, "penalty": lam, "scale": s, "offset": offset,
              "best_cost": float(F[ok].min()), "start": start},
        offset=offset,
    )  # fmt: skip
    prob.parts = {"cost": PauliSum("Hcost", n, cost), "penalty": PauliSum("Hpen", n, pen), "penalty_weight": lam,
                  "offsets": (off_c, off_p)}  # fmt: skip
    return prob
