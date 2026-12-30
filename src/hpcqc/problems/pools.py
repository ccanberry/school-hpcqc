"""Operator pools and fixed mixers for qubit problems (spec section 6; plan 4.2).

Each pool is a list of Generator objects (exp(-i beta G) gates). Problem modules attach the pools that make
sense for them (`Problem.pools`). TSP feasible pools live in problems/tsp.py, molecular pools in
problems/molecules.py.
"""

from __future__ import annotations

import itertools
from functools import partial

from hpcqc.core.conventions import wire_bit
from hpcqc.core.generators import PauliSum, pauli_masks, pauli_name


def single(n, spec, coeff=1.0, name=None):
    x, z = pauli_masks(spec, n)
    return PauliSum(name or pauli_name(x, z, n), n, [(coeff, x, z)])


def sum_x(n):
    return PauliSum("sumX", n, [(1.0, wire_bit(q, n), 0) for q in range(n)])


def sum_y(n):
    return PauliSum("sumY", n, [(1.0, wire_bit(q, n), wire_bit(q, n)) for q in range(n)])


def x_single(n):
    """P_X = {X_i} (spec 6.4)."""
    return [single(n, f"X{q}") for q in range(n)]


def x_plus(n):
    """P_X+ = {X_i} U {sum X} (spec 6.4)."""
    return x_single(n) + [sum_x(n)]


def zhu_single(n):
    """Zhu et al. 2022 Sec. II B single-qubit pool P_single = U_i {X_i, Y_i} U {sum Y} U {sum X}. Y_i and sum Y
    anticommute with F = X^(x)n and have zero gradient on Z2-symmetric states (App. A); kept as in the paper."""
    return [single(n, f"X{q}") for q in range(n)] + [single(n, f"Y{q}") for q in range(n)] + [sum_y(n), sum_x(n)]


def multi_qubit(n):
    """Zhu et al. 2022 ADAPT-QAOA pool: {X_i, Y_i} U {sumX, sumY} U {B_i C_j : B,C in XYZ, i<j}.
    Size 2n + 2 + 9 n(n-1)/2 (spec 6.1)."""
    out = [single(n, f"X{q}") for q in range(n)] + [single(n, f"Y{q}") for q in range(n)]
    out += [sum_x(n), sum_y(n)]
    for i, j in itertools.combinations(range(n), 2):
        for B in "XYZ":
            for C in "XYZ":
                out.append(single(n, f"{B}{i}{C}{j}"))
    return out


def multi_qubit_no_sum_y(n):
    """The list of Zhu 2022 without the sum of all Y. Only to explain a result (idea 20), not a published pool."""
    return [g for g in multi_qubit(n) if g.name != "sumY"]


def multi_qubit_no_zz(n):
    """The list of Zhu 2022 as Ugale 2026 (Q3SAT-GPT, ADAPT.jl) uses it: without the sum of all Y and without the
    strings Z_i Z_j, which do nothing to a cost made of Z. Same order as in the first test of 22 December 2026."""
    out = [single(n, f"{B}{q}") for B in "XY" for q in range(n)] + [sum_x(n)]
    for i, j in itertools.combinations(range(n), 2):
        for B, C in (("X", "X"), ("Y", "Y"), ("Y", "Z"), ("Z", "Y"), ("X", "Y"), ("Y", "X"), ("X", "Z"), ("Z", "X")):
            out.append(single(n, f"{B}{i}{C}{j}"))
    return out


def multi_qubit_z2(n):
    """Zhu et al. 2022 Sec. II B as used in the paper: P_multi restricted to the strings that commute with
    F = X^{(x)n} (even number of Y and Z): {X_i} U {sumX} U {X_iX_j, Y_iY_j, Z_iZ_j, Y_iZ_j, Z_iY_j}. The removed
    strings have zero gradient on Z2-symmetric states (App. A), so the selection is unchanged and the selection
    cost is ~2x smaller than with the spec pool `multi_qubit`."""
    out = [single(n, f"X{q}") for q in range(n)] + [sum_x(n)]
    for i, j in itertools.combinations(range(n), 2):
        for B, C in (("X", "X"), ("Y", "Y"), ("Z", "Z"), ("Y", "Z"), ("Z", "Y")):
            out.append(single(n, f"{B}{i}{C}{j}"))
    return out


def qubit_minimal(n):
    """Tang et al. 2021 minimal complete pool {G_j}_n (App. C), size 2n - 2: Z_{k+1} Y_k on neighbouring qubits
    (k = 0..n-2) and Y_k on every qubit except the first (k = 1..n-1). Generators are the Hermitian strings P
    (the paper writes the antisymmetric iP)."""
    out = [single(n, f"Z{k + 1}Y{k}") for k in range(n - 1)]
    out += [single(n, f"Y{k}") for k in range(1, n)]
    return out


def hea_pauli(n):
    """The seminar `build_pauli_pool` (core/adapt_vqe.py): Y_i, Z_iY_j, Y_iZ_j, X_iY_j, Y_iX_j (i<j)."""
    out = [single(n, f"Y{q}") for q in range(n)]
    for i, j in itertools.combinations(range(n), 2):
        for spec in (f"Z{i}Y{j}", f"Y{i}Z{j}", f"X{i}Y{j}", f"Y{i}X{j}"):
            out.append(single(n, spec))
    return out


def exchange(n):
    """The seminar pool that was called "CEO" in core/adapt_vqe.py (renamed: it is a qubit *exchange* pool):
    (X_iY_j - Y_iX_j)/2 and (X_iX_j + Y_iY_j)/2 on every pair. The real CEO pool is `ceo_ovp` (molecules)."""
    out = []
    for i, j in itertools.combinations(range(n), 2):
        a = pauli_masks(f"X{i}Y{j}", n)
        b = pauli_masks(f"Y{i}X{j}", n)
        out.append(PauliSum(f"XY-YX({i},{j})", n, [(0.5, *a), (-0.5, *b)]))
        a = pauli_masks(f"X{i}X{j}", n)
        b = pauli_masks(f"Y{i}Y{j}", n)
        out.append(PauliSum(f"XX+YY({i},{j})", n, [(0.5, *a), (0.5, *b)]))
    return out


def ring_xy(n, pairs):
    """XY mixer terms (XX+YY)/2 on the given qubit pairs, as one generator."""
    terms = []
    for i, j in pairs:
        terms.append((0.5, *pauli_masks(f"X{i}X{j}", n)))
        terms.append((0.5, *pauli_masks(f"Y{i}Y{j}", n)))
    return PauliSum("ringXY", n, terms)


def tiled_chain(n, periodic=False):
    """Van Dyke 2024 (2206.14215), list for the XXZ chain with Jz >= 1: on every three neighbouring spins one X, one Y,
    and nothing or a Z on the third spin (IXY, IYX, XYI, YXI, XIY, YIX, ZXY,
    ZYX, XYZ, YXZ, XZY, YZX), moved along the chain; on a ring also across its end."""
    out = {}
    for i in range(n if periodic else n - 2):
        w = [(i + k) % n for k in range(3)]
        for a, b, c in ((0, 1, 2), (1, 2, 0), (0, 2, 1)):
            for p, q in (("X", "Y"), ("Y", "X")):
                for z in ("", "Z"):
                    t = sorted([(w[a], p), (w[b], q)] + ([(w[c], z)] if z else []))
                    out["".join(f"{o}{k}" for k, o in t)] = None
    return [single(n, k) for k in out]


def qubit_pools(n):
    """Pools available on every n-qubit problem."""
    return {
        "multi_qubit": partial(multi_qubit, n),
        "multi_qubit_z2": partial(multi_qubit_z2, n),
        "multi_qubit_no_sum_y": partial(multi_qubit_no_sum_y, n),
        "multi_qubit_no_zz": partial(multi_qubit_no_zz, n),
        "qubit_minimal": partial(qubit_minimal, n),
        "x_single": partial(x_single, n),
        "zhu_single": partial(zhu_single, n),
        "x_plus": partial(x_plus, n),
        "x_mixer": lambda: [sum_x(n)],
        "hea_pauli": partial(hea_pauli, n),
        "exchange": partial(exchange, n),
    }


POOL_DOC = {
    "multi_qubit": "Zhu 2022 ADAPT-QAOA pool before the F-symmetry filter (spec 6.1)",
    "multi_qubit_z2": "Zhu 2022 pool as used in the paper: strings commuting with prod X (even #Y+Z)",
    "x_single": "{X_i} (spec 6.4)",
    "zhu_single": "Zhu 2022 single-qubit pool {X_i, Y_i} U {sumX, sumY}",
    "x_plus": "{X_i} U {sumX} (spec 6.4)",
    "x_mixer": "standard mixer sumX only (fixed control)",
    "hea_pauli": "Pauli pool (Y_i, ZY, YZ, XY, YX)",
    "tiled": "Van Dyke 2024 list for spin chains: strings on three neighbouring spins with one X and one Y",
    "exchange": "qubit exchange pool: (XY-YX)/2, (XX+YY)/2 per pair",
    "fermionic": "spin-conserving singles+doubles A = T - T^dag (spec 6.5)",
    "qubit": "Tang 2021 qubit pool: JW strings, Z removed, odd #Y (spec 6.5)",
    "qubit_minimal": "Tang 2021 minimal complete pool {G_j} (App. C), size 2n-2: Z_{k+1}Y_k, Y_k (k > 0)",
    "fermionic_gen": "Grimsley 2019 pool: generalized spin-complemented singles/doubles (all orbitals), "
    "one parameter per pair",
    "qeb": "qubit excitations, occupied -> virtual, spin-conserving (spec 6.5 scope)",
    "qeb_all": "QEB-ADAPT paper pool: all single/double qubit excitations, C(N,2) + 3 C(N,4) (Yordanov 2021)",
    "ceo_ovp": "OVP coupled exchange operators over all orbitals + single QEs (Ramoa 2025); MVP via ceo_variant=mixed",
    "city": "TSP feasible city swaps S_uv (spec 6.2)",
    "pos": "TSP feasible position swaps T_ij (spec 6.2)",
    "adj": "TSP feasible adjacent position swaps T_i,i+1",
    "G_all": "TSP feasible elementary swaps G_uv,ij",
    "swap_mixer": "TSP feasible fixed swap mixer H_M",
    "two_opt": "TSP feasible 2-opt moves V_ij: reverse the tour between positions i and j (not the full reversal)",
    "hamming_weight": "rectangle exchanges, real and imaginary parts (our ahwo_adapt_qaoa variant)",
    "hw_rect": "Hao 2026 Hamming Weight Operators (Eq. 9) for the one-hot TSP: all rectangle exchanges, real part",
    "hw_chain": "hw_rect restricted to adjacent positions (sparse connected set, our analogue of Hao App. A)",
}
