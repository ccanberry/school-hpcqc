"""Gate-level circuits of the TSP tour-encoding operators on the real one-hot register.

The tour (feasible) encoding simulates only the valid tours: an exact compression of the one-hot circuit, whose
other amplitudes stay exactly zero (tests/unit/test_tsp.py::test_T2_feasible_equals_qubit). This module gives the
circuit a quantum computer runs for every operator of that encoding, so qubit and CNOT counts refer to hardware,
not to the compressed simulation. The simulation itself is unchanged (exact operators, no noise).

Register: wire (u, i) = (u - 1)(n - 1) + (i - 1) for city u = 1..n-1 at position i = 1..n-1 (city 0 fixed),
N = (n - 1)^2 wires, plus one ancilla (wire N) for the swap mixers: N + 1 qubits. Gates: h, cx, rz, rx
(rz(t) = exp(-i t Z / 2)). All-to-all connectivity assumed (no routing): counts are for an ideal gate set.

    S(u,v), T(i,j)  products of n-1 disjoint qubit SWAPs, so involutions P (P^2 = I). Exactly
                    exp(-i b P) = W exp(-i b Z_anc) W,  W = H_anc . controlled-P . H_anc,  ancilla in |0>.
                    controlled-P = n-1 controlled-SWAPs; CSWAP = CX(b,a) . Toffoli(c,a;b) . CX(b,a) with the
                    standard 6-CNOT Toffoli: 8 CNOTs per CSWAP, 16 (n-1) per exponential.
    G(u,v,i,j)      |1100> <-> |0011> on wires (u,i),(v,j),(u,j),(v,i): 8 commuting weight-4 Pauli strings,
                    a CNOT-ladder gadget each (6 CNOTs): 48 CNOTs (efficient double-excitation circuits use fewer).
    HM              sum of all S(u,v). The simulation applies exp(-i b HM) exactly; the circuit here is ONE
                    first-order Trotter step (product of the S(u,v) exponentials), which is not the same unitary.
                    Reported with `exact=False`.
    HC (cost)       distance terms only (the tour encoding needs no penalty): x = (1 - Z)/2 gives single-Z
                    rotations and one ZZ rotation (2 CNOTs) per (ordered city pair, neighbouring positions):
                    2 (n-1)(n-2)^2 CNOTs. Exact (all terms commute).
The circuits are verified against the exact operators in tests/unit/test_tsp_circuits.py (3-5 cities).
"""

from __future__ import annotations

import itertools
import re

import numpy as np

T_ANGLE = np.pi / 4


def register(S, ancilla=True):
    """Hardware qubits of the tour encoding: (n-1)^2 one-hot wires (+1 ancilla for the swap mixers)."""
    N = S.m * S.m
    return {"qubits": N + (1 if ancilla else 0), "register": N, "ancilla": 1 if ancilla else 0}


# ----------------------------------------------------------------------------------------------- building blocks
def _toffoli(c1, c2, t):
    """Standard 6-CNOT Toffoli; T = rz(pi/4) up to a global phase."""
    T, Td = T_ANGLE, -T_ANGLE
    return [("h", (t,), None), ("cx", (c2, t), None), ("rz", (t,), Td), ("cx", (c1, t), None), ("rz", (t,), T),
            ("cx", (c2, t), None), ("rz", (t,), Td), ("cx", (c1, t), None), ("rz", (c2,), T), ("rz", (t,), T),
            ("h", (t,), None), ("cx", (c1, c2), None), ("rz", (c1,), T), ("rz", (c2,), Td),
            ("cx", (c1, c2), None)]  # fmt: skip


def _cswap(c, a, b):
    return [("cx", (b, a), None), *_toffoli(c, a, b), ("cx", (b, a), None)]


def involution_exp(pairs, beta, anc):
    """exp(-i beta P) for P = product of SWAP(a, b) over disjoint `pairs`, with an ancilla in |0> (returned to |0>)."""
    cp = [g for a, b in pairs for g in _cswap(anc, a, b)]
    return [("h", (anc,), None), *cp, ("h", (anc,), None), ("rz", (anc,), 2.0 * beta),
            ("h", (anc,), None), *cp, ("h", (anc,), None)]  # fmt: skip


def pauli_gadget(wires, paulis, angle):
    """exp(-i angle P) for the Pauli string P = paulis (letters X/Y/Z) on `wires`: basis change, CNOT ladder, rz."""
    pre, post = [], []
    for w, p in zip(wires, paulis):
        if p == "X":
            pre.append(("h", (w,), None))
            post.append(("h", (w,), None))
        elif p == "Y":
            pre.append(("rx", (w,), np.pi / 2))
            post.append(("rx", (w,), -np.pi / 2))
    ladder = [("cx", (wires[k], wires[k + 1]), None) for k in range(len(wires) - 1)]
    return pre + ladder + [("rz", (wires[-1],), 2.0 * angle)] + ladder[::-1] + post


# ----------------------------------------------------------------------------------------------- the operators
def city_pairs(S, u, v):
    return [(S.wire(u, i), S.wire(v, i)) for i in range(1, S.n)]


def pos_pairs(S, i, j):
    return [(S.wire(u, i), S.wire(u, j)) for u in S.cities]


_RECT = None


def _rect_strings():
    """Pauli strings of |1100><0011| + h.c. on 4 qubits (bits a b c d): [(coeff, 'XXYY'), ...] (8 strings)."""
    global _RECT
    if _RECT is None:
        P = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]),
             "Z": np.diag([1.0, -1.0])}  # fmt: skip
        O = np.zeros((16, 16))
        O[0b1100, 0b0011] = O[0b0011, 0b1100] = 1.0
        out = []
        for s in itertools.product("IXYZ", repeat=4):
            M = P[s[0]]
            for c in s[1:]:
                M = np.kron(M, P[c])
            c = np.trace(M.conj().T @ O).real / 16
            if abs(c) > 1e-12:
                out.append((c, "".join(s)))
        _RECT = out
    return _RECT


def rect_exp(S, u, v, i, j, beta):
    wires = (S.wire(u, i), S.wire(v, j), S.wire(u, j), S.wire(v, i))
    return [g for c, s in _rect_strings() for g in pauli_gadget(wires, s, beta * c)]


def cost_layer(S, D, gamma):
    """exp(-i gamma H_cost) on the one-hot register, H_cost = tour length (no penalty), up to a global phase."""
    from hpcqc.problems.tsp import onehot_qubo, qubo_to_ising_terms

    N = S.m * S.m
    # the terms only: a PauliSum would also build its diagonal of 2^N numbers (6 cities: 1.2 GB and most of the run
    # time; 7 cities: 2^36 numbers, impossible), which no gate needs (FINDINGS 22.1)
    terms, _ = qubo_to_ising_terms(*onehot_qubo(S, D, 0.0), N)
    gates = []
    for c, x, z in terms:
        if x or abs(c) < 1e-15:
            continue
        ws = [w for w in range(N) if z >> (N - 1 - w) & 1]
        if len(ws) == 1:
            gates.append(("rz", (ws[0],), 2.0 * gamma * c))
        elif ws:
            gates += pauli_gadget(ws, "Z" * len(ws), gamma * c)
    return gates


_NAME = re.compile(r"^([STGV])\(([\d,]+)\)$")


def operator_circuit(pr, gen, theta):
    """(gates, exact) for exp(-i theta gen) of a tour-encoding problem `pr`; gates on register(S)['qubits'] wires.
    exact=False for HM (one Trotter step of the exact exponential the simulation applies)."""
    S = pr.space
    anc = S.m * S.m
    name = getattr(gen, "name", str(gen))
    if name == "HC":
        return cost_layer(S, pr.D, theta), True
    if name == "HM":
        pairs = itertools.combinations(S.cities, 2)
        return [g for u, v in pairs for g in involution_exp(city_pairs(S, u, v), theta, anc)], False
    m = _NAME.match(name)
    if not m:
        raise ValueError(f"no circuit for tour-encoding operator {name!r}")
    k, args = m.group(1), [int(a) for a in m.group(2).split(",")]
    if k == "S":
        return involution_exp(city_pairs(S, *args), theta, anc), True
    if k == "T":
        return involution_exp(pos_pairs(S, *args), theta, anc), True
    if k == "V":  # 2-opt segment reversal = product of the disjoint position swaps T(i+q, j-q)
        i, j = args
        pairs = [p for q in range((j - i + 1) // 2) for p in pos_pairs(S, i + q, j - q)]
        return involution_exp(pairs, theta, anc), True
    return rect_exp(S, *args, theta), True


_COUNT: dict = {}


def operator_cnots(pr, gen):
    """CNOTs of the compiled operator (independent of the angle); cached per (cities, operator)."""
    key = (pr.name, pr.space.n, getattr(gen, "name", str(gen)))  # HC depends on the instance's costs
    if key not in _COUNT:
        gates, exact = operator_circuit(pr, gen, 0.1)
        _COUNT[key] = (sum(1 for g in gates if g[0] == "cx"), exact)
    return _COUNT[key]


def circuit_cnots(pr, ops):
    """Total CNOTs of a list of engine ops on the hardware register, and whether every op is compiled exactly."""
    tot, exact = 0, True
    for op in ops:
        c, e = operator_cnots(pr, op.gen)
        tot += c
        exact = exact and e
    return tot, exact


def to_qasm(pr, ops, params):
    """OpenQASM 2 of a whole tour-encoding circuit on the hardware register: state preparation is NOT included
    (the uniform superposition of tours needs its own circuit); the ops in order, with the run's angles."""
    nq = register(pr.space)["qubits"]
    head = f"// {pr.name}: one-hot register q[0..{nq - 2}] (wire (u,i) = (u-1)(n-1)+(i-1)), ancilla q[{nq - 1}]"
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{nq}];", head]
    for op in ops:
        gates, exact = operator_circuit(pr, op.gen, op.theta(params))
        lines.append(f"// {getattr(op.gen, 'name', '?')}{'' if exact else ' (one Trotter step)'}")
        for name, ws, a in gates:
            args = ",".join(f"q[{w}]" for w in ws)
            lines.append(f"{name}({float(a):.17g}) {args};" if a is not None else f"{name} {args};")
    return "\n".join(lines)
