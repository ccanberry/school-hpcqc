"""Conventions used everywhere in hpcqc (read this first).

Bit order
    Qubit / wire q is bit (n - 1 - q) of the computational-basis index: wire 0 is the most significant bit.
    This matches PennyLane (`qml.matrix(..., wire_order=range(n))`) and the pilot (`vqe_lib.hf_index`).

Generators and gates
    Every parametrised gate is exp(-i * theta * G) with G Hermitian.
    A real antisymmetric A (fermionic excitation T - T^dagger, odd-Y Pauli string written A = iP) is stored as
    G = iA, so exp(-i theta G) = exp(theta A).

Gradients
    For a generator G appended at theta = 0 after the state psi, with objective <H>:
        d<H>/dtheta = 2 * Im <psi| H G |psi>.
    The FALQON feedback signal A_k = <i[H_d, H_p]> = 2 Im <psi|H_p H_d|psi> is the same function with (H_p, H_d).

Pauli strings
    A string is a pair of integer masks (x, z) over the n bits (bit n-1-q for wire q).
    The Hermitian Pauli string is P(x, z) = i^{|x & z|} X^x Z^z, so a Y on wire q has both bits set.
    (X^x Z^z psi)[b] = (-1)^{|(b ^ x) & z|} psi[b ^ x].
    Product: P1 P2 = i^e P(x1^x2, z1^z2), e = |x1&z1| + |x2&z2| - |x3&z3| + 2|z1&x2|  (mod 4).

Operator names
    Pauli: X0, Y1Z2, X0X1; sums: sumX, sumY; TSP feasible: S(u,v), T(i,j), G(u,v,i,j), HM;
    molecules: s{r}-{p}, d{r}{s}-{p}{q}; QAOA cost: HC.

Units
    complex128 states, float energies. Molecules in Hartree; chemical accuracy 1.6 mHa.

Finite field for exact Lie algebras
    p = 16 777 213 (prime, p = 1 mod 4), iota = 4 392 518 with iota^2 = -1 (mod p).
"""
import numpy as np

DTYPE = np.complex128
CHEM_ACC = 1.6e-3          # Hartree
P_DEFAULT = 16_777_213
IOTA_DEFAULT = 4_392_518
P_SECOND = 16_777_153      # second prime = 1 mod 4 for cross-checks (spec T4); iota computed at import

SEEDS = {
    "learn": (9000, 9999),
    "calib": (1090, 1099),
    "pilot": (1000, 1089),
    "test": (2000, 2999),
}


def wire_bit(q: int, n: int) -> int:
    """Bit mask of wire q in an n-qubit basis index (wire 0 = most significant bit)."""
    return 1 << (n - 1 - q)


def popcount(a):
    """Popcount for python ints or numpy integer arrays."""
    if isinstance(a, (int, np.integer)):
        return int(a).bit_count()
    return np.bitwise_count(np.asarray(a, dtype=np.uint64)).astype(np.int64)


def basis_label(b: int, n: int) -> str:
    return format(b, f"0{n}b")


def seed_policy_ok(seed: int, policy: str) -> bool:
    lo, hi = SEEDS[policy]
    return lo <= seed <= hi
