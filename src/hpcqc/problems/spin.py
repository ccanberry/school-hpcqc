"""Spin models (VQE-style problems, no cost layer).

TFIM:        H = -sum_{i} Z_i Z_{i+1} - h sum_i X_i   (open chain; preset tfim4: n=4, h=0.5)
Heisenberg:  H = sum_i (X_i X_{i+1} + Y_i Y_{i+1} + delta Z_i Z_{i+1})   (open chain; presets heis6/heis8: delta=1.5)
Ground energies by sparse diagonalisation. Start state: |0...0> (TFIM) or Neel |0101...> (Heisenberg, because
|0...0> is an eigenstate of the XXZ chain and every ADAPT gradient vanishes there).
"""

from __future__ import annotations

from functools import partial

import numpy as np
import scipy.sparse.linalg as spla

from hpcqc.core.conventions import wire_bit
from hpcqc.core.generators import PauliSum, pauli_masks
from hpcqc.problems import pools as P
from hpcqc.problems.base import Problem, register


def ground_energy(H):
    if H.d <= 64:
        return float(np.linalg.eigvalsh(H.dense()).min())
    return float(spla.eigsh(H.sparse(), k=1, which="SA")[0][0])


def basis_state(n, bits):
    psi = np.zeros(1 << n, dtype=complex)
    b = 0
    for q, v in enumerate(bits):
        if v:
            b |= wire_bit(q, n)
    psi[b] = 1
    return psi


def _problem(name, H, n, start, tags, meta, periodic=False):
    if start == "zero":
        psi0 = basis_state(n, [0] * n)
    elif start == "neel":
        psi0 = basis_state(n, [q % 2 for q in range(n)])
    elif start == "plus":
        psi0 = np.full(1 << n, 2 ** (-n / 2), dtype=complex)
    else:
        raise ValueError(start)
    E0 = ground_energy(H)
    return Problem(
        name=name,
        kind="qubit",
        d=1 << n,
        n=n,
        H=H,
        psi0=psi0,
        mixer=P.sum_x(n),
        pools={**P.qubit_pools(n), "tiled": partial(P.tiled_chain, n, periodic)},
        default_pool="hea_pauli",
        E0=E0,
        metrics_fn=lambda psi: {},
        target_fn=lambda m: abs(m.get("err", 1)) < 1.6e-3,
        labels_fn=lambda b: format(b, f"0{n}b"),
        dla={"space": "full", "structure": name},
        tags=set(tags) | {"spin"},
        meta={**meta, "start": start},
    )


@register("tfim")
def tfim(n=4, h=0.5, start="zero", name=None, J=1.0, coupling="Z", periodic=False):
    """H = -J sum ZZ - h sum X, open chain. coupling "X": -J sum XX - h sum Z (the same model seen from the side, but
    |0...0> is then the ground state of the field); periodic: the last spin is joined to the first."""
    if coupling not in ("X", "Z"):
        raise ValueError("coupling must be X or Z")
    field = "X" if coupling == "Z" else "Z"
    bonds = [(i, (i + 1) % n) for i in range(n if periodic and n > 2 else n - 1)]
    terms = [(-float(J), *pauli_masks(f"{coupling}{a}{coupling}{b}", n)) for a, b in bonds]
    terms += [(-h, *pauli_masks(f"{field}{i}", n)) for i in range(n)]
    H = PauliSum("H", n, terms)
    plain = J == 1.0 and coupling == "Z" and not periodic
    tag = "" if plain else f"-J{J:g}h{h:g}{coupling}{'-ring' if periodic else ''}"
    meta = {"h": h} if plain else {"h": h, "J": J, "coupling": coupling, "periodic": periodic}
    return _problem(name or f"tfim{n}{tag}", H, n, start, {"tfim"}, meta, periodic)


@register("heisenberg")
def heisenberg(n=6, delta=1.5, start="neel", name=None, periodic=False, h=0.0, spread=0.0, seed=None):
    """H = sum XX + YY + delta ZZ, open chain. periodic: the last spin is joined to the first; h: + h sum Z (both as in
    the
    second example of the VAns paper, Bilkis 2023, Eq. 8). spread: every bond gets a strength drawn uniformly from
    [1 - spread, 1 + spread] with the seed (0: all bonds alike)."""
    bonds = [(i, (i + 1) % n) for i in range(n if periodic and n > 2 else n - 1)]
    J = (
        np.random.default_rng([int(seed or 0), 21]).uniform(1 - spread, 1 + spread, len(bonds))
        if spread
        else np.ones(len(bonds))
    )
    terms = []
    for (a, b), w in zip(bonds, J):
        for o, c in (("X", 1.0), ("Y", 1.0), ("Z", delta)):
            terms.append((float(w * c), *pauli_masks(f"{o}{a}{o}{b}", n)))
    terms += [(float(h), *pauli_masks(f"Z{i}", n)) for i in range(n)] if h else []
    H = PauliSum("H", n, terms)
    plain = not periodic and not h and not spread
    tag = (
        "" if plain else f"-d{delta:g}h{h:g}{'-ring' if periodic else ''}" + (f"-r{spread:g}s{seed}" if spread else "")
    )
    meta = (
        {"delta": delta}
        if plain
        else {"delta": delta, "h": h, "periodic": periodic, **({"bonds": J.tolist()} if spread else {})}
    )
    return _problem(name or f"heis{n}{tag}", H, n, start, {"heisenberg"}, meta, periodic)


@register("hubbard")
def hubbard(nx=2, ny=2, t=1.0, u=4.0, name=None, start="neel"):
    """Fermi-Hubbard via qml.spin.fermi_hubbard (FQA's home problem). Wires alternate spin up, spin down.
    E0 = the ground energy in the half-filling, S_z = 0 sector (before 2026-12-08: the full-space minimum).
    start = neel (alpha on even sites, beta on odd sites) or driver (FQA, Larsen 2023 Sec. 3.1: ground state of
    the hopping term T in the sector)."""
    import pennylane as qml

    from hpcqc.core.generators import from_pennylane
    from hpcqc.problems.molecules import driver_ground_state, sector, sector_block

    Hq = qml.spin.fermi_hubbard("square", [nx, ny], hopping=t, coulomb=u, mapping="jordan_wigner")
    Tq = qml.spin.fermi_hubbard("square", [nx, ny], hopping=t, coulomb=0.0, mapping="jordan_wigner")
    n = 2 * nx * ny
    H = from_pennylane("H", Hq, n)
    T = from_pennylane("T", Tq, n)
    nel = nx * ny
    bits = [0] * n
    for s_ in range(nx * ny):
        bits[2 * s_ + (s_ % 2)] = 1
    p = _problem(
        name or f"hubbard{nx}x{ny}" + ("d" if start == "driver" else ""),
        H,
        n,
        "zero",
        {"hubbard"},
        {"t": t, "U": u, "electrons": nel},
    )
    sec = sector(n, nel)
    p.sector = sec
    p.E0 = float(np.linalg.eigvalsh(sector_block(H, sec).toarray()).min())
    p.fqa_driver = lambda: T
    if start == "driver":
        p.psi0, gap = driver_ground_state(T, sec, 1 << n)
        p.tags = set(p.tags) | {"driver_start"}
        p.meta = {**p.meta, "start": "driver ground state (T)", "driver_gap": gap}
    else:
        p.psi0 = basis_state(n, bits)
    return p
