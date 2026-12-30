"""Small molecules (spec 3.5, 6.5). Port of the pilot `vqe_lib.py`.

PennyLane `qml.qchem.molecular_hamiltonian` (built-in Hartree-Fock, STO-3G, Jordan-Wigner). Wires alternate
alpha, beta; the HF state occupies the first N_e wires (wire 0 = most significant bit). Target: FCI energy in
the sector N = N_e, S_z = 0. Metrics: error (Ha), chemical accuracy flag, leak (probability outside the sector).
Hamiltonians are cached on disk (.cache/ in the folder of the program, or $HPCQC_CACHE).
"""

from __future__ import annotations

import itertools
import math
import os
import pickle
from functools import lru_cache

import numpy as np
import scipy.sparse as sp

from hpcqc import paths
from hpcqc.core.conventions import CHEM_ACC, wire_bit
from hpcqc.core.generators import Antisym, PauliSum
from hpcqc.problems import pools as P
from hpcqc.problems.base import Problem, register

_SH, _CH = math.sin(math.radians(104.5 / 2)), math.cos(math.radians(104.5 / 2))  # water: half the H-O-H angle
GEOM = {  # angstrom: symbols, coordinates(bond), active electrons, active orbitals
    "H2": (["H", "H"], lambda r: [[0, 0, 0], [0, 0, r]], 0.74, None, None),
    "H4": (["H"] * 4, lambda r: [[0, 0, r * k] for k in range(4)], 1.5, None, None),
    "LiH": (["Li", "H"], lambda r: [[0, 0, 0], [0, 0, r]], 1.57, 2, 5),
    "LiH_full": (["Li", "H"], lambda r: [[0, 0, 0], [0, 0, r]], 1.57, None, None),
    # size ladder for the wall study (scripts/bench/walls.py): hydrogen chains at the H4 spacing and linear BeH2,
    # STO-3G, all orbitals active -> 12, 14, 16 qubits
    "H6": (["H"] * 6, lambda r: [[0, 0, r * k] for k in range(6)], 1.5, None, None),
    "BeH2": (["Be", "H", "H"], lambda r: [[0, 0, 0], [0, 0, r], [0, 0, -r]], 1.33, None, None),
    # H8 at 1.0 A: at 1.5 A the PennyLane SCF does not reach the HF state (E_HF -1.19 vs lowest determinant -3.09)
    "H8": (["H"] * 8, lambda r: [[0, 0, r * k] for k in range(8)], 1.0, None, None),
    # 20 qubits (GUI builder, long runs): H10 chain at the H8 spacing; N2 near its equilibrium bond (1.098 A),
    # STO-3G, all orbitals active (14 electrons in 10 spatial orbitals)
    "H10": (["H"] * 10, lambda r: [[0, 0, r * k] for k in range(10)], 1.0, None, None),
    "N2": (["N", "N"], lambda r: [[0, 0, 0], [0, 0, r]], 1.10, None, None),
    # harder problems (2026-12-14, presets *_stretched, h2o, n2): water at the experimental angle 104.5 deg, bond = the
    # O-H length (all orbitals: 14 qubits); N2 in a CAS(6e, 6o) = the triple bond (12 qubits). Stretched N2 (>= 1.3 A)
    # is not offered: PennyLane's SCF lands in a state whose determinant has weight 0.001 in the exact ground state.
    "H2O": (["O", "H", "H"], lambda r: [[0, 0, 0], [r * _SH, r * _CH, 0], [-r * _SH, r * _CH, 0]], 0.96, None, None),
    "N2_cas": (["N", "N"], lambda r: [[0, 0, 0], [0, 0, r]], 1.10, 6, 6),
    # water from the standard start of PySCF (needs its integrals in the cache folder). At 2.4 A Hartree-Fock has
    # several solutions: this one holds 29 % of the ground state, the one with
    # the lowest energy (entry "H2O", also from PySCF) nothing
    "H2O_std": (["O", "H", "H"], lambda r: [[0, 0, 0], [r * _SH, r * _CH, 0], [-r * _SH, r * _CH, 0]], 2.4, None, None),
    # the main example of Pruned-ADAPT-VQE (Vaquero-Sabater 2025): 3-21G basis, 16 qubits. Integrals from PySCF (put
    # into the cache folder); without them this entry cannot be built
    "H4_321G": (["H"] * 4, lambda r: [[0, 0, r * k] for k in range(4)], 3.0, 4, 8),
}


def n_qubits(name: str) -> int:
    """Qubits (spin orbitals, STO-3G) of a molecule of GEOM, without building it."""
    sym, _, _, _, orbitals = GEOM[name]
    return 2 * (orbitals or sum(1 if a in ("H", "He") else 5 for a in sym))


def cache_dir():
    d = os.environ.get("HPCQC_CACHE") or str(paths.CACHE)
    os.makedirs(d, exist_ok=True)
    return d


def stored(kind: str, name: str, bond: float, folder: str | None = None) -> str:
    """File with the integrals of a molecule: in the cache, or in a folder that the problem names (`integrals`). The
    signs of the orbitals are free, so other integrals give other angles for the same energies."""
    from hpcqc import paths

    path = os.path.join(str(paths.resolve(folder)) if folder else cache_dir(), f"{kind}_{name}_{bond:.4f}.pkl")
    if folder and not os.path.exists(path):
        raise FileNotFoundError(f"no stored integrals of {name} at {bond} A in {folder} ({os.path.basename(path)})")
    return path


@lru_cache(maxsize=16)
def hamiltonian_terms(name: str, bond: float, folder: str | None = None):
    """Returns (terms [(c, x, z)], n_qubits, n_electrons, sentences of excitations as JW dicts)."""
    path = stored("mol", name, bond, folder)
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    import pennylane as qml

    sym, xyz, _, ae, ao = GEOM[name]
    mol = qml.qchem.Molecule(sym, np.array(xyz(bond), dtype=float), unit="angstrom")
    kw = {} if ae is None else dict(active_electrons=ae, active_orbitals=ao)
    H, nq = qml.qchem.molecular_hamiltonian(mol, **kw)
    nel = mol.n_electrons if ae is None else ae
    ps = qml.pauli.pauli_sentence(H)
    terms = []
    const = 0.0
    for pw, c in ps.items():
        x = z = 0
        for w, o in pw.items():
            b = wire_bit(int(w), nq)
            if o in "XY":
                x |= b
            if o in "YZ":
                z |= b
        if x == 0 and z == 0:
            const += float(np.real(c))
        else:
            terms.append((float(np.real(c)), x, z))
    singles, doubles = qml.qchem.excitations(nel, nq)
    exc = []
    for r, p in singles:
        T = qml.FermiC(p) * qml.FermiA(r)
        exc.append((f"s{r}-{p}", _jw_dict(qml.jordan_wigner(T, ps=True), nq)))
    for r, s, p, q in doubles:
        T = qml.FermiC(p) * qml.FermiC(q) * qml.FermiA(s) * qml.FermiA(r)
        exc.append((f"d{r}{s}-{p}{q}", _jw_dict(qml.jordan_wigner(T, ps=True), nq)))
    out = (terms, const, nq, nel, exc)
    with open(path, "wb") as f:
        pickle.dump(out, f)
    return out


def _jw_dict(ps, nq):
    """PauliSentence -> list of (complex c, x, z)."""
    out = []
    for pw, c in ps.items():
        x = z = 0
        for w, o in pw.items():
            b = wire_bit(int(w), nq)
            if o in "XY":
                x |= b
            if o in "YZ":
                z |= b
        out.append((complex(c), x, z))
    return out


@lru_cache(maxsize=16)
def fermionic_terms(name: str, bond: float, folder: str | None = None):
    """Second-quantised Hamiltonian as a list of (coeff, ((wire, '+'/'-'), ...)) in PennyLane's operator order
    (constant term excluded), same active space and wire order as `hamiltonian_terms`. Needed by HA-ADAPT
    (sub-Hamiltonians and excitation integrals). Cached on disk."""
    path = stored("fermi", name, bond, folder)
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    import pennylane as qml

    sym, xyz, _, ae, ao = GEOM[name]
    mol = qml.qchem.Molecule(sym, np.array(xyz(bond), dtype=float), unit="angstrom")
    kw = {}
    if ae is not None:
        core, active = qml.qchem.active_space(mol.n_electrons, mol.n_orbitals, active_electrons=ae, active_orbitals=ao)
        kw = dict(core=core, active=active)
    fs = qml.qchem.fermionic_hamiltonian(mol, **kw)()
    out = []
    for w, c in fs.items():
        ops = tuple((int(wire), t) for (pos, wire), t in sorted(dict(w).items()))
        if ops and abs(float(c)) > 1e-12:
            out.append((float(c), ops))
    with open(path, "wb") as f:
        pickle.dump(out, f)
    return out


def jw_pauli(fterms, nq, name):
    """Jordan-Wigner image of a list of fermionic terms as a PauliSum (real coefficients)."""
    import pennylane as qml

    fs = qml.fermi.FermiSentence(
        {qml.fermi.FermiWord({(k, w): t for k, (w, t) in enumerate(ops)}): c for c, ops in fterms}
    )
    ps = qml.jordan_wigner(fs, ps=True)
    terms = [(float(np.real(c)), x, z) for c, x, z in _jw_dict(ps, nq) if (x or z) and abs(c) > 1e-14]
    return PauliSum(name, nq, terms, generic=True, by_value=True)


def hf_index(nq, nel):
    return sum(1 << (nq - 1 - w) for w in range(nel))


def sector_block(H, sec):
    """<a|H|b> for a, b in the sector, built term by term on the sector only (K x |sector| entries; the full
    H.sparse() needs K x 2^n, about 4 GB for H8 at 16 qubits)."""
    sec = np.asarray(sec, dtype=np.int64)
    pos = np.full(H.d, -1, dtype=np.int64)
    pos[sec] = np.arange(len(sec))
    n = len(sec)
    b = sec.astype(np.uint64)
    M = sp.csr_matrix((n, n), dtype=complex)
    rows, cols, vals, held = [], [], [], 0
    for k, (c, x, z) in enumerate(H.terms):
        j = (b ^ np.uint64(x)).astype(np.int64)  # P|b> = phase |b ^ x>
        keep = pos[j] >= 0
        ph = (1j) ** (int(x & z).bit_count() % 4)
        sgn = 1 - 2 * (np.bitwise_count(b & np.uint64(z)).astype(np.int64) & 1)
        rows.append(pos[j[keep]])
        cols.append(np.flatnonzero(keep))
        vals.append(c * ph * sgn[keep])
        held += len(rows[-1])
        # add up in chunks: many terms land on the same entry, so the summed matrix is far smaller than the pieces
        # (H10, 20 qubits: 7150 terms x 63504 states would need 14.5 GB at once)
        if held > 2e7 or k == len(H.terms) - 1:
            M = M + sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
            rows, cols, vals, held = [], [], [], 0
    return M


def sector(nq, nel):
    """Basis indices with N = nel, S_z = 0 (wires alternate alpha, beta)."""
    b = np.arange(2**nq, dtype=np.uint64)
    even = sum(1 << (nq - 1 - w) for w in range(0, nq, 2))  # wires 0, 2, 4, ... (alpha)
    na = np.bitwise_count(b & np.uint64(even)).astype(np.int64)
    nb = np.bitwise_count(b & np.uint64(((1 << nq) - 1) ^ even)).astype(np.int64)
    return np.flatnonzero((na + nb == nel) & (na == nb))


def _sentence_matrix(terms, nq):
    d = 1 << nq
    b = np.arange(d, dtype=np.uint64)
    M = sp.csr_matrix((d, d), dtype=complex)
    rows, cols, vals = [], [], []
    for c, x, z in terms:
        ny = (int(x) & int(z)).bit_count() % 4
        sign = 1 - 2 * (np.bitwise_count(b & np.uint64(z)).astype(np.int64) % 2)
        rows.append((b ^ np.uint64(x)).astype(np.int64))
        cols.append(b.astype(np.int64))
        vals.append(c * (1j) ** ny * sign)
    M = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(d, d))
    return M


def fermionic_pool(nq, exc, nel=None):
    """A = T - T^dagger for every spin-conserving excitation; entries 0, +-1 (spec 6.5).
    meta["cre"], meta["ann"]: the creation and annihilation wires of T = a^+_p (a^+_q) (a_s) a_r in that order."""
    idx = [None] * len(exc)
    if nel is not None:
        import pennylane as qml

        singles, doubles = qml.qchem.excitations(nel, nq)
        idx = [([p], [r]) for r, p in singles] + [([p, q], [s_, r]) for r, s_, p, q in doubles]
        assert len(idx) == len(exc)
    out = []
    for (name, terms), ij in zip(exc, idx):
        T = _sentence_matrix(terms, nq).real
        A = (T - T.T).tocsr()
        A.data = np.rint(A.data)
        A.eliminate_zeros()
        supp = sorted({w for _, x, z in terms for w in range(nq) if (x | z) & wire_bit(w, nq)})
        meta = {"type": "single" if name[0] == "s" else "double"}
        if ij is not None:
            meta.update(cre=ij[0], ann=ij[1])
        g = Antisym(name, A, n=nq, meta=meta, support=supp)
        out.append(g)
    return out


def fermionic_gen_pool(nq):
    """Grimsley et al. 2019 pool ("all unique spin-complemented one- and two-body operators", generalized:
    p, q, r, s over all orbitals, not only occupied -> virtual): for every spin-conserving excitation
    T = a^+_p (a^+_q) (a_s) a_r and its spin complement T' (alpha <-> beta on every index), one generator
    A = (T - T^dag) + (T' - T'^dag) with a single parameter (A alone if T' = T up to sign)."""
    import pennylane as qml

    flip = lambda w: w ^ 1  # noqa: E731  (wires alternate alpha, beta)
    seen, out = set(), []

    def mat(cre, ann):
        T = None
        for w in cre:
            T = qml.FermiC(w) if T is None else T * qml.FermiC(w)
        for w in ann:
            T = T * qml.FermiA(w)
        M = _sentence_matrix(_jw_dict(qml.jordan_wigner(T, ps=True), nq), nq).real
        return (M - M.T).tocsr()

    exc = []
    for r, p in itertools.permutations(range(nq), 2):
        if r % 2 == p % 2:
            exc.append(((p,), (r,)))
    for r, s_ in itertools.combinations(range(nq), 2):
        for p, q in itertools.combinations(range(nq), 2):
            if {p, q} & {r, s_} or (r % 2 + s_ % 2) != (p % 2 + q % 2):
                continue
            exc.append(((p, q), (s_, r)))
    for cre, ann in exc:
        frozenset([(tuple(sorted(cre)), tuple(sorted(ann)))])
        hkey = (tuple(sorted(ann)), tuple(sorted(cre)))
        fk = (tuple(sorted(map(flip, cre))), tuple(sorted(map(flip, ann))))
        fhk = (fk[1], fk[0])
        me = (tuple(sorted(cre)), tuple(sorted(ann)))
        if me in seen or hkey in seen:
            continue
        seen.update({me, hkey, fk, fhk})
        A = mat(cre, ann)
        if fk != me and fhk != me:
            A = (A + mat(tuple(map(flip, cre)), tuple(map(flip, ann)))).tocsr()
        A.data = np.rint(A.data)
        A.eliminate_zeros()
        if A.nnz == 0:
            continue
        supp = sorted(set(cre) | set(ann) | set(map(flip, cre)) | set(map(flip, ann)))
        name = "g" + "".join(map(str, ann)) + "-" + "".join(map(str, cre))
        out.append(Antisym(name, A, n=nq, meta={"type": "gen_single" if len(cre) == 1 else "gen_double"}, support=supp))
    return out


def fermionic_singlet_pool(nq, nel):
    """Pool of Pruned-ADAPT-VQE (Vaquero-Sabater 2025, Eq. S1 to S6): occupied -> virtual excitations combined to spin
    singlets, one parameter each. Written with the spin-summed excitation E_ai = a^+_a a_i (spin up) + the same (spin
    down): single E_ai / 2; double from one pair into one orbital E_ai E_ai / (2 sqrt 2); E_ai E_bi / 2; E_ai E_aj / 2;
    from i < j to a < b the two singlets (E_ai E_bj - E_aj E_bi) / (2 sqrt 6) and (E_ai E_bj + E_aj E_bi) / (2 sqrt
    2)."""
    import pennylane as qml

    def hop(a, i):
        T = None
        for s in (0, 1):
            op = qml.FermiC(2 * a + s) * qml.FermiA(2 * i + s)
            M = _sentence_matrix(_jw_dict(qml.jordan_wigner(op, ps=True), nq), nq).real.tocsr()
            T = M if T is None else T + M
        return T

    occ, virt = range(nel // 2), range(nel // 2, nq // 2)
    E = {(a, i): hop(a, i) for i in occ for a in virt}
    out = []

    def add(name, T, kind):
        A = (T - T.T).tocsr()
        A.data[abs(A.data) < 1e-12] = 0
        A.eliminate_zeros()
        out.append(Antisym(name, A, n=nq, meta={"type": kind}, support=list(range(nq))))

    for i in occ:
        for a in virt:
            add(f"s{i}-{a}", E[a, i] / 2, "single")
    for i in occ:
        for a in virt:
            add(f"d{i}{i}-{a}{a}", E[a, i] @ E[a, i] / (2 * np.sqrt(2)), "double")
        for a, b in itertools.combinations(virt, 2):
            add(f"d{i}{i}-{a}{b}", E[a, i] @ E[b, i] / 2, "double")
    for i, j in itertools.combinations(occ, 2):
        for a in virt:
            add(f"d{i}{j}-{a}{a}", E[a, i] @ E[a, j] / 2, "double")
        for a, b in itertools.combinations(virt, 2):
            one, two = E[a, i] @ E[b, j], E[a, j] @ E[b, i]
            add(f"d{i}{j}-{a}{b}t", (one - two) / (2 * np.sqrt(6)), "double")
            add(f"d{i}{j}-{a}{b}s", (one + two) / (2 * np.sqrt(2)), "double")
    return out


def qubit_pool(nq, exc):
    """Tang et al. 2021: distinct Pauli strings of the JW excitations with Z factors removed, odd number of Y.
    Generator G = P (Hermitian) <=> A = iP real antisymmetric (sign of theta irrelevant)."""
    words = {}
    for _, terms in exc:
        for _c, x, z in terms:
            xz = int(x) & int(z)  # Y positions
            xo = int(x)  # X or Y positions
            zz = xz  # drop Z factors: keep z only where Y
            if bin(xz).count("1") % 2 == 1:
                words.setdefault((xo, zz), None)
    out = []
    from hpcqc.core.generators import pauli_name

    for x, z in words:
        out.append(PauliSum(pauli_name(x, z, nq), nq, [(1.0, x, z)], meta={"type": "qubit"}))
    return out


def _qe(nq, create, annihilate, name, meta=None):
    """Qubit excitation (Yordanov 2021): A = Q^dag_create.. Q_annihilate.. - h.c. on basis states, entries +-1,
    without the JW parity signs. Real antisymmetric; A^3 = -A."""
    d = 1 << nq
    b = np.arange(d, dtype=np.int64)
    on = sum(wire_bit(w, nq) for w in annihilate)
    off = sum(wire_bit(w, nq) for w in create)
    src = ((b & on) == on) & ((b & off) == 0)
    dst = b[src] ^ (on | off)
    rows = np.concatenate([dst, b[src]])
    cols = np.concatenate([b[src], dst])
    vals = np.concatenate([np.ones(src.sum()), -np.ones(src.sum())])
    A = sp.csr_matrix((vals, (rows, cols)), shape=(d, d))
    return Antisym(name, A, n=nq, support=sorted(list(create) + list(annihilate)), meta=dict(meta or {}, type="qeb"))


def _spin(w):
    return 1 if w % 2 == 0 else -1  # wires alternate alpha, beta


def qeb_pool(nq, nel):
    """QEB pool restricted to occupied -> virtual, spin-conserving excitations (spec 6.5 scope, as for `fermionic`)."""
    import pennylane as qml

    singles, doubles = qml.qchem.excitations(nel, nq)
    out = [_qe(nq, [p], [r], f"q{r}-{p}") for r, p in singles]
    out += [_qe(nq, [p, q], [r, s], f"q{r}{s}-{p}{q}") for r, s, p, q in doubles]
    return out


def qe_doubles_of(nq, quad, sz_only=True):
    """The distinct double QEs on a set of 4 orbitals: pairings ab -> cd (3 of them), optionally only those that
    conserve S_z. Up to sign each pairing is one operator (Ramoa 2024 Sec. II B 1)."""
    a, b, c, d = quad
    out = []
    for (x, y), (u, v) in (((a, b), (c, d)), ((a, c), (b, d)), ((a, d), (b, c))):
        if sz_only and _spin(x) + _spin(y) != _spin(u) + _spin(v):
            continue
        out.append(_qe(nq, [u, v], [x, y], f"q{x}{y}-{u}{v}", meta={"quad": tuple(quad)}))
    return out


def qeb_all_pool(nq, nel=None):
    """QEB-ADAPT pool of the paper (Yordanov 2021 Sec. III, step 2): all unique single and double qubit
    excitations over all orbitals, size C(N,2) + 3 C(N,4) (238 for H4). The ones that change S_z have zero
    gradient on S_z-symmetric states but are kept, as in the paper."""
    out = [_qe(nq, [q], [p], f"q{p}-{q}") for p, q in itertools.combinations(range(nq), 2)]
    for quad in itertools.combinations(range(nq), 4):
        out += qe_doubles_of(nq, quad, sz_only=False)
    return out


def qeb_sz_pool(nq):
    """TETRIS-ADAPT pool (Anastasiou 2024, Sec. II D): single and double qubit excitations over all orbitals, "all
    combinations of indices such that no spin flips are allowed"."""
    out = [_qe(nq, [q], [p], f"q{p}-{q}") for p, q in itertools.combinations(range(nq), 2) if _spin(p) == _spin(q)]
    for quad in itertools.combinations(range(nq), 4):
        out += qe_doubles_of(nq, quad)
    return out


def qubit_even_pool(nq):
    """Pauli strings of TETRIS-ADAPT (Anastasiou 2024, Eq. 11): X_i Y_j, one Y with three X and one X with three Y,
    "all combinations of qubit indices such that their sum is an even number"."""
    from hpcqc.core.generators import pauli_name

    out = []
    for q in itertools.chain(itertools.combinations(range(nq), 2), itertools.combinations(range(nq), 4)):
        if sum(q) % 2:
            continue
        x = sum(wire_bit(w, nq) for w in q)
        for k in range(1, len(q), 2):
            for ys in itertools.combinations(q, k):
                z = sum(wire_bit(w, nq) for w in ys)
                out.append(PauliSum(pauli_name(x, z, nq), nq, [(1.0, x, z)], meta={"type": "qubit"}))
    return out


def ceo_pools(nq, nel=None):
    """OVP-CEO pool (Ramoa et al. 2025, Sec. II B 2-3; github.com/mafaldaramoa/ceo-adapt-vqe):
    - every S_z-conserving single QE over all orbitals (single QEs "trivially belong to the OVP-CEO set");
    - for every set of 4 spin orbitals (occupied or not in the reference) with S_z-conserving double QEs:
      2 QEs (2 alpha + 2 beta)  -> T+ = QE1 + QE2 and T- = QE1 - QE2   (Eq. 23, 24)
      3 QEs (4 of the same spin) -> the 6 sums and differences of pairs  (Sec. II B 3)
    Each CEO carries its constituent QEs in meta["qes"] (all S_z-conserving QEs on the same orbitals), which the
    default CEO-ADAPT-VQE* uses to append the MVP-CEO (one parameter per QE with nonzero gradient).
    Fixed 2026-12-08: the old version built CEOs from occupied->virtual QEs only; each 4-orbital set then had one
    QE, so no CEO was ever formed and the singles were dropped (FINDINGS 3.6)."""
    out = []
    for p, q in itertools.combinations(range(nq), 2):
        if _spin(p) == _spin(q):
            g = _qe(nq, [q], [p], f"q{p}-{q}")
            g.meta["qes"] = [g]
            out.append(g)
    for quad in itertools.combinations(range(nq), 4):
        qes = qe_doubles_of(nq, quad)
        if len(qes) < 2:
            for g in qes:
                g.meta["qes"] = [g]
            out.extend(qes)
            continue
        for g1, g2 in itertools.combinations(qes, 2):
            for sgn, tag in ((1, "+"), (-1, "-")):
                A = (g1.A + sgn * g2.A).tocsr()
                out.append(
                    Antisym(
                        f"ceo{tag}({g1.name},{g2.name})", A, n=nq, support=list(quad), meta={"type": "ceo", "qes": qes}
                    )
                )
    return out


def driver_ground_state(Hd, sec, d):
    """Lowest eigenvector of a driver restricted to a sector, embedded in the full space; also the gap to the
    next level (0 = degenerate: the start state is then one vector of the degenerate ground space)."""
    M = sector_block(Hd, sec).toarray()
    w, V = np.linalg.eigh(M)
    psi = np.zeros(d, dtype=complex)
    psi[sec] = V[:, 0]
    return psi, float(w[1] - w[0]) if len(w) > 1 else float("inf")


@register("molecule")
def molecule(
    name="H2",
    geometry=None,
    bond=None,
    name_override=None,
    start="hf",
    allow_bad_scf=False,
    target="energy",
    integrals=None,
    **_,
):
    """target: "energy" = chemical accuracy (1.6 mHa), as in the papers; "state" = chemical accuracy and at least 75 %
    of the exact ground state, the rule of the MaxCut runs. With long
    bonds several levels lie within 1.6 mHa (H4 at 3.0 A: 0.5, 1.0 and 1.2 mHa), so there the energy alone says little
    about the state.
    integrals: a folder with stored integrals (relative to the repository) instead of the cache of this computer."""
    bond = GEOM[name][2] if (geometry is None and bond is None) else float(geometry if geometry is not None else bond)
    terms, const, nq, nel, exc = hamiltonian_terms(name, bond, integrals)
    H = PauliSum("H", nq, terms, generic=True, by_value=True)  # real integrals: value-keyed generic DLA weights
    sec = sector(nq, nel)
    Hs = sector_block(H, sec)
    if len(sec) <= 4000:
        from scipy.linalg import eigh

        w, v = eigh(Hs.toarray(), subset_by_index=[0, 0])
    else:  # large sectors (H8: 4900 states with fixed N, S_z): Lanczos for the lowest eigenvalue
        from scipy.sparse.linalg import eigsh

        w, v = eigsh(Hs.tocsc(), k=1, which="SA", tol=1e-12)
    E_fci = float(w[0]) + const
    hf = hf_index(nq, nel)
    # how much of the exact ground state is the HF determinant: near 1 = weakly correlated (easy for ADAPT from HF),
    # below about 0.6 = strongly correlated (stretched bonds)
    hf_weight = float(abs(v[int(np.searchsorted(sec, hf)), 0]) ** 2)
    psi0 = np.zeros(1 << nq, dtype=complex)
    psi0[hf] = 1
    E_hf = float(H.diag[hf] if H.diag is not None else np.real(H.matvec(psi0)[hf])) + const
    in_sec = np.zeros(1 << nq, dtype=bool)
    in_sec[sec] = True

    def metrics(psi):
        pr = np.abs(psi) ** 2
        return {"leak": float(pr[~in_sec].sum()), "overlap": float(abs(np.vdot(v[:, 0], psi[sec])) ** 2)}

    pools = {
        "fermionic": lambda: fermionic_pool(nq, exc, nel),
        "fermionic_singlet": lambda: fermionic_singlet_pool(nq, nel),
        "qubit": lambda: qubit_pool(nq, exc),
        "qeb": lambda: qeb_pool(nq, nel),
        "qeb_all": lambda: qeb_all_pool(nq),
        "qeb_sz": lambda: qeb_sz_pool(nq),
        "qubit_even": lambda: qubit_even_pool(nq),
        "fermionic_gen": lambda: fermionic_gen_pool(nq),
        "qubit_minimal": lambda: P.qubit_minimal(nq),
        "ceo_ovp": lambda: ceo_pools(nq),
        "hea_pauli": lambda: P.hea_pauli(nq),
        "exchange": lambda: P.exchange(nq),
    }
    prob = Problem(
        name=name_override
        or {"H2": "h2", "H4": "h4", "LiH": "lih"}.get(name, name.lower())
        + ("" if bond == GEOM[name][2] else f"-{bond:g}"),
        kind="molecule",
        d=1 << nq,
        n=nq,
        H=H,
        psi0=psi0,
        mixer=None,
        pools=pools,
        default_pool="fermionic",
        E0=E_fci - const,
        metrics_fn=metrics,
        target_fn=lambda m: (
            abs(m.get("err", 1)) < CHEM_ACC and (target != "state" or m.get("overlap", 0) >= 0.75 - 1e-6)
        ),
        labels_fn=lambda b: format(b, f"0{nq}b"),
        dla={"space": "sector", "sector": sec, "hf": hf, "structure": f"mol-{name}-{bond:g}"},
        tags={"molecule", "qubit"},
        meta={
            "molecule": name,
            "bond": bond,
            "qubits": nq,
            "electrons": nel,
            "E_HF": E_hf,
            "E_FCI": E_fci,
            "E_corr": E_hf - E_fci,
            "HF_weight": hf_weight,
            "const": const,
        },
    )
    # SCF guard (Brillouin's theorem): at a converged RHF every single-excitation gradient at |HF> vanishes. PennyLane's
    # built-in SCF stalls for stretched H4 (2.5 / 3.0 A: max |g_single| = 0.23 / 0.07 Ha; 1e-9 at the thesis
    # geometries, 1.3e-5 at H4 2.0 A; FINDINGS 9.4). Then the "HF" start is not RHF and ADAPT "converges" through
    # orbital-rotation singles. Refuse such geometries unless allowed explicitly.
    Hpsi = H.matvec(psi0)
    g_single = max((abs(2 * np.imag(np.vdot(Hpsi, g.matvec(psi0))))
                    for g in fermionic_pool(nq, exc, nel) if g.name.startswith("s")), default=0.0)
    prob.meta["brillouin_max_single_grad"] = float(g_single)
    if g_single > 1e-3 and not allow_bad_scf:
        raise ValueError(f"{name} at {bond} A: the SCF did not converge to RHF (max single-excitation gradient at HF "
                         f"{g_single:.2e} Ha violates Brillouin's theorem); pass allow_bad_scf: true to use it anyway")
    prob.offset = const
    prob.sector = sec
    prob.fermionic = lambda: fermionic_terms(name, bond, integrals)
    prob.fqa_driver = lambda: jw_pauli([t for t in prob.fermionic() if len(t[1]) == 2], nq, "H1")
    if start == "driver":
        # FQA (Larsen 2023 Sec. 2.5): start in the ground state of the driver H_1 (one-body part) in the N, S_z sector
        prob.psi0, gap = driver_ground_state(prob.fqa_driver(), sec, 1 << nq)
        prob.tags = set(prob.tags) | {"driver_start"}
        prob.meta = {**prob.meta, "start": "driver ground state (H1)", "driver_gap": gap}
    elif start != "hf":
        raise ValueError(start)
    return prob
