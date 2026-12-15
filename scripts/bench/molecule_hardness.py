"""How hard is a molecule for growth from Hartree-Fock? (FINDINGS 20; the presets *_stretched, h2o, n2.)

Per geometry: qubits, sector size, correlation energy E_HF - E_FCI, the weight of the HF determinant in the exact
ground state (near 1: weakly correlated; below about 0.6: strongly correlated), and the SCF check of
problems/molecules.py (max single-excitation gradient at |HF>, Brillouin: > 1e-3 Ha = not a converged RHF).

    uv run --no-sync python scripts/bench/molecule_hardness.py            # the table of FINDINGS 20
    uv run --no-sync python scripts/bench/molecule_hardness.py H4 2.0     # one geometry
"""

import sys
import time

from _env import header

from hpcqc.problems import molecules as M

# square H4 (side r) is checked but not offered: the lowest state of the N, S_z sector has no HF weight
M.GEOM.setdefault("H4_sq", (["H"] * 4, lambda r: [[0, 0, 0], [r, 0, 0], [0, r, 0], [r, r, 0]], 1.5, None, None))

CASES = [("H4", 1.5), ("H4", 2.0), ("H4", 2.25), ("H4_sq", 1.5), ("H6", 1.5), ("H6", 1.75), ("H6", 1.9), ("H6", 2.0),
         ("LiH", 1.57), ("LiH", 2.5), ("LiH", 3.0), ("BeH2", 1.33), ("BeH2", 2.0), ("BeH2", 2.5), ("H8", 1.0),
         ("H8", 1.25), ("H2O", 0.96), ("H2O", 1.5), ("H2O", 1.75), ("H2O", 2.0), ("N2_cas", 1.1), ("N2_cas", 1.3),
         ("N2_cas", 1.6), ("N2_cas", 2.0)]  # fmt: skip


def row(name, bond):
    t = time.time()
    pr = M.molecule(name=name, bond=bond, allow_bad_scf=True)
    m = pr.meta
    g = m["brillouin_max_single_grad"]
    ok = "yes" if g <= 1e-3 else "NO"
    return (f"{name:7s} {bond:5.2f} {m['qubits']:3d} {len(pr.sector):6d} {1e3 * m['E_corr']:9.1f} "
            f"{m['HF_weight']:7.3f} {g:9.1e} {ok:>4s} {time.time() - t:6.1f}")


if __name__ == "__main__":
    header("molecule hardness")
    cases = [(sys.argv[1], float(sys.argv[2]))] if len(sys.argv) > 2 else CASES
    print("mol      bond   q  sector  E_corr/mHa  HF_w  brillouin  SCF  build/s")
    for name, bond in cases:
        try:
            print(row(name, bond), flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"{name:7s} {bond:5.2f} failed: {type(e).__name__}: {e}", flush=True)
