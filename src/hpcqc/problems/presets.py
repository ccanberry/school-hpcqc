"""Named learning problems (plan 5.1). Learning seeds are 9000+ (never pilot 1000-1089 or test >= 2000)."""

PRESETS = {
    "maxcut6": {"type": "maxcut", "n": 6, "graph": "3regular", "weighted": True, "seed": 9000, "name": "maxcut6"},
    "maxcut8": {"type": "maxcut", "n": 8, "graph": "3regular", "weighted": True, "seed": 9001, "name": "maxcut8"},
    "maxcut10": {"type": "maxcut", "n": 10, "graph": "3regular", "weighted": True, "seed": 9002, "name": "maxcut10"},
    "maxcut6u": {"type": "maxcut", "n": 6, "graph": "3regular", "weighted": False, "seed": 9000, "name": "maxcut6u"},
    # larger MaxCut (2026-12-14): 12-20 nodes = qubits; from 15 qubits device auto uses the GPU. The exact dim(DLA)
    # does not finish at these sizes (it reports a lower bound at the cap): switch it off for long runs.
    **{
        f"maxcut{n}": dict(type="maxcut", n=n, graph="3regular", weighted=True, seed=9000 + k, name=f"maxcut{n}")
        for k, n in enumerate((12, 14, 16, 18, 20), start=3)
    },
    "tsp4f": {"type": "tsp", "cities": 4, "encoding": "feasible", "seed": 9100, "name": "tsp4f"},
    "tsp5f": {"type": "tsp", "cities": 5, "encoding": "feasible", "seed": 9101, "name": "tsp5f"},
    "tsp6f": {"type": "tsp", "cities": 6, "encoding": "feasible", "seed": 9102, "name": "tsp6f"},
    # larger tour spaces (2026-12-14): (n-1)! tours, 720 / 5 040 / 40 320 / 362 880 (0.2 GB). 11-12 cities are left to
    # the A100 nodes (11: 1.6 GB with the city pool; 12: about 20 GB, refused on the laptop by problems/tsp.py)
    **{f"tsp{c}f": {"type": "tsp", "cities": c, "encoding": "feasible", "seed": 9096 + c, "name": f"tsp{c}f"}
       for c in (7, 8, 9, 10)},
    "tsp5p": {"type": "tsp", "cities": 5, "encoding": "onehot_penalty", "seed": 9101, "name": "tsp5p"},  # 16 qubits
    "tsp3p": {"type": "tsp", "cities": 3, "encoding": "onehot_penalty", "seed": 9100, "name": "tsp3p"},
    "tsp4p": {"type": "tsp", "cities": 4, "encoding": "onehot_penalty", "seed": 9100, "name": "tsp4p"},
    "tsp4xy": {"type": "tsp", "cities": 4, "encoding": "onehot_ring_xy", "seed": 9100, "name": "tsp4xy"},
    "mis8": {"type": "mis", "n": 8, "graph": "3regular", "seed": 9000, "name": "mis8"},  # largest independent set
    "ring6": {"type": "ring", "n": 6, "weighted": False, "name": "ring6"},
    "ring8": {"type": "ring", "n": 8, "weighted": False, "name": "ring8"},
    "path6": {"type": "path", "n": 6, "weighted": False, "name": "path6"},
    "ring6w": {"type": "ring", "n": 6, "weighted": True, "seed": 9200, "name": "ring6w"},
    "tfim4": {"type": "tfim", "n": 4, "h": 0.5, "name": "tfim4"},
    "heis6": {"type": "heisenberg", "n": 6, "delta": 1.5, "name": "heis6"},
    "heis8": {"type": "heisenberg", "n": 8, "delta": 1.5, "name": "heis8"},
    "h2": {"type": "molecule", "name": "H2", "bond": 0.74},
    "h4": {"type": "molecule", "name": "H4", "bond": 1.5},
    "lih": {"type": "molecule", "name": "LiH", "bond": 1.57},
    # larger molecules (STO-3G, all orbitals active): 12, 14, 16 qubits; H8 uses the GPU under device auto.
    # H8 at 1.0 A because at 1.5 A the PennyLane SCF does not reach the HF state (see problems/molecules.py)
    "lih_full": {"type": "molecule", "name": "LiH_full", "bond": 1.57},
    "h6": {"type": "molecule", "name": "H6", "bond": 1.5},
    "beh2": {"type": "molecule", "name": "BeH2", "bond": 1.33},
    "h8": {"type": "molecule", "name": "H8", "bond": 1.0},
    # harder molecules (2026-12-14): stretched bonds = strong correlation (HF weight in the exact ground state 0.37-0.81
    # against 0.64-0.98 at the geometries above); all pass the SCF (Brillouin) check of problems/molecules.py
    "h4_stretched": {"type": "molecule", "name": "H4", "bond": 2.0},  # 8 q, HF weight 0.48
    "h6_stretched": {"type": "molecule", "name": "H6", "bond": 1.9},  # 12 q, 0.37
    "lih_stretched": {"type": "molecule", "name": "LiH", "bond": 3.0},  # 10 q (2e, 5o), 0.72
    "beh2_stretched": {"type": "molecule", "name": "BeH2", "bond": 2.5},  # 14 q, 0.54
    "h8_stretched": {"type": "molecule", "name": "H8", "bond": 1.25},  # 16 q, 0.73
    "h2o": {"type": "molecule", "name": "H2O", "bond": 0.96},  # 14 q, 0.97
    "h2o_stretched": {"type": "molecule", "name": "H2O", "bond": 1.5},  # 14 q, 0.81
    "n2": {"type": "molecule", "name": "N2_cas", "bond": 1.10},  # 12 q, CAS(6e, 6o): the triple bond, E_corr 127 mHa
    "hubbard2x2": {"type": "hubbard", "nx": 2, "ny": 2},
    # FQA starts (Larsen 2023): ground state of the driver (H1 for molecules, hopping T for Hubbard) in the sector
    "h2d": {"type": "molecule", "name": "H2", "bond": 0.74, "start": "driver", "name_override": "h2d"},
    "h4d": {"type": "molecule", "name": "H4", "bond": 1.5, "start": "driver", "name_override": "h4d"},
    "hubbard2x2d": {"type": "hubbard", "nx": 2, "ny": 2, "start": "driver"},
}
