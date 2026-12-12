"""Named learning problems (plan 5.1). Learning seeds are 9000+ (never pilot 1000-1089 or test >= 2000)."""

PRESETS = {
    "maxcut6": {"type": "maxcut", "n": 6, "graph": "3regular", "weighted": True, "seed": 9000, "name": "maxcut6"},
    "maxcut8": {"type": "maxcut", "n": 8, "graph": "3regular", "weighted": True, "seed": 9001, "name": "maxcut8"},
    "maxcut10": {"type": "maxcut", "n": 10, "graph": "3regular", "weighted": True, "seed": 9002, "name": "maxcut10"},
    "maxcut6u": {"type": "maxcut", "n": 6, "graph": "3regular", "weighted": False, "seed": 9000, "name": "maxcut6u"},
    "tsp4f": {"type": "tsp", "cities": 4, "encoding": "feasible", "seed": 9100, "name": "tsp4f"},
    "tsp5f": {"type": "tsp", "cities": 5, "encoding": "feasible", "seed": 9101, "name": "tsp5f"},
    "tsp6f": {"type": "tsp", "cities": 6, "encoding": "feasible", "seed": 9102, "name": "tsp6f"},
    "tsp3p": {"type": "tsp", "cities": 3, "encoding": "onehot_penalty", "seed": 9100, "name": "tsp3p"},
    "tsp4p": {"type": "tsp", "cities": 4, "encoding": "onehot_penalty", "seed": 9100, "name": "tsp4p"},
    "tsp4xy": {"type": "tsp", "cities": 4, "encoding": "onehot_ring_xy", "seed": 9100, "name": "tsp4xy"},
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
    "hubbard2x2": {"type": "hubbard", "nx": 2, "ny": 2},
    # FQA starts (Larsen 2023): ground state of the driver (H1 for molecules, hopping T for Hubbard) in the sector
    "h2d": {"type": "molecule", "name": "H2", "bond": 0.74, "start": "driver", "name_override": "h2d"},
    "h4d": {"type": "molecule", "name": "H4", "bond": 1.5, "start": "driver", "name_override": "h4d"},
    "hubbard2x2d": {"type": "hubbard", "nx": 2, "ny": 2, "start": "driver"},
}
