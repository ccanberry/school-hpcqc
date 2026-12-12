"""Freeze the thesis instances once (spec 0.3, 3.4): data/instances/<family>.json with a SHA-256 per instance.

Each entry holds the problem spec (what the YAML configs use), the data that defines the instance (graph and weights,
city coordinates, molecule geometry), the exact optimum, and a hash of that data. Rebuilding an instance from its spec
must reproduce the hash (test T16, tests/integration/test_misc.py). Never regenerate: the script refuses to overwrite an
existing file unless --check is given, which only verifies.

    python scripts/thesis/generate_instances.py           # write (first time only)
    python scripts/thesis/generate_instances.py --check   # verify every hash against a fresh build
"""

import argparse
import hashlib
import json
import os
import sys

from _env import ROOT  # noqa: F401  (puts src/ on the path)

from hpcqc.problems import make_problem

OUT = os.path.join(ROOT, "data", "instances")

# spec 3.1-3.5: test seeds (>= 2000), calibration seeds (1090-1099)
FAMILIES = {
    "maxcut": [
        {"type": "maxcut", "n": n, "graph": "3regular", "weighted": True, "seed": s}
        for n, base in ((6, 2000), (8, 2010), (10, 2020), (12, 2030))
        for s in range(base, base + 10)
    ],
    "tsp": [
        {"type": "tsp", "cities": c, "encoding": "feasible", "seed": s}
        for c, base, k in ((3, 2040, 10), (4, 2050, 10), (5, 2060, 10), (6, 2070, 10), (7, 2100, 5), (8, 2105, 5))
        for s in range(base, base + k)
    ],
    "chains": [{"type": t, "n": n, "weighted": False} for t in ("ring", "path") for n in (4, 6, 8, 10, 12)]
    + [
        {"type": t, "n": n, "weighted": True, "seed": s}
        for t in ("ring", "path")
        for n in (4, 6, 8, 10, 12)
        for s in range(2080, 2085)
    ],
    "molecules": [{"type": "molecule", "name": "H2", "bond": 0.74}]
    + [{"type": "molecule", "name": "H4", "bond": b} for b in (0.75, 1.0, 1.5, 2.0)]
    + [{"type": "molecule", "name": "LiH", "bond": b} for b in (1.2, 1.57, 2.4, 3.2)],
    "calibration": [
        {"type": "maxcut", "n": n, "graph": "3regular", "weighted": True, "seed": s}
        for n in (6, 8, 10, 12)
        for s in range(1090, 1100)
    ]
    + [
        {"type": "tsp", "cities": c, "encoding": "feasible", "seed": s}
        for c in (3, 4, 5, 6)
        for s in range(1090, 1100)
    ],
}

DATA_KEYS = {
    "maxcut": ("n", "edges", "weights", "C_max", "W"),
    "ring": ("n", "edges", "weights", "C_max", "W"),
    "path": ("n", "edges", "weights", "C_max", "W"),
    "tsp": ("cities", "coords", "L_opt", "F"),
    "molecule": ("molecule", "bond", "qubits", "electrons", "E_HF", "E_FCI"),
}


def _round(v):
    if isinstance(v, float):
        return float(f"{v:.12g}")
    if isinstance(v, (list, tuple)):
        return [_round(x) for x in v]
    return v


def record(spec):
    pr = make_problem(dict(spec))
    s = pr.summary()
    data = {k: _round(s[k]) for k in DATA_KEYS[spec["type"]] if k in s}
    blob = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    opt = s.get("C_max", s.get("L_opt", s.get("E_FCI")))
    sha = hashlib.sha256(blob).hexdigest()
    return {"spec": spec, "name": pr.name, "data": data, "optimum": _round(opt), "sha256": sha}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="verify the frozen files, write nothing")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    bad = 0
    for fam, specs in FAMILIES.items():
        path = os.path.join(OUT, f"{fam}.json")
        recs = [record(sp) for sp in specs]
        if a.check or os.path.exists(path):
            if not os.path.exists(path):
                print(f"missing {path}")
                bad += 1
                continue
            old = json.load(open(path))["instances"]
            for o, r in zip(old, recs, strict=True):
                if o["sha256"] != r["sha256"]:
                    print(f"HASH MISMATCH {fam}: {o['name']}")
                    bad += 1
            print(f"{fam}: {len(old)} instances {'checked' if not bad else 'with mismatches'}")
            continue
        json.dump({"family": fam, "note": "frozen by scripts/thesis/generate_instances.py; never regenerate",
                   "instances": recs}, open(path, "w"), indent=1)
        print(f"wrote {path}: {len(recs)} instances")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
