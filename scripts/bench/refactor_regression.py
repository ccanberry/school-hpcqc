"""Regression check for code reorganisations: rerun method demos and compare with reference run JSONs.

For each method, the demo run (its default problem, seed 0, no DLA) is repeated in a scratch directory and compared
with the reference JSON in REF/<method>/demo_*.json: final energy within --tol and the same number of steps.
The DLA does not influence these methods' decisions, so references written with the DLA on are valid.
Used for the src/ refactor (FINDINGS P42) with REF = results/demo as written before the refactor (all files older
than commit 7e1f859).

Usage: python scripts/bench/refactor_regression.py [--ref results/demo] [--out /tmp/regress] [--tol 1e-7] [m1,m2,...]
Exit status 1 if any method differs.
"""

import argparse
import glob
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _env import header  # noqa: E402

METHODS = [
    "qaoa", "qaoa_layerwise", "hea_vqe", "adapt_qaoa", "adapt_vqe", "qubit_adapt", "ceo_adapt", "tetris_adapt",
    "geo_adapt", "dynamic_adapt_qaoa", "pruned_adapt", "ha_adapt", "pect", "vans", "quantum_dropout", "falqon",
    "falqon_c", "nova_adapt", "ahwo_qaoa", "fqa_multi",
]  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("methods", nargs="?", default=",".join(METHODS))
    ap.add_argument("--ref", default="results/demo")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tol", type=float, default=1e-7)
    a = ap.parse_args()
    header("refactor_regression: demos vs reference run JSONs")
    from hpcqc.experiments.demo import run_inprocess
    from hpcqc.paths import resolve

    ref = resolve(a.ref)
    out = a.out or tempfile.mkdtemp(prefix="hpcqc_regress_")
    bad = 0
    for m in a.methods.split(","):
        old = sorted(glob.glob(os.path.join(ref, m, "demo_*.json")))
        if not old:
            print(f"{m:20s} no reference run")
            continue
        o = json.load(open(old[0]))
        run_inprocess(m, verbosity=0, dla=False, device="cpu", root=out)
        n = json.load(open(sorted(glob.glob(os.path.join(out, m, "demo_*.json")))[0]))
        eo, en = o["final"]["E"], n["final"]["E"]
        so, sn = o["final"]["steps"], n["final"]["steps"]
        ok = abs(eo - en) < a.tol and so == sn
        bad += not ok
        verdict = "same" if ok else "DIFFERENT"
        print(f"{m:20s} {verdict:9s} E ref {eo:.10f} new {en:.10f}  |dE| {abs(eo - en):.1e}  steps {so} -> {sn}")
    print(f"different: {bad}   (new runs in {out})")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
