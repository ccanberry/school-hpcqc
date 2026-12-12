"""Write the E1 configs (spec 10 E1) from the frozen instances and the E0 calibration.

Inputs: data/instances/{maxcut,tsp}.json (test seeds, frozen + hashed) and reports/thesis/e0_calibration.json.
Outputs: configs/thesis/e1_maxcut.yaml, e1_tsp_qubit.yaml, e1_tsp_feasible.yaml (+ e1_tsp3_validation.yaml).

Design (pre-registered in reports/thesis/PREREGISTRATION.md):
- every arm runs to its budget B (or p_max / 2000 FALQON layers); no target stop, so the anytime curve up to B is
  complete for the AUC and the cost to target is read from first_hit;
- ADAPT-type arms run with the stop disabled (stop_rule relative with thresholds 0): max|g|, max|nu|, dH and dH0 are
  logged every step, so the spec stop (eps = 1e-3 on max|g| / max|nu|) and the relative stop are replayed offline on
  the same trajectories (P8 design);
- DLA off in the runs (computed offline for E2 b from the logged generator sequences); metric rank on.
"""

import json
import os

import _env
import yaml

ROOT = _env.ROOT
CAL = json.load(open(os.path.join(_env.GEN, "e0_calibration.json")))
NOSTOP = {"stop_at_target": False, "stop_rule": "relative", "stop_delta": 0.0, "stop_tau": 0.0}
COMMON = {
    "seeds_policy": "test",
    "optimizers": [{"name": "bfgs", "gtol": 1.0e-5, "maxiter": 500}],
    "budget": {"B": None, "max_wall_s": 7200},
    "diagnostics": {"dla": {"enabled": False}, "metric_rank": True},
    "trace": {"verbosity": 0, "file": True},
}


def instances(family, **kw):
    d = json.load(open(os.path.join(ROOT, "data", "instances", f"{family}.json")))
    return [i["spec"] for i in d["instances"] if all(i["spec"].get(k) == v for k, v in kw.items())]


def B(key):
    b = CAL["B"][key]["B"]
    assert isinstance(b, int), (key, b)
    return b


def lam(n):
    return float(CAL["lambda"][str(n)]["chosen"])


def dt(fam):
    return float(CAL["dt"][fam]["chosen"])


def prune():
    m, k = CAL["prune_supplement"]["chosen"].split(":")
    return {"prune_m": int(m[1:]), "prune_kappa": float(k[1:])}


def seeds(spec_list):
    return sorted({s["seed"] for s in spec_list})


def adapt_arms(pool, geo, p_max):
    return [
        {"name": "adapt_qaoa", "params": {"pool": pool, "p_max": p_max, **NOSTOP}},
        {"name": "random_adapt", "params": {"pool": pool, "p_max": p_max, **NOSTOP}, "seeds": [0, 1, 2, 3, 4]},
        {"name": geo, "params": {"pool": pool, "p_max": p_max, **NOSTOP}},
        {"name": "pruned_adapt_spec", "params": {"pool": pool, "p_max": p_max, **NOSTOP, **prune()}},
    ]


def qaoa_arms(p_max):
    return [{"name": "qaoa_layerwise", "params": {"p_max": p_max, "init_seed": [0, 1, 2], "stop_at_target": False}}]


def falqon(fam):
    return [{"name": "falqon", "params": {"dt": dt(fam), "layers": 2000, "stop_at_target": False}}]


def maxcut():
    blocks = []
    for n in (6, 8, 10, 12):
        sd = seeds(instances("maxcut", n=n))
        blocks.append({
            "problems": [{"type": "maxcut", "n": n, "graph": "3regular", "weighted": True, "seeds": sd}],
            "methods": qaoa_arms(100) + adapt_arms("multi_qubit", "geo_adapt_diag", 100) + falqon("maxcut"),
            "budget": {"B": B(f"maxcut:{n}")},
        })
    return {"name": "e1_maxcut", **COMMON, "blocks": blocks,
            "output": {"dir": "results/thesis/e1_maxcut", "plots": False}}


def tsp_qubit():
    blocks = []
    for n in (3, 4, 5):
        sd = seeds(instances("tsp", cities=n))
        blocks.append({
            "problems": [{"type": "tsp", "cities": n, "encoding": "onehot_penalty", "penalty": lam(n), "seeds": sd}],
            "methods": qaoa_arms(120) + falqon("tsp_onehot_penalty"),
            "budget": {"B": B(f"tsp_qubit:{n}")},
        })
        blocks.append({
            "problems": [{"type": "tsp", "cities": n, "encoding": "onehot_ring_xy", "seeds": sd}],
            "methods": qaoa_arms(120),
            "budget": {"B": B(f"tsp_qubit:{n}")},
        })
    return {"name": "e1_tsp_qubit", **COMMON, "blocks": blocks,
            "output": {"dir": "results/thesis/e1_tsp_qubit", "plots": False}}


def tsp_feasible():
    blocks = []
    for n in (4, 5, 6):
        sd = seeds(instances("tsp", cities=n))
        methods = qaoa_arms(120)
        for pool in ("city", "pos"):
            for a in adapt_arms(pool, "geo_adapt_spec", 120):
                methods.append({**a, "label": f"{a['name']}_{pool}"})
        methods += falqon("tsp_feasible")
        blocks.append({
            "problems": [{"type": "tsp", "cities": n, "encoding": "feasible", "seeds": sd}],
            "methods": methods,
            "budget": {"B": B(f"tsp_feasible:{n}")},
        })
    return {"name": "e1_tsp_feasible", **COMMON, "blocks": blocks,
            "output": {"dir": "results/thesis/e1_tsp_feasible", "plots": False}}


def tsp3_validation():
    """3 cities in the preserving setting: validation only (every arm must return feasibility 1 and r = 1)."""
    sd = seeds(instances("tsp", cities=3))
    methods = qaoa_arms(10)
    for pool in ("city", "pos"):
        for a in adapt_arms(pool, "geo_adapt_spec", 10):
            methods.append({**a, "label": f"{a['name']}_{pool}"})
    methods += [{"name": "falqon", "params": {"dt": dt("tsp_feasible"), "layers": 200, "stop_at_target": False}}]
    return {"name": "e1_tsp3_validation", **COMMON, "blocks": [{
        "problems": [{"type": "tsp", "cities": 3, "encoding": "feasible", "seeds": sd}],
        "methods": methods, "budget": {"B": 2000}}],
        "output": {"dir": "results/thesis/e1_tsp3_validation", "plots": False}}


def main():
    head = ("# Generated by scripts/thesis/make_e1_configs.py from data/instances and "
            "reports/thesis/e0_calibration.json.\n"
            "# Do not edit by hand: change the generator and rerun it.\n")
    for make in (maxcut, tsp_qubit, tsp_feasible, tsp3_validation):
        try:
            cfg = make()
        except AssertionError as e:  # a calibration cell is not final yet: write nothing for this config
            print(f"skipped {make.__name__}: calibration value missing {e}")
            continue
        path = os.path.join(ROOT, "configs", "thesis", f"{cfg['name']}.yaml")
        with open(path, "w") as f:
            f.write(head)
            yaml.safe_dump(cfg, f, sort_keys=False, width=120)
        print("wrote", path)


if __name__ == "__main__":
    main()
