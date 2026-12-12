"""Write the E2 run configs (spec 10 E2 c, e, f) from the frozen instances and the E0 calibration.

E2 (b) and (d) need no extra runs: (b) is computed offline from the E1 JSONs (scripts/thesis/e2_profiles.py),
(d) by scripts/thesis/e2_gradvar.py.
- e2c_chains: ring/path n = 4..12, unweighted (10 graphs) and weighted (10 graphs x 5 draws, seeds 2080-2084);
  9 runs per graph: layerwise QAOA (sum X), ADAPT-QAOA P_X, ADAPT-QAOA P_X+, Geo-ADAPT (full metric) P_X,
  Random-ADAPT P_X (5 seeds). 540 runs. p_max = 3n (the algebra saturates within ~n steps, pilot), exact DLA per step.
- e2e_pools: gradient ADAPT-QAOA with P_adj and P_G at 4, 5, 6 cities (P_city, P_pos come from E1). 60 runs,
  same budget B as the E1 feasible block.
- e2f_vqe: H4 and LiH (2e, 5o), four geometries each; P_ferm and P_qubit; ADAPT-VQE, Geo-ADAPT (full metric),
  ADAPT-VQE + prune, Random-ADAPT (3 seeds): 96 runs. Per step: error, leak, metric rank, sector and block algebra.
"""

import json
import os

import _env
import yaml

ROOT = _env.ROOT
CAL = json.load(open(os.path.join(_env.GEN, "e0_calibration.json")))
NOSTOP = {"stop_at_target": False, "stop_rule": "relative", "stop_delta": 0.0, "stop_tau": 0.0}
OPT = [{"name": "bfgs", "gtol": 1.0e-5, "maxiter": 500}]


def inst(family, **kw):
    d = json.load(open(os.path.join(ROOT, "data", "instances", f"{family}.json")))
    return [i["spec"] for i in d["instances"] if all(i["spec"].get(k) == v for k, v in kw.items())]


def chains():
    blocks = []
    for fam in ("ring", "path"):
        for n in (4, 6, 8, 10, 12):
            pm = 3 * n
            meth = [
                {"name": "qaoa_layerwise", "params": {"p_max": pm, "init_seed": 0, "stop_at_target": False}},
                {"name": "adapt_qaoa", "params": {"pool": ["x_single", "x_plus"], "p_max": pm, **NOSTOP}},
                {"name": "geo_adapt_spec", "params": {"pool": "x_single", "p_max": pm, **NOSTOP}},
                {"name": "random_adapt", "params": {"pool": "x_single", "p_max": pm, "stop_at_target": False},
                 "seeds": [0, 1, 2, 3, 4]},
            ]
            un = inst("chains", type=fam, n=n, weighted=False)
            w = inst("chains", type=fam, n=n, weighted=True)
            assert len(un) == 1 and len(w) == 5, (fam, n, len(un), len(w))
            blocks.append({"problems": [{"type": fam, "n": n, "weighted": False},
                                        {"type": fam, "n": n, "weighted": True,
                                         "seeds": sorted(s["seed"] for s in w)}],
                           "methods": meth})
    return {"name": "e2c_chains", "seeds_policy": "test", "blocks": blocks, "optimizers": OPT,
            "budget": {"B": None, "max_wall_s": 3600},
            "diagnostics": {"dla": {"enabled": True, "time_cap_s": 120, "worker": True}, "metric_rank": True},
            "trace": {"verbosity": 0, "file": True}, "output": {"dir": "results/thesis/e2c_chains", "plots": False}}


def pools():
    blocks = []
    for n in (4, 5, 6):
        sd = sorted({s["seed"] for s in inst("tsp", cities=n)})
        blocks.append({"problems": [{"type": "tsp", "cities": n, "encoding": "feasible", "seeds": sd}],
                       "methods": [{"name": "adapt_qaoa", "params": {"pool": ["adj", "G_all"], "p_max": 120,
                                                                     **NOSTOP}}],
                       "budget": {"B": CAL["B"][f"tsp_feasible:{n}"]["B"]}})
    return {"name": "e2e_pools", "seeds_policy": "test", "blocks": blocks, "optimizers": OPT,
            "budget": {"B": None, "max_wall_s": 7200},
            "diagnostics": {"dla": {"enabled": False}, "metric_rank": True},
            "trace": {"verbosity": 0, "file": True}, "output": {"dir": "results/thesis/e2e_pools", "plots": False}}


def vqe():
    probs = [s for s in inst("molecules") if s["name"] in ("H4", "LiH")]
    assert len(probs) == 8
    meth = []
    for name in ("adapt_vqe", "geo_adapt_spec", "pruned_adapt_spec"):
        meth.append({"name": name, "params": {"pool": ["fermionic", "qubit"], "p_max": 80, "cost_layer": False,
                                              **NOSTOP}})
    meth.append({"name": "random_adapt", "params": {"pool": ["fermionic", "qubit"], "p_max": 80, "cost_layer": False,
                                                    "stop_at_target": False}, "seeds": [0, 1, 2]})
    return {"name": "e2f_vqe", "seeds_policy": None, "blocks": [{"problems": probs, "methods": meth}],
            "optimizers": OPT, "budget": {"B": None, "max_wall_s": 3600},
            "diagnostics": {"dla": {"enabled": True, "time_cap_s": 120, "worker": True, "dim_cap": 200000},
                            "metric_rank": True},
            "trace": {"verbosity": 0, "file": True}, "output": {"dir": "results/thesis/e2f_vqe", "plots": False}}


def main():
    for cfg in (chains(), pools(), vqe()):
        path = os.path.join(ROOT, "configs", "thesis", f"{cfg['name']}.yaml")
        with open(path, "w") as f:
            f.write("# Generated by scripts/thesis/make_e2_configs.py. Do not edit by hand.\n")
            yaml.safe_dump(cfg, f, sort_keys=False, width=120, default_flow_style=None)
        print("wrote", path)


if __name__ == "__main__":
    main()
