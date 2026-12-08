"""TensorRL-QAS (Kundu et al., NeurIPS 2025, arXiv:2505.09371): official code (github.com/Aqasch/TensorRL-QAS),
unchanged, driven by adapters/_common/rl_driver.py.

1. Warm start (dmrg-to-qc/dmrg_to_qc.main, called programmatically instead of its interactive prompt): quimb DMRG
   on the task Hamiltonian's MPO (bond dimension 2, 2 sweeps), MPS -> brickwork PQC (1 layer) by Stiefel-Adam
   (lr 3e-3, 2000 iterations), transpiled to cx/rx/ry/rz. These are the repository defaults. Its classical cost
   is not counted in `evaluations`; its wall time is part of `wall_s`.
2. TensorRL "fixed" search (TensorRL_fixed_noiseless.py, environment_qulacs_TN_notin_agent): the RL agent adds
   gates after the fixed warm-start circuit (whose state is the RL start state). Configuration
   `configuration_files/TensorRL_fixed/heisenberg_5q_TNbond2.cfg` with num_qubits = n,
   num_layers = depth(warm start) + 10 n, replay batch 128 (paper: 1000), exact ground energy as curriculum target.
Output: warm-start gates followed by the best RL gates (energy checked by hpcqc on its own engine).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "_common"))
import rl_driver  # noqa: E402
import taskio  # noqa: E402

REPO = os.environ.get("TENSORRL_REPO", os.path.expanduser("~/.venvs/hpcqc-adapters/vendor/tensorrl_qas"))
MOL, MAP, GEOM = "hpcqc", "custom", "hpcqc 0 0 1.0"


def main(task_path, out_path):
    task = taskio.load(task_path)
    n = task["n_qubits"]
    bond = int(task.get("tn_bond") or 2)
    sys.path.insert(0, REPO)
    sys.path.insert(0, os.path.join(REPO, "dmrg-to-qc"))
    from environments.utils.utils import get_config
    conf = get_config(os.path.join(REPO, "configuration_files", "TensorRL_fixed") + "/",
                      "heisenberg_5q_TNbond2.cfg", path="")
    conf["env"].update(num_qubits=n, tn_bond=bond, tn_init=1, n_shots=0, noise_values=0, err_mitig=0,
                       rand_halt=0)
    conf["problem"].update(ham_type=MOL, geometry=GEOM, mapping=MAP)
    conf["agent"].update(batch_size=int(task.get("batch_size") or 128))
    geom = GEOM.replace(" ", "_")
    ham_file = os.path.join("dmrg-to-qc", "mol_data", f"{MOL}_{n}q_geom_{geom}_{MAP}.npz")

    def warm_start(work, terms, H):
        import dmrg_to_qc
        from qiskit import qpy
        from stiefel_opt import StiefelAdam
        res = dmrg_to_qc.main(os.path.join(work, ham_file), {"bond_dims": [bond], "num_sweeps": 2},
                              {"structure": "brickwork", "num_layers": int(task.get("tn_layers") or 1)},
                              {"method": StiefelAdam(learning_rate=3e-3, beta1=0.9, beta2=0.999, eps=1e-8),
                               "maxiter": 2000, "tol": 1e-8}, 0)
        qc = res["qc"]
        d = os.path.join(work, "dmrg-to-qc", "init_state_circ")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f"init_{MOL}_{n}q_geom_{geom}_{MAP}_TNbond{bond}.qpy"), "wb") as f:
            qpy.dump(qc, f)
        conf["env"]["num_layers"] = qc.depth() + int(task.get("num_layers") or 10 * n)

    def prepare(env):
        # upstream gap: agent_test logs env.current_bond_distance, which this environment never sets (it is only
        # a label in the stats file and in checkpoint names)
        if not hasattr(env, "current_bond_distance"):
            env.current_bond_distance = GEOM.split()[-1]

    rl_driver.run(REPO, task, out_path, conf, mol=MOL, energy_fns=[("environments.VQAs.VQE_qulacs_TN_notin_RL",
                                                                   "get_exp_val")],
                  count_env=False, main_name="TensorRL_fixed_noiseless",
                  env_import=("environments.environment_qulacs_TN_notin_agent", "CircuitEnv"),
                  ham_file=ham_file, pre_env=warm_start, prepare=prepare)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
