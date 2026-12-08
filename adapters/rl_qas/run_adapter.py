"""RL-QAS (Ostaszewski et al. 2021, arXiv:2103.16089): the official DQN architecture search, unchanged, driven by
adapters/_common/rl_driver.py (task Hamiltonian injected as mol_data/*.npz, budget = energy evaluations).

Configuration: the paper's `configuration_files/global_COBYLA/h_s_0.cfg` (DQN, reward
`incremental_with_fixed_ends`, COBYLA over all angles after every action, VanillaCurriculum) with the problem
fields replaced: num_qubits = n, num_layers = 10 n (paper: 40 for 4 qubits), accept_err = 1.6e-3 (chemical
accuracy, paper value), replay batch 128 / memory 20000 (paper: 1000 / 20000; smaller so that learning starts
within small budgets; set task["batch_size"] to restore). The exact ground energy of H is the curriculum target,
as in the paper (min of the eigenvalues stored in the npz).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "_common"))
import rl_driver  # noqa: E402
import taskio  # noqa: E402

REPO = os.environ.get("RLQAS_REPO", os.path.expanduser("~/.venvs/hpcqc-adapters/vendor/rl_qas"))


def main(task_path, out_path):
    task = taskio.load(task_path)
    n = task["n_qubits"]
    rl_driver.stub_modules(["chemical_hamiltonians"])
    sys.path.insert(0, REPO)
    from utils import get_config
    conf = get_config(os.path.join(REPO, "configuration_files", "global_COBYLA") + "/", "h_s_0.cfg", path="")
    conf["env"].update(num_qubits=n, num_layers=int(task.get("num_layers") or 10 * n),
                       accept_err=float(task.get("accept_err") or 1.6e-3))
    conf["env"]["thresholds"] = [conf["env"]["accept_err"]]
    conf["problem"].update(ham_type="LiH", geometry="hpcqc 0 0 1.0", mapping="custom")
    conf["agent"].update(batch_size=int(task.get("batch_size") or 128))
    rl_driver.run(REPO, task, out_path, conf, mol="LiH", energy_fns=[("VQE", "get_energy_qulacs")])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
