"""CRLQAS (Patel et al. 2024, arXiv:2402.03500): the authors' code (anonymised repository, `qulacs_noiseless`),
unchanged, driven by adapters/_common/rl_driver.py.

Configuration: `configuration_files/finalize/lbmt_cobyla_LiH4q3p4_rand_halt.cfg` (moving-threshold curriculum,
random halting, n-step DQN, binary tensor state encoding, illegal-action masking, COBYLA after each action) with
num_qubits = n, num_layers = 10 n, replay batch 128 (paper: 1000), no shot noise, no noise model. The curriculum
target is the exact ground energy (the paper's `fake_min_energy` lower bound is dropped; set task["lower_bound"]
to use one). Energy evaluations counted: VQE.get_exp_val (every expectation the official code computes).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "_common"))
import rl_driver  # noqa: E402
import taskio  # noqa: E402

REPO = os.environ.get("CRLQAS_REPO", os.path.expanduser("~/.venvs/hpcqc-adapters/vendor/crlqas/qulacs_noiseless"))


def _load_main():
    """The anonymised snapshot redacts the wandb settings in main.py's __main__ block (`wandb_project = `,
    `wandb_entity = `), so the file does not compile. Load it with every assignment that has an empty right-hand
    side completed as `= None` (in memory; the vendor file is not modified)."""
    import re
    import types
    src = open(os.path.join(REPO, "main.py")).read()
    src = re.sub(r"(?m)^(\s*\w+\s*=)\s*$", r"\1 None  # redacted in the anonymised snapshot", src)
    mod = types.ModuleType("main")
    mod.__file__ = os.path.join(REPO, "main.py")
    sys.modules["main"] = mod
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)


def main(task_path, out_path):
    task = taskio.load(task_path)
    n = task["n_qubits"]
    rl_driver.stub_modules(["chemical_hamiltonians", "wandb"])
    sys.path.insert(0, REPO)
    _load_main()
    from utils_qas import get_config
    conf = get_config(os.path.join(REPO, "configuration_files", "finalize") + "/",
                      "lbmt_cobyla_LiH4q3p4_rand_halt.cfg", path="")
    conf["env"].update(num_qubits=n, num_layers=int(task.get("num_layers") or 10 * n), n_shots=0,
                       noise_values=0, err_mitig=0)
    if task.get("lower_bound") is not None:
        conf["env"]["fake_min_energy"] = float(task["lower_bound"])
    else:
        conf["env"].pop("fake_min_energy", None)
    conf["problem"].update(ham_type="hpcqc", geometry="hpcqc 0 0 1.0", mapping="custom")
    conf["agent"].update(batch_size=int(task.get("batch_size") or 128))
    def prepare(env):                     # upstream bug: main.agent_test logs env.opt_ang_save, never set (stats only)
        env.opt_ang_save = 0
    rl_driver.run(REPO, task, out_path, conf, mol="hpcqc", energy_fns=[("VQE", "get_exp_val")], count_env=False,
                  prepare=prepare)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
