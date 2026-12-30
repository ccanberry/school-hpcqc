"""EVQE (Rattew et al. 2019) through QUEASARS (DLR), the maintained implementation.

Exact statevector primitives (no shots), COBYLA inside the evolution. Settings from the paper: population 8 and 55 steps
(Figure 7, its smallest setting; Figure 3 with 150 and 200 would spend 30,000 energies per generation), penalties per
layer and per controlled gate from Figure 5 for problems that only contain Z (MaxCut) and from Figure 3 for molecules.
Not stated there: how often each change is tried and how parents are drawn; values of the examples of QUEASARS 0.3.3.
The start state is passed as `initial_state_circuit`, so the returned ansatz acts on the problem's own start state.
Budget: `max_circuit_evaluations = budget_evals`.
Repaired here: QUEASARS 0.3.3 hands over the angles in the order of the layers, but Qiskit reads them in the order of
their names ("layer10" before "layer2"). From 11 layers on every angle was in a wrong gate, so no circuit could grow
beyond 10 layers. The numbers in the names now have zeros in front.
Device: qiskit-aer-gpu statevector primitives (exact expectation values, precision 0) on the GPU for device=gpu,
or device=auto with n >= 14 qubits (below that Aer's GPU launch overhead dominates); otherwise qiskit's exact
StatevectorEstimator on the CPU.
"""
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "_common"))
import taskio  # noqa: E402

from qiskit import QuantumCircuit, qasm2, transpile  # noqa: E402
from qiskit.circuit import Parameter  # noqa: E402
from qiskit.primitives import StatevectorEstimator, StatevectorSampler  # noqa: E402
from qiskit.quantum_info import SparsePauliOp  # noqa: E402
from qiskit_algorithms.optimizers import COBYLA  # noqa: E402
from queasars.circuit_evaluation.configured_primitives import ConfiguredEstimatorV2, ConfiguredSamplerV2  # noqa
from queasars.minimum_eigensolvers.evqe.evqe import (EVQEMinimumEigensolver,  # noqa: E402
                                                     EVQEMinimumEigensolverConfiguration)
from queasars.minimum_eigensolvers.evqe.quantum_circuit import quantum_gate  # noqa: E402

quantum_gate.Parameter = lambda name: Parameter(re.sub(r"\d+", lambda m: m[0].zfill(4), name))
POPULATION, STEPS = 8, 55


def primitives(task, n):
    want = task.get("device", "auto")
    if want != "cpu":
        try:
            from qiskit_aer import AerSimulator
            gpu = "GPU" in AerSimulator().available_devices()
        except ImportError:
            gpu = False
        if want == "gpu" and not gpu:
            raise RuntimeError("device: gpu requested but qiskit-aer-gpu sees no GPU")
        if gpu and (want == "gpu" or n >= 14):
            from qiskit_aer.primitives import EstimatorV2 as AerEstimator, SamplerV2 as AerSampler
            bo = {"method": "statevector", "device": "GPU"}
            seed = int(task["seed"])
            return (AerEstimator(options={"backend_options": bo, "default_precision": 0.0,
                                          "run_options": {"seed_simulator": seed}}),
                    AerSampler(options={"backend_options": bo, "run_options": {"seed_simulator": seed}}), "gpu")
    return StatevectorEstimator(seed=task["seed"]), StatevectorSampler(seed=task["seed"]), "cpu"


def main(task_path, out_path):
    t0 = time.time()
    task = taskio.load(task_path)
    n = task["n_qubits"]
    H = SparsePauliOp.from_sparse_list(taskio.terms_sparse(task), num_qubits=n).simplify()
    init = QuantumCircuit(n)
    bits = taskio.start_bits(task)
    if bits is None:
        init.h(range(n))
    else:
        for q in bits:
            init.x(q)
    est, smp, device = primitives(task, n)
    only_z = all(set(ops) <= {"Z"} for ops, _, _ in taskio.terms_sparse(task))
    alpha, beta = (1e-2, 1.25e-3) if only_z else (5e-5, 1e-5)
    cfg = EVQEMinimumEigensolverConfiguration(
        configured_estimator=ConfiguredEstimatorV2(estimator=est, precision=0.0),
        configured_sampler=ConfiguredSamplerV2(sampler=smp, shots=1024),
        pass_manager=None,
        optimizer=COBYLA(maxiter=STEPS), optimizer_n_circuit_evaluations=STEPS,
        max_generations=None, max_circuit_evaluations=int(task["budget_evals"]), termination_criterion=None,
        random_seed=int(task["seed"]), population_size=POPULATION, speciation_genetic_distance_threshold=1,
        selection_alpha_penalty=alpha, selection_beta_penalty=beta, parameter_search_probability=0.39,
        topological_search_probability=0.79, layer_removal_probability=0.02, use_tournament_selection=True,
        tournament_size=2, parallel_executor=ThreadPoolExecutor(1), mutually_exclusive_primitives=False,
    )
    res = EVQEMinimumEigensolver(cfg).compute_minimum_eigenvalue_with_initial_state(
        operator=H, initial_state_circuit=init)
    best = res.best_individual           # ansatz only: no start state, no measurements
    body = transpile(best.get_partially_parameterized_quantum_circuit(set()), basis_gates=["rx", "ry", "rz", "cx"], optimization_level=1)
    evals = sum(res.circuit_evaluations or [])
    taskio.save(out_path, qasm2.dumps(body), res.eigenvalue.real if hasattr(res.eigenvalue, "real") else res.eigenvalue,
                [], evals, t0, notes=f"generations={res.generations}", device=device)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
