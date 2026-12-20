"""Shared driver for the qulacs + DQN architecture-search codes (RL-QAS, CRLQAS, TensorRL-QAS).

The official code is imported unchanged; the driver only
  * stubs imports the RL loop never uses (qiskit.aqua Hamiltonian generation, mlflow, wandb, openfermion),
  * writes the task Hamiltonian as the `mol_data/*.npz` file the environment loads (dense, qulacs ordering:
    qulacs qubit q = bit q of the index; hpcqc wire q = qulacs qubit q),
  * runs the official `one_episode` / `agent_test` functions until the energy-evaluation budget is used,
  * keeps the lowest-energy circuit seen in any episode and exports it as QASM.

Start state. The environments always start from |0...0>. With U0 the Clifford start preparation (X on the set bits
of a basis state, or H on every qubit for |+>^n), the search runs on H' = U0 H U0 and returns V; the circuit
that acts on the problem's own start state psi0 = U0|0> is then U0 V U0 (energy <0|V' U0 H U0 V|0>, same value).
Gates are read back from the qulacs circuit built by the environment; rotation angles come from the 2x2 gate
matrices, so qulacs' sign convention (RX(t) = exp(+i t X/2)) is handled automatically.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
import types

import numpy as np

import taskio

PAULI = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]], dtype=complex),
         "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1.0, -1.0]).astype(complex)}


def conjugated_terms(task):
    """Pauli terms of U0 H U0 (U0 = start preparation, self-inverse)."""
    bits = taskio.start_bits(task)
    out = []
    for ops, wires, c in taskio.terms_sparse(task):
        ops = list(ops)
        for k, w in enumerate(wires):
            if bits is None:                            # H: X <-> Z, Y -> -Y
                if ops[k] == "X":
                    ops[k] = "Z"
                elif ops[k] == "Z":
                    ops[k] = "X"
                else:
                    c = -c
            elif w in bits and ops[k] in "YZ":          # X: Y -> -Y, Z -> -Z
                c = -c
        out.append(("".join(ops), wires, c))
    return out


def dense_qulacs(terms, n):
    """Dense matrix in qulacs ordering: qubit q is bit q (least significant first)."""
    H = np.zeros((2 ** n, 2 ** n), dtype=complex)
    for ops, wires, c in terms:
        word = ["I"] * n
        for o, w in zip(ops, wires):
            word[w] = o
        M = np.array([[1.0 + 0j]])
        for q in range(n - 1, -1, -1):                  # kron(P_{n-1}, ..., P_0): qubit 0 = least significant
            M = np.kron(M, PAULI[word[q]])
        H += c * M
    return H


def stub_modules(names):
    for name in names:
        if name in sys.modules:
            continue
        m = types.ModuleType(name)

        def _ga(attr):
            if attr.startswith("__"):
                raise AttributeError(attr)
            return lambda *a, **k: None
        m.__getattr__ = _ga
        sys.modules[name] = m


def gate_list(circuit):
    """[(name, wires, angle)] in hpcqc conventions from a qulacs (Parametric)QuantumCircuit."""
    out = []
    for i in range(circuit.get_gate_count()):
        g = circuit.get_gate(i)
        name = g.get_name()
        t = g.get_target_index_list()
        c = g.get_control_index_list()
        if name == "CNOT":
            out.append(("cx", (c[0], t[0]), None))
            continue
        m = np.asarray(g.get_matrix())
        if "RX" in name or name == "X-rotation":        # our rx(t) = [[cos t/2, -i sin t/2], [-i sin, cos]]
            out.append(("rx", (t[0],), 2 * np.arctan2(-m[0, 1].imag, m[0, 0].real)))
        elif "RY" in name or name == "Y-rotation":      # ry(t) = [[cos, -sin], [sin, cos]]
            out.append(("ry", (t[0],), 2 * np.arctan2(m[1, 0].real, m[0, 0].real)))
        elif "RZ" in name or name == "Z-rotation":      # rz(t) = diag(e^{-it/2}, e^{it/2})
            out.append(("rz", (t[0],), float(np.angle(m[1, 1]) - np.angle(m[0, 0]))))
        else:
            raise ValueError(f"unexpected gate {name}")
    return out


def tn_gate_list(qc):
    """Gate list of a qiskit circuit (TensorRL warm start), transpiled to rx ry rz cx; qiskit's rotation
    convention equals hpcqc's (rx(t) = exp(-i t X/2)) and qiskit qubit q = qulacs qubit q = hpcqc wire q."""
    from qiskit import transpile
    qc = transpile(qc, basis_gates=["rx", "ry", "rz", "cx"], optimization_level=0)
    out = []
    for inst in qc.data:
        name = inst.operation.name
        qs = tuple(qc.find_bit(q).index for q in inst.qubits)
        if name == "cx":
            out.append(("cx", qs, None))
        elif name in ("rx", "ry", "rz"):
            out.append((name, qs, float(inst.operation.params[0])))
        elif name not in ("barrier", "measure"):
            raise ValueError(f"unexpected gate {name} in the warm-start circuit")
    return out


def to_qasm(gates, n, task):
    bits = taskio.start_bits(task)
    prep = [f"h q[{q}];" for q in range(n)] if bits is None else [f"x q[{q}];" for q in bits]
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n}];"] + prep
    for name, w, a in gates:
        lines.append(f"cx q[{w[0]}],q[{w[1]}];" if name == "cx" else f"{name}({float(a)!r}) q[{w[0]}];")
    return "\n".join(lines + prep) + "\n"


def pauli_strings(terms, n):
    """Pauli strings with character i acting on qubit i (the labelling shared by quimb, qiskit and qulacs)."""
    out = []
    for ops, wires, _ in terms:
        w = ["I"] * n
        for o, q in zip(ops, wires):
            w[q] = o
        out.append("".join(w))
    return out


class BudgetUsed(Exception):
    """Raised by the counted energy functions once the evaluation budget is used (stops mid-episode)."""


def run(repo, task, out_path, conf, mol="LiH", extra_stubs=(), energy_fns=(), prepare=None, count_env=True,
        main_name="main", env_import=("environment", "CircuitEnv"), ham_file=None, pre_env=None):
    """conf: the official config dict (sections general/env/problem/agent/non_local_opt) with problem keys
    ham_type=mol, geometry, mapping set by the caller. energy_fns: [(module_name, attr)] energy functions to count.
    ham_file: npz path relative to the work directory (default mol_data/{mol}_{n}q_geom_{geometry}_{mapping}.npz).
    pre_env(work, terms, H): called in the work directory before the environment is built (e.g. DMRG warm start).
    main_name: module that defines one_episode / agent_test / Saver (imported, never run as a script)."""
    t0 = time.time()
    if not taskio.wants_gpu(task):                       # device: cpu for torch and JAX (TensorRL warm start)
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["JAX_PLATFORMS"] = "cpu"
    n = task["n_qubits"]
    seed = int(task["seed"])
    terms = conjugated_terms(task)
    H = dense_qulacs(terms, n)
    eig = np.linalg.eigvalsh(H)
    work = tempfile.mkdtemp(prefix="rlqas_")
    geom = conf["problem"]["geometry"].replace(" ", "_")
    ham_file = ham_file or os.path.join("mol_data", f"{mol}_{n}q_geom_{geom}_{conf['problem']['mapping']}.npz")
    os.makedirs(os.path.join(work, os.path.dirname(ham_file)), exist_ok=True)
    np.savez(os.path.join(work, ham_file), hamiltonian=H, eigvals=eig, energy_shift=0.0,
             weights=np.array([c for _, _, c in terms]), paulis=np.array(pauli_strings(terms, n)))
    os.chdir(work)
    sys.path.insert(0, repo)
    stub_modules(["chemical_hamiltonians", "mlflow", "wandb", "openfermion", "openfermionpsi4", *extra_stubs])
    import random
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    import importlib
    M = sys.modules.get(main_name) or importlib.import_module(main_name)   # official module, __main__ not run
    import agents
    CircuitEnv = getattr(importlib.import_module(env_import[0]), env_import[1])
    if pre_env is not None:
        pre_env(work, terms, H)
    device = taskio.torch_device(task)
    M.conf, M.device = conf, device
    count = {"n": 0}
    budget = int(task["budget_evals"])

    def tick():
        if count["n"] >= budget:
            raise BudgetUsed
        count["n"] += 1
    for mod_name, attr in energy_fns:                    # count every energy evaluation of the official code
        mod = sys.modules.get(mod_name) or __import__(mod_name)
        f = getattr(mod, attr)

        def wrapped(*a, _f=f, **k):
            tick()
            return _f(*a, **k)
        setattr(mod, attr, wrapped)
    env = CircuitEnv(conf, device=device)
    if prepare is not None:
        prepare(env)
    if count_env:
        get_e = env.get_energy

        def counted_energy(*a, **k):
            tick()
            return get_e(*a, **k)
        env.get_energy = counted_energy
    agent = agents.__dict__[conf["agent"]["agent_type"]].__dict__[conf["agent"]["agent_class"]](
        conf, env.action_size, env.state_size, device)
    agent.saver = M.Saver(work, seed)
    best = {"E": np.inf, "gates": []}
    from qulacs import QuantumState
    ket = QuantumState(n)
    step = env.step
    tn_state = getattr(env, "TN_state", None) if getattr(env, "TN_bond", 0) else None
    prefix = tn_gate_list(env.tenor_circ) if tn_state is not None else []   # TensorRL: warm-start circuit

    def tracked_step(*a, **k):
        out = step(*a, **k)
        circ = env.make_circuit()
        if tn_state is not None:
            ket.load(tn_state)
        else:
            ket.set_zero_state()
        circ.update_quantum_state(ket)
        v = ket.get_vector()
        e = float(np.real(np.vdot(v, H @ v)))           # bookkeeping only (not counted)
        if e < best["E"] - 1e-12:
            best["E"], best["gates"] = e, gate_list(circ)
        return out
    env.step = tracked_step
    hist, episode = [], 0
    try:
        while count["n"] < budget:
            M.one_episode(episode, env, agent, 10 ** 9)
            M.agent_test(env, agent, episode, seed, work, conf["env"]["accept_err"])
            hist.append(best["E"])
            episode += 1
    except BudgetUsed:                                   # budget used inside an episode: keep the best so far
        hist.append(best["E"])
    taskio.save(out_path, to_qasm(prefix + best["gates"], n, task), best["E"], hist, count["n"], t0,
                device=str(device), notes=f"episodes={episode}; best circuit over all train/test episodes; gates={len(best['gates'])}"
                      + (f" after a {len(prefix)}-gate tensor-network warm start" if prefix else ""))
