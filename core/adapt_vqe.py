# core/adapt_vqe.py
import time
import pennylane as qml
from pennylane import numpy as np
import numpy as onp

from core.vqe import _select_device, _build_optimizer


def build_pauli_pool(n_qubits: int):
    """
    Build a hardware-efficient Pauli operator pool for ADAPT-VQE:
    single-qubit Y rotations and two-qubit entangling Pauli generators.
    Each entry is (label, qml.Observable).
    """
    pool = []
    for i in range(n_qubits):
        pool.append((f"Y({i})", qml.PauliY(i)))

    for i in range(n_qubits):
        for j in range(i + 1, n_qubits):
            pool.append((f"Z({i})Y({j})", qml.PauliZ(i) @ qml.PauliY(j)))
            pool.append((f"Y({i})Z({j})", qml.PauliY(i) @ qml.PauliZ(j)))
            pool.append((f"X({i})Y({j})", qml.PauliX(i) @ qml.PauliY(j)))
            pool.append((f"Y({i})X({j})", qml.PauliY(i) @ qml.PauliX(j)))
    return pool


def build_ceo_pool(n_qubits: int):
    """
    Build a Coupled Exchange Operator (CEO) pool for CEO-ADAPT-VQE:
    symmetry-preserving coupled exchange generators (XY - YX) and (XX + YY).
    """
    pool = []
    for i in range(n_qubits):
        for j in range(i + 1, n_qubits):
            pool.append((f"CEO_XY({i},{j})", 0.5 * (qml.PauliX(i) @ qml.PauliY(j) - qml.PauliY(i) @ qml.PauliX(j))))
            pool.append((f"CEO_XXYY({i},{j})", 0.5 * (qml.PauliX(i) @ qml.PauliX(j) + qml.PauliY(i) @ qml.PauliY(j))))
    return pool


def _apply_pauli_exp(op, angle):
    """Apply exp(-i * angle / 2 * op) using qml.exp."""
    qml.exp(op, -0.5j * angle)


def _pauli_commutator(a: dict, b: dict) -> dict:
    """Compute [a, b] = ab - ba for two PauliWord -> coeff dicts."""
    res = {}
    for pw1, c1 in a.items():
        for pw2, c2 in b.items():
            # Two PauliWords commute iff they anticommute on an even number of qubits
            shared = set(pw1.keys()) & set(pw2.keys())
            anti = sum(1 for w in shared if pw1[w] != pw2[w])
            if anti % 2 == 0:
                continue
            # Multiply pw1 * pw2
            prod_pw, phase = pw1._mul_with_phase(pw2) if hasattr(pw1, "_mul_with_phase") else _mul_pauli_words(pw1, pw2)
            val = 2.0 * c1 * c2 * phase
            if abs(val) > 1e-12:
                res[prod_pw] = res.get(prod_pw, 0.0) + val
    return {k: v for k, v in res.items() if abs(v) > 1e-12}


def _mul_pauli_words(pw1, pw2):
    """Multiply two PennyLane PauliWords and return (PauliWord, phase)."""
    out = dict(pw1)
    phase = 1.0 + 0.0j
    _mul_table = {
        ("X", "Y"): ("Z", 1j), ("Y", "Z"): ("X", 1j), ("Z", "X"): ("Y", 1j),
        ("Y", "X"): ("Z", -1j), ("Z", "Y"): ("X", -1j), ("X", "Z"): ("Y", -1j),
    }
    for w, p2 in pw2.items():
        p1 = out.get(w)
        if p1 is None:
            out[w] = p2
        elif p1 == p2:
            del out[w]
        else:
            p_new, ph = _mul_table[(p1, p2)]
            out[w] = p_new
            phase *= ph
    return qml.pauli.PauliWord(out), phase


def _compute_dla_dim(ops, timeout_s: float = 60.0, verbose: bool = True):
    """Fast sparse-RREF Lie closure to compute dim(DLA) without dense SVD."""
    if not ops:
        return 0
    if verbose:
        print(f"  [dim(DLA)] Computing Lie closure for {len(ops)} operators...", flush=True)
    t_start = time.perf_counter()
    try:
        # Incremental sparse RREF: pivot PauliWord -> normalized dict[PauliWord, complex]
        rref_basis = {}
        # Keep original sparse elements for commutators to avoid RREF fill-in
        closure_ops = []

        def _pw_key(pw):
            return tuple(sorted(pw.items()))

        def try_add(vec: dict) -> bool:
            orig = {k: c for k, c in vec.items() if abs(c) > 1e-10}
            if not orig:
                return False
            v = dict(orig)
            while v:
                pivot = min(v, key=_pw_key)
                if pivot in rref_basis:
                    scale = v[pivot]
                    for pk, pc in rref_basis[pivot].items():
                        nv = v.get(pk, 0.0) - scale * pc
                        if abs(nv) <= 1e-10:
                            v.pop(pk, None)
                        else:
                            v[pk] = nv
                else:
                    inv = 1.0 / v[pivot]
                    rref_basis[pivot] = {pk: pc * inv for pk, pc in v.items()}
                    closure_ops.append(orig)
                    return True
            return False

        for op in ops:
            ps = qml.pauli.pauli_sentence(op)
            try_add(dict(ps))

        idx = 0
        while idx < len(closure_ops):
            if time.perf_counter() - t_start > timeout_s:
                if verbose:
                    print(f"  [dim(DLA)] Timeout ({timeout_s}s) reached at dim={len(closure_ops)}", flush=True)
                return len(closure_ops)
            cur = closure_ops[idx]
            for j in range(idx + 1):
                comm = _pauli_commutator(cur, closure_ops[j])
                if comm:
                    try_add(comm)
            idx += 1

        return len(closure_ops)
    except Exception:
        return None


def run_adapt_vqe(
    cost_H,
    n_qubits: int,
    max_layers: int = 8,
    grad_tol: float = 1e-3,
    lr: float = 0.1,
    epochs_per_step: int = 40,
    optimizer_name: str = "adam",
    gradient_method: str = "adjoint",
    device_name: str = "auto",
    init_state: list = None,
    pool: list = None,
    method_name: str = "ADAPT-VQE",
    compute_dla: bool = True,
    dla_weight: float = 0.0,
):
    """
    Run ADAPT-VQE to adaptively grow the ansatz and minimize <psi|cost_H|psi>.

    Returns:
        (selected_labels, params, best_energy, energy_history, best_bitstring, metrics)
    """
    dev, device_used = _select_device(device_name, n_qubits)
    if pool is None:
        pool = build_pauli_pool(n_qubits)

    gm = gradient_method.lower()
    diff_map = {
        "parameter_shift": "parameter-shift",
        "finite_diff": "finite-diff",
        "adjoint": "adjoint",
        "backprop": "backprop",
    }
    if gm not in diff_map:
        raise ValueError(f"Unknown gradient_method: {gradient_method}")
    diff_method = diff_map[gm]

    def prepare_init():
        if init_state is not None:
            qml.BasisState(onp.array(init_state, dtype=int), wires=range(n_qubits))
        else:
            for w in range(n_qubits):
                qml.Hadamard(wires=w)

    selected_ops = []
    selected_labels = []
    params = np.array([], requires_grad=True)
    energy_history = []
    layer_energies = []
    layer_dla_dims = []
    layer_max_grads = []
    layer_times = []
    best_energy = float("inf")
    current_dla_dim = 0

    pool_dla_dim = _compute_dla_dim([op for _, op in pool]) if (compute_dla and n_qubits <= 4) else None
    print(
        f"{method_name}: n_qubits={n_qubits}, pool_size={len(pool)}, "
        f"pool_dim(DLA)={pool_dla_dim}, max_layers={max_layers}, "
        f"device={device_used}, opt={optimizer_name}"
    )

    for layer in range(max_layers):
        t0 = time.perf_counter()

        # 1. Score each pool operator by |dE/d(theta_new)| at theta_new = 0
        grads = []
        frozen_params = [float(p) for p in params]
        for _, cand_op in pool:
            @qml.qnode(dev, interface="autograd", diff_method=diff_method)
            def probe_qnode(theta_new, op=cand_op):
                prepare_init()
                for op_k, p_k in zip(selected_ops, frozen_params):
                    _apply_pauli_exp(op_k, p_k)
                _apply_pauli_exp(op, theta_new)
                return qml.expval(cost_H)

            g = float(qml.grad(probe_qnode)(np.array(0.0, requires_grad=True)))
            grads.append(abs(g))

        best_pool_idx = int(onp.argmax(grads))
        max_grad = grads[best_pool_idx]

        if max_grad < grad_tol:
            print(f"Converged at layer {layer}: max |grad| = {max_grad:.3e} < {grad_tol}")
            break

        if dla_weight != 0.0:
            delta_dlas = []
            for _, cand_op in pool:
                cand_dla = _compute_dla_dim(selected_ops + [cand_op], timeout_s=1.5, verbose=False)
                delta_dlas.append(max(0, (cand_dla or current_dla_dim) - current_dla_dim))
            max_delta = max(delta_dlas) if delta_dlas else 0
            scores = [
                (g / (max_grad + 1e-12)) + dla_weight * (dd / (max_delta + 1e-12) if max_delta > 0 else 0.0)
                for g, dd in zip(grads, delta_dlas)
            ]
            best_pool_idx = int(onp.argmax(scores))

        chosen_label, chosen_op = pool[best_pool_idx]
        chosen_grad = grads[best_pool_idx]

        selected_ops.append(chosen_op)
        selected_labels.append(chosen_label)
        params = np.array(frozen_params + [0.0], requires_grad=True)

        # 2. Re-optimize all parameters in the grown ansatz
        @qml.qnode(dev, interface="autograd", diff_method=diff_method)
        def cost_qnode(weights):
            prepare_init()
            for op_k, w_k in zip(selected_ops, weights):
                _apply_pauli_exp(op_k, w_k)
            return qml.expval(cost_H)

        opt = _build_optimizer(optimizer_name, lr)
        for _ in range(epochs_per_step):
            params, energy = opt.step_and_cost(cost_qnode, params)
            energy_val = float(energy)
            energy_history.append(energy_val)
            if energy_val < best_energy:
                best_energy = energy_val

        dt = time.perf_counter() - t0
        dla_dim = _compute_dla_dim(selected_ops) if (compute_dla or dla_weight != 0.0) else None
        if dla_dim is not None:
            current_dla_dim = dla_dim
        layer_energies.append(best_energy)
        layer_dla_dims.append(dla_dim)
        layer_max_grads.append(chosen_grad)
        layer_times.append(dt)
        print(
            f"Layer {layer + 1:2d}/{max_layers} | Added: {chosen_label:10s} "
            f"(|grad|={chosen_grad:.4f}) | Energy: {best_energy:.6f} | "
            f"dim(DLA)={dla_dim} | Time: {dt:.2f}s"
        )

    @qml.qnode(dev, interface="autograd")
    def state_qnode(weights):
        prepare_init()
        for op_k, w_k in zip(selected_ops, weights):
            _apply_pauli_exp(op_k, w_k)
        return qml.state()

    state = onp.asarray(state_qnode(params))
    probs = onp.abs(state) ** 2
    best_bitstring = format(int(onp.argmax(probs)), f"0{n_qubits}b")

    metrics = {
        "pool_dla_dim": pool_dla_dim,
        "layer_energies": layer_energies,
        "layer_dla_dims": layer_dla_dims,
        "layer_max_grads": layer_max_grads,
        "layer_times": layer_times,
    }
    return selected_labels, params, best_energy, energy_history, best_bitstring, metrics


def run_ceo_adapt_vqe(
    cost_H,
    n_qubits: int,
    max_layers: int = 8,
    grad_tol: float = 1e-3,
    lr: float = 0.1,
    epochs_per_step: int = 40,
    optimizer_name: str = "adam",
    gradient_method: str = "adjoint",
    device_name: str = "auto",
    init_state: list = None,
    compute_dla: bool = True,
    dla_weight: float = 0.0,
):
    """Run CEO-ADAPT-VQE using the Coupled Exchange Operator (CEO) pool."""
    return run_adapt_vqe(
        cost_H=cost_H,
        n_qubits=n_qubits,
        max_layers=max_layers,
        grad_tol=grad_tol,
        lr=lr,
        epochs_per_step=epochs_per_step,
        optimizer_name=optimizer_name,
        gradient_method=gradient_method,
        device_name=device_name,
        init_state=init_state,
        pool=build_ceo_pool(n_qubits),
        method_name=f"DLA-CEO-ADAPT (c={dla_weight})" if dla_weight != 0.0 else "CEO-ADAPT-VQE",
        compute_dla=compute_dla,
        dla_weight=dla_weight,
    )
