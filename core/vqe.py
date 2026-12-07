# core/vqe.py
import time
import pennylane as qml
from pennylane import numpy as np
import numpy as onp


def _select_device(device_name: str, n_qubits: int):
    """Select a PennyLane device with automatic fallback."""
    if device_name == "auto":
        for candidate in ("lightning.gpu", "lightning.qubit", "default.qubit"):
            try:
                return qml.device(candidate, wires=n_qubits), candidate
            except Exception:
                continue
        return qml.device("default.qubit", wires=n_qubits), "default.qubit"

    try:
        return qml.device(device_name, wires=n_qubits), device_name
    except Exception:
        return qml.device("default.qubit", wires=n_qubits), "default.qubit"


def _build_optimizer(optimizer_name: str, lr: float):
    """Create a PennyLane optimizer by name."""
    name = optimizer_name.lower()
    if name == "adam":
        return qml.AdamOptimizer(stepsize=lr)
    if name in ("sgd", "gd", "gradient_descent"):
        return qml.GradientDescentOptimizer(stepsize=lr)
    raise ValueError(f"Unknown optimizer_name: {optimizer_name}. Supported: 'adam', 'sgd'.")


def run_vqe(
    cost_H,
    n_qubits: int,
    layers: int = 2,
    lr: float = 0.05,
    epochs: int = 100,
    optimizer_name: str = "adam",
    ansatz: str = "strongly_entangling",
    gradient_method: str = "adjoint",
    device_name: str = "auto",
    seed: int = 42,
):
    """
    Run Variational Quantum Eigensolver (VQE) to minimize <psi(theta)|cost_H|psi(theta)>.

    Returns:
        (best_params, best_energy, cost_history, epoch_times, best_bitstring)
    """
    rng = onp.random.default_rng(seed)

    print(f"Step 0: Selecting quantum device (requested='{device_name}', n_qubits={n_qubits})...")
    dev, device_used = _select_device(device_name, n_qubits)
    print(f"        -> Using device: {device_used}")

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

    ansatz_key = ansatz.lower()
    if ansatz_key == "strongly_entangling":
        shape = qml.StronglyEntanglingLayers.shape(n_layers=layers, n_wires=n_qubits)
    elif ansatz_key == "basic_entangler":
        shape = qml.BasicEntanglerLayers.shape(n_layers=layers, n_wires=n_qubits)
    else:
        raise ValueError(f"Unknown ansatz: {ansatz}. Supported: 'strongly_entangling', 'basic_entangler'.")

    print(f"Step 1: Building ansatz '{ansatz_key}' with {layers} layers -> parameter shape {shape}")

    def apply_ansatz(weights):
        if ansatz_key == "strongly_entangling":
            qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        else:
            qml.BasicEntanglerLayers(weights, wires=range(n_qubits))

    @qml.qnode(dev, interface="autograd", diff_method=diff_method)
    def cost_qnode(weights):
        apply_ansatz(weights)
        return qml.expval(cost_H)

    @qml.qnode(dev, interface="autograd")
    def state_qnode(weights):
        apply_ansatz(weights)
        return qml.state()

    print(f"Step 2: Defining cost QNode (diff_method='{diff_method}') and state QNode")
    params = np.array(rng.uniform(0, 2 * onp.pi, size=shape), requires_grad=True)
    print(f"Step 3: Initializing {params.size} variational parameters uniformly in [0, 2π) (seed={seed})")
    opt = _build_optimizer(optimizer_name, lr)
    print(f"Step 4: Starting '{optimizer_name}' optimization loop for {epochs} epochs (lr={lr})")

    cost_history = []
    epoch_times = []
    best_energy = float("inf")
    best_params = params.copy()

    for epoch in range(epochs):
        t0 = time.perf_counter()
        params, energy = opt.step_and_cost(cost_qnode, params)
        dt = time.perf_counter() - t0

        energy_val = float(energy)
        cost_history.append(energy_val)
        epoch_times.append(dt)

        if energy_val < best_energy:
            best_energy = energy_val
            best_params = params.copy()

        if (epoch + 1) % max(1, epochs // 5) == 0 or epoch == 0 or epoch == epochs - 1:
            print(f"Epoch {epoch + 1:3d}/{epochs} | Energy: {energy_val:.6f} | Best: {best_energy:.6f}")

    print("Step 5: Evaluating final quantum state |ψ(θ_best)> to extract most likely bitstring")
    state = onp.asarray(state_qnode(best_params))
    probs = onp.abs(state) ** 2
    best_idx = int(onp.argmax(probs))
    best_bitstring = format(best_idx, f"0{n_qubits}b")
    print(f"        -> Most likely basis state: |{best_bitstring}> (prob={probs[best_idx]:.4f})")

    return best_params, best_energy, cost_history, epoch_times, best_bitstring
