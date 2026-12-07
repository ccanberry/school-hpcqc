# examples/simple_adapt_vqe_example.py
import os
import sys
import numpy as np
import pennylane as qml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from core.adapt_vqe import run_adapt_vqe


def main():
    coeffs = [-0.5, 0.5, 0.5, -0.2]
    obs = [
        qml.PauliZ(0) @ qml.PauliZ(1),
        qml.PauliX(0),
        qml.PauliX(1),
        qml.PauliZ(0),
    ]
    H = qml.Hamiltonian(coeffs, obs)

    exact_eigs = np.linalg.eigvalsh(qml.matrix(H))
    exact_ground = float(np.min(exact_eigs))

    selected_ops, _, best_energy, energy_history, best_bitstring, metrics = run_adapt_vqe(
        cost_H=H,
        n_qubits=2,
        max_layers=6,
        grad_tol=1e-3,
        lr=0.1,
        epochs_per_step=40,
        optimizer_name="adam",
        gradient_method="adjoint",
        device_name="auto",
    )

    print(f"\nSelected operators:  {selected_ops}")
    print(f"Exact ground energy: {exact_ground:.6f}")
    print(f"ADAPT-VQE energy:    {best_energy:.6f}")
    print(f"Absolute error:      {abs(best_energy - exact_ground):.6e}")
    print(f"Most likely state:   |{best_bitstring}>")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    layers = list(range(1, len(metrics["layer_energies"]) + 1))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # 1. Energy vs ADAPT layer
    axes[0].plot(layers, metrics["layer_energies"], marker="o", label="ADAPT-VQE")
    axes[0].axhline(exact_ground, color="r", linestyle="--", label=f"Exact ({exact_ground:.4f})")
    axes[0].set_title("Energy vs. ADAPT Layer")
    axes[0].set_xlabel("ADAPT Layer")
    axes[0].set_ylabel("Energy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # 2. dim(DLA) vs ADAPT layer
    axes[1].plot(layers, metrics["layer_dla_dims"], marker="s", color="tab:green", label="Ansatz dim(DLA)")
    if metrics["pool_dla_dim"] is not None:
        axes[1].axhline(metrics["pool_dla_dim"], color="gray", linestyle="--", label=f"Pool dim(DLA) ({metrics['pool_dla_dim']})")
    axes[1].set_title("dim(DLA) vs. ADAPT Layer")
    axes[1].set_xlabel("ADAPT Layer")
    axes[1].set_ylabel("dim(DLA)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # 3. Max pool gradient & optimization curve
    axes[2].semilogy(layers, metrics["layer_max_grads"], marker="^", color="tab:orange", label="Max |grad|")
    axes[2].set_title("Max Pool Gradient vs. ADAPT Layer")
    axes[2].set_xlabel("ADAPT Layer")
    axes[2].set_ylabel("Max |grad| (log scale)")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    out_dir = os.path.join(os.path.dirname(__file__), "..", "results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.abspath(os.path.join(out_dir, "adapt_vqe_summary.png"))
    plt.savefig(out_path, dpi=150)
    print(f"Saved summary plot to: {out_path}")


if __name__ == "__main__":
    main()
