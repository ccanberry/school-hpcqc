# examples/simple_vqe_example.py
import os
import sys
import numpy as np
import pennylane as qml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from core.vqe import run_vqe


def main():
    # 2-qubit Ising / H2-style toy Hamiltonian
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

    _, best_energy, cost_history, epoch_times, best_bitstring = run_vqe(
        cost_H=H,
        n_qubits=2,
        layers=2,
        lr=0.1,
        epochs=60,
        optimizer_name="adam",
        ansatz="strongly_entangling",
        gradient_method="adjoint",
        device_name="auto",
    )

    print(f"\nExact ground energy: {exact_ground:.6f}")
    print(f"VQE best energy:     {best_energy:.6f}")
    print(f"Absolute error:      {abs(best_energy - exact_ground):.6e}")
    print(f"Most likely state:   |{best_bitstring}>")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = list(range(1, len(cost_history) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].plot(epochs, cost_history, label="VQE")
    axes[0].axhline(exact_ground, color="r", linestyle="--", label=f"Exact ({exact_ground:.4f})")
    axes[0].set_title("VQE Energy vs. Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Energy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, epoch_times, color="tab:purple", label="Epoch time")
    axes[1].set_title("VQE Time per Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Time (s)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    out_dir = os.path.join(os.path.dirname(__file__), "..", "results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.abspath(os.path.join(out_dir, "vqe_summary.png"))
    plt.savefig(out_path, dpi=150)
    print(f"Saved summary plot to: {out_path}")


if __name__ == "__main__":
    main()
