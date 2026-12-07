# examples/compare_vqe_adapt.py
import argparse
import os
import sys
import numpy as np
import pennylane as qml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from core.vqe import run_vqe
from core.adapt_vqe import run_adapt_vqe, run_ceo_adapt_vqe


def build_h2_hamiltonian():
    """4-qubit H2 molecule Hamiltonian (STO-3G, R=0.74 A, Jordan-Wigner)."""
    coeffs = [
        -0.09706626816762845,
        0.17141282644776892,
        0.17141282644776892,
        -0.22343153690813566,
        -0.22343153690813566,
        0.16868898170361213,
        0.12062523483390425,
        0.16592785033770352,
        0.16592785033770352,
        0.12062523483390425,
        0.174412876122616,
        -0.045302615503799284,
        0.045302615503799284,
        0.045302615503799284,
        -0.045302615503799284,
    ]
    obs = [
        qml.Identity(0),
        qml.PauliZ(0),
        qml.PauliZ(1),
        qml.PauliZ(2),
        qml.PauliZ(3),
        qml.PauliZ(0) @ qml.PauliZ(1),
        qml.PauliZ(0) @ qml.PauliZ(2),
        qml.PauliZ(0) @ qml.PauliZ(3),
        qml.PauliZ(1) @ qml.PauliZ(2),
        qml.PauliZ(1) @ qml.PauliZ(3),
        qml.PauliZ(2) @ qml.PauliZ(3),
        qml.PauliX(0) @ qml.PauliX(1) @ qml.PauliY(2) @ qml.PauliY(3),
        qml.PauliX(0) @ qml.PauliY(1) @ qml.PauliY(2) @ qml.PauliX(3),
        qml.PauliY(0) @ qml.PauliX(1) @ qml.PauliX(2) @ qml.PauliY(3),
        qml.PauliY(0) @ qml.PauliY(1) @ qml.PauliX(2) @ qml.PauliX(3),
    ]
    return qml.Hamiltonian(coeffs, obs), 4


def build_tfim_hamiltonian(n_qubits: int = 4, h: float = 0.5):
    """4-qubit Transverse-Field Ising Model: H = -sum Z_i Z_{i+1} - h sum X_i."""
    coeffs = []
    obs = []
    for i in range(n_qubits - 1):
        coeffs.append(-1.0)
        obs.append(qml.PauliZ(i) @ qml.PauliZ(i + 1))
    for i in range(n_qubits):
        coeffs.append(-h)
        obs.append(qml.PauliX(i))
    return qml.Hamiltonian(coeffs, obs), n_qubits


def build_heisenberg_hamiltonian(n_qubits: int = 6, delta: float = 1.5):
    """6-qubit Heisenberg XXZ chain: H = sum (X_i X_{i+1} + Y_i Y_{i+1} + delta Z_i Z_{i+1})."""
    coeffs = []
    obs = []
    for i in range(n_qubits - 1):
        coeffs.extend([1.0, 1.0, delta])
        obs.extend([
            qml.PauliX(i) @ qml.PauliX(i + 1),
            qml.PauliY(i) @ qml.PauliY(i + 1),
            qml.PauliZ(i) @ qml.PauliZ(i + 1),
        ])
    return qml.Hamiltonian(coeffs, obs), n_qubits


def get_hamiltonian(molecule: str):
    key = molecule.strip().lower()
    if key == "h2":
        return build_h2_hamiltonian()
    if key == "tfim":
        return build_tfim_hamiltonian(n_qubits=4, h=0.5)
    if key == "heisenberg":
        return build_heisenberg_hamiltonian(n_qubits=6, delta=1.5)
    if key == "heisenberg_8q":
        return build_heisenberg_hamiltonian(n_qubits=8, delta=1.5)
    raise ValueError(f"Unknown molecule '{molecule}'. Supported: H2, TFIM, HEISENBERG, HEISENBERG_8Q.")


def main():
    parser = argparse.ArgumentParser(description="Compare VQE and ADAPT-VQE.")
    parser.add_argument("--molecule", type=str, default="H2", help="Molecule/system: H2, TFIM, or HEISENBERG (default: H2)")
    parser.add_argument("--steps", type=int, default=10, help="Number of ADAPT-VQE layers (and default VQE epochs) (default: 10)")
    parser.add_argument("--vqe-epochs", type=int, default=None, help="Number of VQE epochs (defaults to --steps)")
    parser.add_argument("--adapt-epochs", type=int, default=20, help="Optimization epochs per ADAPT-VQE layer (default: 20)")
    parser.add_argument("--lr", type=float, default=0.1, help="Optimizer step size / learning rate (default: 0.1)")
    parser.add_argument("--vqe", action="store_true", help="Run standard VQE")
    parser.add_argument("--adapt-vqe", action="store_true", help="Run ADAPT-VQE")
    parser.add_argument("--adapt-ceo", action="store_true", help="Run CEO-ADAPT-VQE")
    parser.add_argument("--adapt-ceo-dla", action="store_true", help="Run DLA-weighted CEO-ADAPT-VQE")
    parser.add_argument("--dla-weight", type=float, default=0.5, help="Weight c for dim(DLA) increase in DLA-CEO-ADAPT (default: 0.5)")
    parser.add_argument("--dla", action=argparse.BooleanOptionalAction, default=True, help="Compute dim(DLA) (--dla / --no-dla, default: --dla)")
    args = parser.parse_args()

    # If none of the method flags are specified, run all four
    run_all = not (args.vqe or args.adapt_vqe or args.adapt_ceo or args.adapt_ceo_dla)
    do_vqe = args.vqe or run_all
    do_adapt = args.adapt_vqe or run_all
    do_ceo = args.adapt_ceo or run_all
    do_ceo_dla = args.adapt_ceo_dla or run_all

    H, n_qubits = get_hamiltonian(args.molecule)
    steps = args.steps
    vqe_epochs = args.vqe_epochs if args.vqe_epochs is not None else steps
    adapt_epochs = args.adapt_epochs
    lr = args.lr

    exact_ground = float(np.min(np.linalg.eigvalsh(qml.matrix(H))))
    print(f"Molecule: {args.molecule.upper()} ({n_qubits} qubits) | VQE epochs: {vqe_epochs} | ADAPT layers: {steps} (epochs/layer: {adapt_epochs}) | lr: {lr}")
    print(f"Exact ground energy: {exact_ground:.6f}\n")

    # 1. Run standard VQE
    vqe_res = None
    if do_vqe:
        vqe_res = run_vqe(
            cost_H=H,
            n_qubits=n_qubits,
            layers=2,
            lr=lr,
            epochs=vqe_epochs,
            optimizer_name="adam",
            ansatz="strongly_entangling",
            gradient_method="adjoint",
            device_name="auto",
        )
        print()

    init_state = [i % 2 for i in range(n_qubits)] if "heisenberg" in args.molecule.strip().lower() else None

    # 2. Run ADAPT-VQE
    adapt_res = None
    if do_adapt:
        adapt_res = run_adapt_vqe(
            cost_H=H,
            n_qubits=n_qubits,
            max_layers=steps,
            grad_tol=1e-8,
            lr=lr,
            epochs_per_step=adapt_epochs,
            optimizer_name="adam",
            gradient_method="adjoint",
            device_name="auto",
            init_state=init_state,
            compute_dla=args.dla,
        )
        print()

    # 3. Run CEO-ADAPT-VQE
    ceo_res = None
    if do_ceo:
        ceo_res = run_ceo_adapt_vqe(
            cost_H=H,
            n_qubits=n_qubits,
            max_layers=steps,
            grad_tol=1e-8,
            lr=lr,
            epochs_per_step=adapt_epochs,
            optimizer_name="adam",
            gradient_method="adjoint",
            device_name="auto",
            init_state=init_state,
            compute_dla=args.dla,
        )
        print()

    # 4. Run DLA-weighted CEO-ADAPT-VQE
    ceo_dla_res = None
    if do_ceo_dla:
        ceo_dla_res = run_ceo_adapt_vqe(
            cost_H=H,
            n_qubits=n_qubits,
            max_layers=steps,
            grad_tol=1e-8,
            lr=lr,
            epochs_per_step=adapt_epochs,
            optimizer_name="adam",
            gradient_method="adjoint",
            device_name="auto",
            init_state=init_state,
            compute_dla=args.dla,
            dla_weight=args.dla_weight,
        )

    print("\n--- Summary ---")
    print(f"Exact ground: {exact_ground:.6f}")
    if vqe_res is not None:
        _, vqe_best, _, vqe_times, vqe_bits = vqe_res
        print(f"VQE best:     {vqe_best:.6f} | total time: {sum(vqe_times):.3f}s | state: |{vqe_bits}>")
    if adapt_res is not None:
        _, _, adapt_best, _, adapt_bits, adapt_metrics = adapt_res
        print(
            f"ADAPT-VQE:    {adapt_best:.6f} | total time: {sum(adapt_metrics['layer_times']):.3f}s "
            f"| final dim(DLA): {adapt_metrics['layer_dla_dims'][-1]} | state: |{adapt_bits}>"
        )
    if ceo_res is not None:
        _, _, ceo_best, _, ceo_bits, ceo_metrics = ceo_res
        print(
            f"CEO-ADAPT:    {ceo_best:.6f} | total time: {sum(ceo_metrics['layer_times']):.3f}s "
            f"| final dim(DLA): {ceo_metrics['layer_dla_dims'][-1]} | state: |{ceo_bits}>"
        )
    if ceo_dla_res is not None:
        _, _, cd_best, _, cd_bits, cd_metrics = ceo_dla_res
        print(
            f"DLA-CEO (c={args.dla_weight}): {cd_best:.6f} | total time: {sum(cd_metrics['layer_times']):.3f}s "
            f"| final dim(DLA): {cd_metrics['layer_dla_dims'][-1]} | state: |{cd_bits}>"
        )

    # Print final circuits
    from core.adapt_vqe import build_pauli_pool, build_ceo_pool, _apply_pauli_exp

    dev_draw = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev_draw)
    def vqe_draw(weights):
        qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        return qml.expval(H)

    pool_map = dict(build_pauli_pool(n_qubits))
    ceo_pool_map = dict(build_ceo_pool(n_qubits))

    @qml.qnode(dev_draw)
    def adapt_draw(weights):
        if init_state is not None:
            qml.BasisState(np.array(init_state, dtype=int), wires=range(n_qubits))
        else:
            for w in range(n_qubits):
                qml.Hadamard(wires=w)
        for label, w_k in zip(adapt_ops, weights):
            _apply_pauli_exp(pool_map[label], w_k)
        return qml.expval(H)

    @qml.qnode(dev_draw)
    def ceo_draw(weights):
        if init_state is not None:
            qml.BasisState(np.array(init_state, dtype=int), wires=range(n_qubits))
        else:
            for w in range(n_qubits):
                qml.Hadamard(wires=w)
        for label, w_k in zip(ceo_ops, weights):
            _apply_pauli_exp(ceo_pool_map[label], w_k)
        return qml.expval(H)

    @qml.qnode(dev_draw)
    def ceo_dla_draw(weights):
        if init_state is not None:
            qml.BasisState(np.array(init_state, dtype=int), wires=range(n_qubits))
        else:
            for w in range(n_qubits):
                qml.Hadamard(wires=w)
        for label, w_k in zip(ceo_dla_ops, weights):
            _apply_pauli_exp(ceo_pool_map[label], w_k)
        return qml.expval(H)

    draw_items = []
    if vqe_res is not None:
        vqe_params, _, vqe_energies, vqe_times, _ = vqe_res
        print("\n--- Final VQE Circuit ---")
        print(qml.draw(vqe_draw)(vqe_params))
        draw_items.append((vqe_draw, vqe_params, "Final VQE Circuit"))
    if adapt_res is not None:
        adapt_ops, adapt_params, _, _, _, adapt_metrics = adapt_res
        print("\n--- Final ADAPT-VQE Circuit ---")
        print(qml.draw(adapt_draw)(adapt_params))
        draw_items.append((adapt_draw, adapt_params, "Final ADAPT-VQE Circuit"))
    if ceo_res is not None:
        ceo_ops, ceo_params, _, _, _, ceo_metrics = ceo_res
        print("\n--- Final CEO-ADAPT-VQE Circuit ---")
        print(qml.draw(ceo_draw)(ceo_params))
        draw_items.append((ceo_draw, ceo_params, "Final CEO-ADAPT-VQE Circuit"))
    if ceo_dla_res is not None:
        ceo_dla_ops, ceo_dla_params, _, _, _, ceo_dla_metrics = ceo_dla_res
        print(f"\n--- Final DLA-CEO-ADAPT (c={args.dla_weight}) Circuit ---")
        print(qml.draw(ceo_dla_draw)(ceo_dla_params))
        draw_items.append((ceo_dla_draw, ceo_dla_params, f"Final DLA-CEO (c={args.dla_weight}) Circuit"))

    # 3. Plot comparison + final circuits in one PNG
    import io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec

    fig = plt.figure(figsize=(18, 10))
    gs = gridspec.GridSpec(2, 12, figure=fig, height_ratios=[1, 1.15])

    ax0 = fig.add_subplot(gs[0, 0:4])
    ax1 = fig.add_subplot(gs[0, 4:8])
    ax2 = fig.add_subplot(gs[0, 8:12])

    # Panel 1: Energy
    if vqe_res is not None:
        x_vqe = list(range(1, len(vqe_energies) + 1))
        ax0.plot(x_vqe, vqe_energies, marker="o", label=f"VQE ({vqe_epochs} epochs)")
    if adapt_res is not None:
        x_adapt = list(range(1, len(adapt_metrics["layer_energies"]) + 1))
        ax0.plot(x_adapt, adapt_metrics["layer_energies"], marker="s", label=f"ADAPT-VQE ({steps} layers)")
    if ceo_res is not None:
        x_ceo = list(range(1, len(ceo_metrics["layer_energies"]) + 1))
        ax0.plot(x_ceo, ceo_metrics["layer_energies"], marker="^", label=f"CEO-ADAPT ({steps} layers)")
    if ceo_dla_res is not None:
        x_cd = list(range(1, len(ceo_dla_metrics["layer_energies"]) + 1))
        ax0.plot(x_cd, ceo_dla_metrics["layer_energies"], marker="D", label=f"DLA-CEO (c={args.dla_weight})")
    ax0.axhline(exact_ground, color="r", linestyle="--", label=f"Exact ({exact_ground:.4f})")
    ax0.set_title("Energy vs. Step")
    ax0.set_xlabel("Step")
    ax0.set_ylabel("Energy")
    ax0.legend()
    ax0.grid(True, alpha=0.3)

    # Panel 2: dim(DLA)
    if adapt_res is not None and any(d is not None for d in adapt_metrics["layer_dla_dims"]):
        ax1.plot(x_adapt, adapt_metrics["layer_dla_dims"], marker="s", color="tab:green", label="ADAPT-VQE dim(DLA)")
        if adapt_metrics["pool_dla_dim"] is not None:
            ax1.axhline(adapt_metrics["pool_dla_dim"], color="gray", linestyle=":", label=f"Pool dim(DLA) ({adapt_metrics['pool_dla_dim']})")
    if ceo_res is not None and any(d is not None for d in ceo_metrics["layer_dla_dims"]):
        ax1.plot(x_ceo, ceo_metrics["layer_dla_dims"], marker="^", color="tab:orange", label="CEO-ADAPT dim(DLA)")
    if ceo_dla_res is not None and any(d is not None for d in ceo_dla_metrics["layer_dla_dims"]):
        ax1.plot(x_cd, ceo_dla_metrics["layer_dla_dims"], marker="D", color="tab:purple", label=f"DLA-CEO (c={args.dla_weight}) dim(DLA)")
    ax1.set_title("dim(DLA) vs. Step")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("dim(DLA)")
    if ax1.get_legend_handles_labels()[0]:
        ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Panel 3: Time per step
    if vqe_res is not None:
        ax2.plot(x_vqe, vqe_times, marker="o", label="VQE (s / epoch)")
    if adapt_res is not None:
        ax2.plot(x_adapt, adapt_metrics["layer_times"], marker="s", label="ADAPT-VQE (s / layer)")
    if ceo_res is not None:
        ax2.plot(x_ceo, ceo_metrics["layer_times"], marker="^", label="CEO-ADAPT (s / layer)")
    if ceo_dla_res is not None:
        ax2.plot(x_cd, ceo_dla_metrics["layer_times"], marker="D", label=f"DLA-CEO (c={args.dla_weight})")
    ax2.set_title("Time per Step")
    ax2.set_xlabel("Step")
    ax2.set_ylabel("Time (s)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Bottom panels: Final circuits rendered into the same PNG
    n_circs = len(draw_items)
    span = 12 // max(1, n_circs)
    for idx, (qnode_fn, q_params, title) in enumerate(draw_items):
        ax = fig.add_subplot(gs[1, idx * span : (idx + 1) * span])
        c_fig, _ = qml.draw_mpl(qnode_fn)(q_params)
        buf = io.BytesIO()
        c_fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        plt.close(c_fig)
        buf.seek(0)
        ax.imshow(plt.imread(buf))
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    out_dir = os.path.join(os.path.dirname(__file__), "..", "results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.abspath(os.path.join(out_dir, "vqe_vs_adapt_comparison.png"))
    plt.savefig(out_path, dpi=150)
    print(f"Saved comparison plot to: {out_path}")


if __name__ == "__main__":
    main()
