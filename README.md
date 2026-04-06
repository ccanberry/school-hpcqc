# hpcqc — HPC Quantum Computing Benchmark Suite

A research benchmark framework for evaluating QAOA (Quantum Approximate Optimization Algorithm) and VQE (Variational Quantum Eigensolver) performance across HPC hardware backends, optimization strategies, and problem formulations.

## Overview

`hpcqc` systematically benchmarks quantum circuit optimization by sweeping over:

- **Backends:** `default.qubit` (reference), `lightning.qubit` (CPU-optimized C++), `lightning.gpu` (NVIDIA CUDA via cuStateVec)
- **Optimization levels:** 5-tier hierarchy from vanilla PennyLane autograd up to JAX + JIT + VMAP evolutionary batching
- **Problems:** MaxCut, Travelling Salesman Problem (TSP), Variational Quantum Eigensolver (VQE)
- **Circuit parameters:** depth $p$, mixer type, gradient method, parameter initialization strategy
- **Resource profiling:** non-intrusive threaded CPU/GPU/memory monitoring throughout each run

## Repository Structure

```
hpcqc/
├── core/               # Core QAOA engine, optimizer hierarchy, resource monitor
├── benchmarks/         # Problem-specific implementations and cross-backend runner
│   ├── maxcut/         # MaxCut QUBO/Ising Hamiltonian + adapter
│   ├── tsp/            # TSP one-hot QUBO + constraint-preserving mixer adapter
│   └── vqe/            # VQE molecular benchmark (H₂, LiH, H₂O)
├── utils/              # Config loading, plotting helpers, cost analysis
├── scripts/            # Experiment orchestration, sweep runners, visualization
├── aux/                # Hardware diagnostics and resource usage analysis
├── results/            # JSON experiment outputs (maxcut, tsp, optimizers, device_test)
├── docs/               # LaTeX documentation
└── REPORT/             # Generated figures and reports
```

## Core Components

### Optimization Levels (`core/optim.py`)

| Level | Stack | Description |
|-------|-------|-------------|
| 0 | PennyLane autograd | Adam / SGD / SPSA via PennyLane optimizers |
| 1 | JAX interface | PennyLane optimizers with JAX backend |
| 2 | JAX + Optax | Adam, AdaGrad, and other Optax optimizers |
| 3 | JAX + Optax + JIT | Full JIT compilation with `fori_loop` for maximum throughput |
| 4 | JAX + Optax + VMAP | Vectorized batching of parameter sets with evolutionary selection and mutation |

### QAOA Engine (`core/qaoa.py`, `core/qaoa_runner.py`)

- Configurable via YAML: backend device, circuit depth, mixer, gradient method, init strategy, optimizer level
- Generic `ProblemAdapter` base class decouples problem definition from the runner
- Results serialized to JSON: cost history, epoch times, best bitstring, cut value, approximation ratio, resource traces

### Mixers (`core/mixers.py`)

- Standard X-mixer and XY-mixer
- `c_ring_tsp` and `c_constrained_xy_tsp`: constraint-preserving mixers that maintain one-hot encoding for TSP feasibility

### Resource Monitor (`core/resource_monitor.py`)

Thread-based monitor sampling CPU%, GPU%, and memory% throughout a run via `psutil` and `nvidia-smi`. Configurable via YAML; results embedded in each output JSON.

## Problems

### MaxCut (`benchmarks/maxcut/`)

Generates Erdős–Rényi random graphs, converts to QUBO, then to Ising Hamiltonian via the substitution $x_i \in \{0,1\} \mapsto z_i \in \{-1,+1\}$. Includes a greedy baseline for approximation ratio calculation.

**Default config:** 14 nodes, depth 30, XY mixer, adjoint gradient, heuristic initialization, `default.qubit`

### TSP (`benchmarks/tsp/`)

One-hot encoded TSP QUBO with penalty terms enforcing route validity. Optionally fixes the starting node (reducing variables from $n^2$ to $(n-1)^2$). Greedy nearest-neighbor baseline for solution quality comparison.

### VQE (`benchmarks/vqe/`)

Hardware-efficient ansatz for molecular ground state estimation. Supported molecules:

| Molecule | Qubits | Basis |
|----------|--------|-------|
| H₂ | 4 | STO-3G |
| LiH | 12 | STO-3G |
| H₂O | 14 | STO-3G |

Configurable entanglement pattern (circular/linear) and rotation gates.

## Scripts & Utilities

| Script | Purpose |
|--------|---------|
| `scripts/multiple_runner.py` | Sweep runner over seeds × epochs × node counts |
| `scripts/analyze_experiment.py` | Batch post-processing: cost plots, bitstring analysis, summary reports |
| `scripts/draw_comparision.py` | Overlay multiple JSON result files on a single figure |
| `scripts/plot_epoch_times.py` | Direct epoch-time comparison between two result files |
| `benchmarks/benchmark.py` | Raw cross-backend epoch time and resource measurement |
| `benchmarks/plot_all_backends_quantile_complexity.py` | Aggregate results by complexity quantile ($\text{depth} \times n^2$), plot epoch time / CPU / GPU per backend |

### Diagnostics (`aux/`)

| Script | Purpose |
|--------|---------|
| `aux/analyze_resource_usage.py` | Parse experiment JSON → CPU/GPU/memory statistics and plots |
| `aux/cpu_gpu_diagnostic.py` | Stress-test CPU cores; verify full resource access (useful for WSL/container environments) |
| `aux/memory_diagnostic.py` | Diagnose `psutil` memory reporting accuracy (flags WSL/VM discrepancies) |

## Installation

Requires Python ≥ 3.10 and a CUDA 12-compatible GPU for `lightning.gpu` benchmarks.

```bash
# Using uv (recommended)
uv sync

# Or pip
pip install -e .
```

Key dependencies: `pennylane`, `pennylane-lightning-gpu`, `jax[cuda12]`, `optax`, `jaxopt`, `custatevec-cu12`, `networkx`, `psutil`, `gputil`

## Running Benchmarks

### MaxCut

```bash
# Edit benchmarks/maxcut/configs/default.yaml to set parameters
python -m hpcqc.core.qaoa_runner --config benchmarks/maxcut/configs/default.yaml
```

### Cross-backend sweep

```bash
python benchmarks/benchmark.py
```

### Systematic scaling study

```bash
python scripts/multiple_runner.py
```

### Analyze results

```bash
python scripts/analyze_experiment.py --results-dir results/maxcut/my_experiment/
```

## Configuration

Experiments are controlled via YAML files. Key fields:

```yaml
device: default.qubit       # default.qubit | lightning.qubit | lightning.gpu
n_nodes: 14
depth: 30
mixer: xy                   # x | xy | c_ring_tsp | c_constrained_xy_tsp
gradient_method: adjoint    # parameter-shift | finite-diff | adjoint
init_strategy: heuristic    # uniform | random | heuristic | warm_start
opt_level: 2                # 0–4 (see Optimization Levels table)
optimizer: adam
epochs: 5
use_jax: true
```

## Results Format

Each run produces a JSON file capturing:

- Run metadata: backend, depth, mixer, optimizer, gradient method, device, opt level
- Performance: epoch times, cost history, best cost found
- Solution quality: best bitstring, cut value, approximation ratio vs. greedy baseline
- Resource usage: per-epoch CPU%, GPU%, memory% traces

## Research Questions Addressed

1. **Backend scaling:** How do epoch time and resource utilization scale with circuit depth ($p$) and problem size ($n$) across `default.qubit`, `lightning.qubit`, and `lightning.gpu`?
2. **Optimization overhead:** What wall-clock speedup does each JAX/JIT/VMAP level deliver relative to vanilla PennyLane autograd?
3. **Mixer and ansatz design:** How do mixer type and initialization strategy affect QAOA convergence and solution quality on constrained problems like TSP?
4. **Gradient method trade-offs:** How does adjoint differentiation compare to parameter-shift and finite-difference methods in runtime and accuracy?
5. **HPC utilization:** Do GPU backends saturate available hardware, and how does memory pressure scale with problem size?
