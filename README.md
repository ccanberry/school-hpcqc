# hpcqc

hpcqc is a Python benchmark and experimentation suite for high-performance quantum computing workflows, with emphasis on QUBO/QAOA-style optimization and resource analysis. The repository combines algorithmic core modules, benchmarking scripts, and diagnostics to compare runtime and hardware usage behavior. It targets research and engineering iteration on GPU-accelerated quantum/classical pipelines.

## Tech Stack

- Language: Python 3.10+
- Package/build: pyproject.toml + uv
- Numerical/ML: NumPy, JAX, Optax
- Quantum: PennyLane, PennyLane-Lightning-GPU, cuStateVec
- Visualization: Matplotlib

## Project Structure

- core/: Core optimization and algorithm implementations
- benchmarks/: Benchmark runners and performance experiments
- utils/: Shared helpers and analysis utilities
- examples/: Example scripts and sample usage
- results/: Generated benchmark outputs and reports
- pyproject.toml: Project metadata and dependencies
- uv.lock: Locked dependency resolution

## Setup

### Prerequisites

- Python 3.10+
- uv installed (`pip install uv`)
- CUDA-capable environment for GPU backends (optional but recommended)

### Install Dependencies

```bash
uv sync
```

### Run Example / Benchmarks

```bash
uv run python benchmarks/benchmark.py
uv run python debug_qubo.py
```

### Run Tests

```bash
uv run pytest -q
```

## Notes

- The `results/` directory is treated as generated output and ignored by default.
- Modular architecture notes are documented in `MODULAR_ARCHITECTURE.md` and `UNIFIED_SYSTEM_README.md`.
