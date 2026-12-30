"""QuantumNAS (Wang et al. 2022, arXiv:2107.10845) with torchquantum (mit-han-lab, pinned commit, see README).

Noiseless VQE version of the official pipeline (torchquantum.algorithm.quantumnas + old_examples/QuantumNAS):
  1. SuperCircuit training: super layer `u3cu3_s0` (U3 + CU3 blocks, front sharing); each step samples a random
     subcircuit (ArchSampler, plain strategy) and takes one Adam step on <H> (weight sharing).
  2. Evolutionary search over genes (arch_space = per-layer op counts + number of blocks), ported from the
     official notebook's EvolutionarySearcher (parents / mutation / crossover); score = -<H> with inherited weights.
  3. Fine-tune the best subcircuit, then magnitude pruning of rotation angles (0.1 -> 0.5 of the active angles,
     polynomial schedule as in the official config), continuing training with the mask.
  4. Export with tq2qiskit (gates with |angle| < 1e-4 removed), transpile to rx, ry, rz, cx.
Budget split of `budget_evals` (energy forwards): 40 % SuperCircuit, 20 % search, 25 % fine-tune, 15 % pruning.
The QuantumNAS noise-adaptive parts (noise model, qubit mapping) are not used (noiseless study).
"""
import os
import random
import sys
import time
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "_common"))
import taskio  # noqa: E402

if len(sys.argv) > 1 and not taskio.wants_gpu(taskio.load(sys.argv[1])):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # device: cpu (torchquantum opens the graphics card by itself, even if nothing runs there)
warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torchquantum as tq  # noqa: E402
import torchquantum.functional as tqf  # noqa: E402
from qiskit import qasm2, transpile  # noqa: E402
from torchquantum.algorithm.quantumnas.super_layers import super_layer_name_dict  # noqa: E402
from torchquantum.algorithm.quantumnas.super_utils import ArchSampler  # noqa: E402
from torchquantum.plugin import tq2qiskit  # noqa: E402

PAULI = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]),
         "Z": np.diag([1.0, -1.0])}


def dense_h(task):
    """Dense H in torchquantum's state ordering (wire 0 = most significant, i.e. the first tensor axis)."""
    n = task["n_qubits"]
    H = np.zeros((2 ** n, 2 ** n), dtype=complex)
    for ops, wires, c in taskio.terms_sparse(task):
        word = ["I"] * n
        for o, w in zip(ops, wires):
            word[w] = o
        M = np.array([[1.0]])
        for o in word:
            M = np.kron(M, PAULI[o])
        H += c * M
    return torch.tensor(H, dtype=torch.complex64)


class Model(torch.nn.Module):
    def __init__(self, n, n_blocks):
        super().__init__()
        self.n = n
        self.arch = {"n_wires": n, "n_blocks": n_blocks, "n_layers_per_block": 2, "n_front_share_blocks": 1,
                     "n_front_share_wires": 1, "n_front_share_ops": 1}
        self.q_layer = super_layer_name_dict["u3cu3_s0"](self.arch)

    @property
    def arch_space(self):                      # as in the official example model
        space = [layer.arch_space for layer in self.q_layer.super_layers_all]
        space.append(list(range(self.q_layer.n_front_share_blocks, self.q_layer.n_blocks + 1)))
        return space

    def set_sample_arch(self, gene):
        self.q_layer.set_sample_arch(gene)


class Evolution:
    """Port of the official notebook's EvolutionarySearcher (score is maximised)."""

    def __init__(self, choices, score, parents=4, mutations=8, crossovers=8, mutation_prob=0.5):
        self.choices, self.score = choices, score
        self.parents, self.mutations, self.crossovers, self.p = parents, mutations, crossovers, mutation_prob

    def sample(self):
        return [random.choice(c) for c in self.choices]

    def mutate(self, g):
        return [random.choice(self.choices[i]) if np.random.uniform() < self.p else g[i] for i in range(len(g))]

    def crossover(self, a, b):
        return [a[i] if np.random.uniform() < 0.5 else b[i] for i in range(len(a))]

    def run(self, n_iter):
        pop = [self.sample() for _ in range(self.parents + self.mutations + self.crossovers)]
        best, best_s = None, -np.inf
        for _ in range(n_iter):
            scores = [self.score(g) for g in pop]
            order = np.argsort(-np.array(scores))[: self.parents]
            if scores[order[0]] > best_s:
                best, best_s = pop[order[0]], scores[order[0]]
            par = [pop[i] for i in order]
            pop = par + [self.mutate(random.choice(par)) for _ in range(self.mutations)] + \
                [self.crossover(*random.sample(par, 2)) for _ in range(self.crossovers)]
        return best, best_s


def main(task_path, out_path):
    t0 = time.time()
    task = taskio.load(task_path)
    n = task["n_qubits"]
    seed = int(task["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    dev = taskio.torch_device(task)
    H = dense_h(task).to(dev)
    bits = taskio.start_bits(task)
    B = int(task["budget_evals"])
    model = Model(n, n_blocks=int(task.get("n_blocks") or 4)).to(dev)
    count = {"fwd": 0, "units": 0}
    angles = lambda g: 3 * sum(g[: 2 * g[-1]])  # noqa: E731  (U3 and CU3 have 3 angles each; g[-1] = number of blocks, two layers per block)

    def energy(gene):
        count["fwd"] += 1
        count["units"] += 1 + (2 * angles(gene) if torch.is_grad_enabled() else 0)
        model.set_sample_arch(gene)
        qdev = tq.QuantumDevice(n_wires=n, bsz=1, device=dev)
        if bits is None:
            for q in range(n):
                tqf.hadamard(qdev, wires=q)
        else:
            for q in bits:
                tqf.x(qdev, wires=q)
        model.q_layer(qdev)
        psi = qdev.get_states_1d()[0]
        return torch.real(torch.vdot(psi, H @ psi))

    hist = []
    # 1. SuperCircuit training
    sampler = ArchSampler(model, strategy={"name": "plain"}, n_layers_per_block=2)
    if task.get("slopes") == "measured":  # budget in measured values: energy 1, every slope 2; 80 % of the passes need slopes
        state = random.getstate(), np.random.get_state()
        mean = float(np.mean([angles(sampler.get_uniform_sample_arch()) for _ in range(2000)]))
        random.setstate(state[0])
        np.random.set_state(state[1])
        B = int(B / (0.2 + 0.8 * (1 + 2 * mean)))
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(int(0.4 * B)):
        e = energy(sampler.get_uniform_sample_arch())
        opt.zero_grad()
        e.backward()
        opt.step()
        hist.append(float(e))
    # 2. evolutionary search with inherited weights
    with torch.no_grad():
        evo = Evolution(model.arch_space, lambda g: -float(energy(g)))
        gene, _ = evo.run(max(1, int(0.2 * B) // 20))
    # 3. fine-tune the chosen subcircuit
    opt = torch.optim.Adam(model.parameters(), lr=0.02)
    seen = {}
    for _ in range(int(0.25 * B)):
        e = energy(gene)
        opt.zero_grad()
        e.backward()
        for name, prm in model.named_parameters():
            if prm.grad is not None:
                seen[name] = seen.get(name, torch.zeros_like(prm, dtype=torch.bool)) | (prm.grad.abs() > 0)
        opt.step()
        hist.append(float(e))
    # 4. magnitude pruning of active angles (polynomial schedule 0.1 -> 0.5), training continues with the mask
    params = dict(model.named_parameters())
    masks = {k: torch.ones_like(params[k], dtype=torch.bool) for k in seen}
    steps = max(1, int(0.15 * B))
    for t in range(steps):
        amount = 0.5 + (0.1 - 0.5) * (1 - t / steps) ** 3
        with torch.no_grad():
            vals = torch.cat([((params[k] + np.pi) % (2 * np.pi) - np.pi).abs()[seen[k]] for k in seen])
            if len(vals):
                thr = torch.quantile(vals, amount)
                for k in seen:
                    wrapped = ((params[k] + np.pi) % (2 * np.pi) - np.pi).abs()
                    masks[k] &= ~(seen[k] & (wrapped <= thr))
                    params[k].mul_(masks[k])
        e = energy(gene)
        opt.zero_grad()
        e.backward()
        for k in seen:
            if params[k].grad is not None:
                params[k].grad.mul_(masks[k])
        opt.step()
        with torch.no_grad():
            for k in seen:
                params[k].mul_(masks[k])
        hist.append(float(e))
    with torch.no_grad():
        E = float(energy(gene))
        model.set_sample_arch(gene)
        circ = tq2qiskit(tq.QuantumDevice(n_wires=n, bsz=1, device=dev), model.q_layer, remove_ops=True, remove_ops_thres=1e-4)
    body = transpile(circ, basis_gates=["rx", "ry", "rz", "cx"], optimization_level=1)
    pruned = sum(int((~m).sum()) for m in masks.values())
    active = sum(int(s.sum()) for s in seen.values())
    taskio.save(out_path, qasm2.dumps(body), E, hist, count["fwd"], t0, device=str(dev), units=count["units"],
                notes=f"gene={gene} pruned {pruned}/{active} active angles; forward passes (each with backward "
                      f"in training) = evaluations")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
