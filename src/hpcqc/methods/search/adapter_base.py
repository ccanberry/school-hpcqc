"""Adapter protocol for Family 4 methods (plan 5.2).

hpcqc writes task.json (n_qubits, Pauli terms [[coeff, "X0 Z1"], ...], start state, gate set, evaluation budget,
seed); runs `adapters/<m>/.venv/bin/python adapters/<m>/run_adapter.py task.json out.json`; reads out.json
(circuit as QASM2 or IR JSON, energy history, number of circuit evaluations, wall time) and re-evaluates the
circuit in the numpy engine (energy, gate-level DLA, metric rank). Training evaluations are logged as
`offline_cost` (not charged to the online budget).
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time

import numpy as np

from hpcqc import paths
from hpcqc.core.conventions import wire_bit
from hpcqc.core.policy import Candidate, Layer, Policy, State


def start_spec(psi0):
    """Basis index, "plus", or ValueError: the adapters can only prepare a basis state or |+>^n."""
    nz = np.flatnonzero(np.abs(psi0) > 1e-12)
    if nz.size == 1:
        return int(nz[0])
    if nz.size == len(psi0) and np.allclose(psi0, psi0[0]):
        return "plus"
    raise ValueError(
        "Family 4 adapters need a basis-state or |+>^n start; this problem's start state is neither "
        "(e.g. the feasible superposition of the one-hot ring-XY TSP)"
    )


def pauli_terms(H, n):
    out = []
    for c, x, z in H.terms:
        word = []
        for q in range(n):
            b = wire_bit(q, n)
            o = {(0, 0): None, (1, 0): "X", (1, 1): "Y", (0, 1): "Z"}[(bool(x & b), bool(z & b))]
            if o:
                word.append(f"{o}{q}")
        out.append([c, " ".join(word)])
    return out


class AdapterPolicy(Policy):
    """Run the official implementation through its adapter and re-evaluate the returned circuit."""

    dla_rule = "gate-level: rotations conjugated through later Clifford gates (plan 4.6)"
    defaults = dict(budget_evals=20000, seed=0, timeout_s=3600, gate_set="rx,ry,rz,cx", device="auto")

    def init_state(self, ctx):
        self.done_flag = False
        return State(ctx.problem)

    def hint_generators(self, ctx):
        from hpcqc.problems import pools as P

        n = ctx.problem.n
        return [P.single(n, f"{o}{q}") for q in range(n) for o in "XYZ"]

    def done(self, s, ctx):
        return (True, "adapter finished") if self.done_flag else (False, None)

    def propose(self, s, ctx):
        return [Candidate(self.name, [])]

    def select(self, s, cands, scores, ctx):
        return cands, None

    def adapter_dir(self):
        return str(paths.ADAPTERS / self.name)

    def is_set_up(self) -> bool:
        d = self.adapter_dir()
        py = os.path.join(d, ".venv", "bin", "python")
        return os.path.exists(py) and os.path.exists(os.path.join(d, "run_adapter.py"))

    def accept(self, s, chosen, ctx):
        from hpcqc.core.ir import from_qasm, gates_to_ops

        pr = ctx.problem
        d = self.adapter_dir()
        py = os.path.join(d, ".venv", "bin", "python")
        script = os.path.join(d, "run_adapter.py")
        self.done_flag = True
        if not self.is_set_up():  # a run without the official code would look like a result: fail instead
            raise RuntimeError(f"{self.name} is not set up: run adapters/{self.name}/setup.sh (see the README there)")
        with tempfile.TemporaryDirectory() as tmp:
            task = {
                "n_qubits": pr.n,
                "terms": pauli_terms(pr.H, pr.n),
                "offset": pr.offset,
                "start": start_spec(pr.psi0),
                "gate_set": self.p["gate_set"].split(","),
                "budget_evals": self.p["budget_evals"],
                "seed": self.p["seed"],
                "E0": pr.E0,
                "device": self.p["device"],
            }
            task.update({k: self.p[k] for k in self.spec.defaults})  # adapter-specific settings
            tj, oj = os.path.join(tmp, "task.json"), os.path.join(tmp, "out.json")
            json.dump(task, open(tj, "w", encoding="utf-8"))
            t0 = time.time()
            from hpcqc.core import progress

            progress.phase("external search (official code)", step=s.step + 1, budget=self.p.get("budget_evals"),
                           timeout_s=self.p["timeout_s"])
            proc = subprocess.run([py, script, tj, oj], capture_output=True, text=True, timeout=self.p["timeout_s"])
            if proc.returncode != 0 or not os.path.exists(oj):
                s.info["extra"] = {"adapter_error": proc.stderr[-2000:]}
                return s
            out = json.load(open(oj, encoding="utf-8"))
        gates, n, params = from_qasm(out["qasm"])
        ops = gates_to_ops(gates, pr.n)
        for op in ops:
            if op.param is not None:
                s.add_layer(Layer([(op.gen, 0, op.scale, 0.0)], [params[op.param]], op.gen.name, "gate"))
            else:
                s.add_layer(Layer([(op.gen, None, 1.0, 0.0)], [], op.gen.name, "gate"))
        s.trainable[:] = False
        s.refresh(ctx)
        ctx.budget.charge("expectation", 1)
        hist = [float(x) for x in (out.get("history") or [])]
        if len(hist) > 500:  # keep the training curve small in the JSON: 500 evenly spaced points
            idx = np.linspace(0, len(hist) - 1, 500).round().astype(int)
            hist_x, hist = idx.tolist(), [hist[i] for i in idx]
        else:
            hist_x = list(range(len(hist)))
        s.info["extra"] = {
            "offline_cost": out.get("evaluations"),
            # the same search in measured values, 1 per energy and 2 per slope (None: the adapter does not count them)
            "offline_units": out.get("units"),
            "adapter_wall_s": round(time.time() - t0, 2),
            "adapter_E": out.get("energy"),
            "adapter_device": out.get("device"),
            "adapter_history": hist,
            "adapter_history_x": hist_x,
        }
        return s
