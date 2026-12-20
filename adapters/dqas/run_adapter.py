"""DQAS (Zhang et al. 2022, arXiv:2010.08561) through tensorcircuit-ng's `applications.dqas.DQAS_search`.

Search space: p placeholders (default 3n); each picks one primitive from the pool
    rx(q), ry(q), rz(q) for every qubit q   (one shared parameter per (placeholder, primitive), DQAS "nnp")
    cx(q, q+1) for q = 0..n-2 (line)        (no parameter)
Structure parameters ("stp") are softmax logits per placeholder; DQAS_search alternates Adam on nnp and the
REINFORCE-type structure gradient on stp, with `batch` sampled structures per epoch.
Objective: <psi|H|psi>, H from task terms, start state as given by the task.
After the search the most probable structure is kept and its angles are fine-tuned (Adam) on the fixed structure.
Evaluations: one kernel call = one energy + its gradient (reported as `evaluations`).
"""
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "_common"))
import taskio  # noqa: E402

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
if len(sys.argv) > 1 and not taskio.wants_gpu(taskio.load(sys.argv[1])):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""          # device: cpu (TensorFlow places ops on a visible GPU itself)
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
import tensorcircuit as tc  # noqa: E402
from tensorcircuit.applications.dqas import DQAS_search  # noqa: E402

tc.set_backend("tensorflow")
tc.set_dtype("complex64")


def build_pool(n):
    pool = [("rx", q) for q in range(n)] + [("ry", q) for q in range(n)] + [("rz", q) for q in range(n)]
    pool += [("cx", (q, q + 1)) for q in range(n - 1)]
    return pool


def main(task_path, out_path):
    t0 = time.time()
    task = taskio.load(task_path)
    n = task["n_qubits"]
    seed = int(task["seed"])
    np.random.seed(seed)
    tf.random.set_seed(seed)
    terms = taskio.terms_sparse(task)
    bits = taskio.start_bits(task)
    pool = build_pool(n)
    p = int(task.get("placeholders") or 3 * n)
    calls = {"n": 0}

    def circuit(nnp, preset):
        c = tc.Circuit(n)
        if bits is None:
            for q in range(n):
                c.h(q)
        else:
            for q in bits:
                c.x(q)
        for i, k in enumerate(preset):
            name, w = pool[int(k)]
            if name == "cx":
                c.cnot(*w)
            else:
                getattr(c, name)(w, theta=nnp[i, int(k)])
        return c

    def energy(nnp, preset):
        c = circuit(nnp, preset)
        e = 0.0
        for ops, wires, coeff in terms:
            kw = {"x": [], "y": [], "z": []}
            for o, w in zip(ops, wires):
                kw[o.lower()].append(w)
            e += coeff * tf.math.real(c.expectation_ps(**kw))
        return e

    def kernel(_data, nnp, preset):
        calls["n"] += 1
        with tf.GradientTape() as tape:
            tape.watch(nnp)
            e = energy(nnp, preset)
        return e, tape.gradient(e, nnp)

    batch = int(task.get("batch") or 16)
    epochs = max(1, int(task["budget_evals"]) // batch)
    stp, nnp, hist = DQAS_search(kernel, op_pool=pool, p=p, batch=batch, epochs=epochs, verbose=False,
                                 history_func=None)
    preset = np.argmax(stp.numpy(), axis=1)
    theta = tf.Variable(nnp)
    opt = tf.keras.optimizers.Adam(learning_rate=0.05)
    hist_e = []
    for _ in range(200):                                  # fine-tune the chosen structure
        with tf.GradientTape() as tape:
            e = energy(theta, preset)
        opt.apply_gradients([(tape.gradient(e, theta), theta)])
        calls["n"] += 1
        hist_e.append(float(e))
    E = float(energy(theta, preset))
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n}];"]
    th = theta.numpy()
    for i, k in enumerate(preset):
        name, w = pool[int(k)]
        if name == "cx":
            lines.append(f"cx q[{w[0]}],q[{w[1]}];")
        else:
            lines.append(f"{name}({float(th[i, int(k)])!r}) q[{w}];")
    taskio.save(out_path, "\n".join(lines) + "\n", E, hist_e, calls["n"], t0,
                device="gpu" if tf.config.list_physical_devices("GPU") else "cpu",
                notes=f"p={p} batch={batch} epochs={epochs} structure={[pool[int(k)] for k in preset]}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
