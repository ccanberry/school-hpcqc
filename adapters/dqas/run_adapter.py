"""DQAS (Zhang et al. 2022, arXiv:2010.08561) through tensorcircuit-ng's `applications.dqas.DQAS_search`.

Search space: p placeholders (default 3n); each picks one primitive from the pool
    rx(q), ry(q), rz(q) for every qubit q   (one shared parameter per (placeholder, primitive), DQAS "nnp")
    cx(q, q+1) for q = 0..n-2 (line)        (no parameter)
Structure parameters ("stp") are softmax logits per placeholder; DQAS_search alternates Adam on nnp and the
REINFORCE-type structure gradient on stp, with `batch` sampled structures per epoch.
Objective: <psi|H|psi>, H from task terms, start state as given by the task.
After the search the most probable structure is kept and its angles are fine-tuned (Adam) on the fixed structure.
Evaluations: one kernel call = one energy + its gradient (reported as `evaluations`).
The energy comes from the state and the matrix of H in one step. Up to 26 December 2026 every term was measured alone; that is the same number, but the
time grew with the number of terms (184 terms: 10 hours). `--check task.json` compares the compiled circuit with tensorcircuit's own, term by term,
and the gradients of both.
"""
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "_common"))
import taskio  # noqa: E402

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
if "--check" in sys.argv or (len(sys.argv) > 1 and not taskio.wants_gpu(taskio.load(sys.argv[1]))):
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


def hamiltonian(terms, n):
    """H as a vector (only Z) or as a matrix; wire 0 is the most significant bit, as in tensorcircuit's state()"""
    index = np.arange(1 << n)
    bit = lambda q: (index >> (n - 1 - q)) & 1  # noqa: E731
    only_z = all(set(ops) <= {"Z"} for ops, _, _ in terms)
    H = np.zeros(1 << n) if only_z else np.zeros((1 << n, 1 << n), complex)
    for ops, wires, coeff in terms:
        flip, value = 0, np.full(1 << n, coeff, complex)
        for o, q in zip(ops, wires):
            if o in "XY":
                flip |= 1 << (n - 1 - q)
            if o in "YZ":
                value = value * (1 - 2 * bit(q)) * (1j if o == "Y" else 1)
        if only_z:
            H += value.real
        else:
            H[index ^ flip, index] += value      # Z|b> = (-1)^b |b>, Y|b> = i (-1)^b |1-b>
    return tf.constant(H, tf.float32 if only_z else tf.complex64)


def main(task_path, out_path, check=False):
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
    calls = {"n": 0, "units": 0}
    turns = np.array([name != "cx" for name, _ in pool])            # these primitives have an angle, so a slope
    measured = task.get("slopes") == "measured"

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

    H = hamiltonian(terms, n)
    # Every primitive k is psi -> keep * psi + move * phase[k] * psi[partner[k]]: a rotation has keep = cos(t/2) and move = -i sin(t/2), a cx has 0 and 1.
    # So the circuit is one compiled function for all structures, instead of a new circuit object per call.
    index = np.arange(1 << n)
    bit = lambda q: (index >> (n - 1 - q)) & 1  # noqa: E731
    partner, phase = [], []
    for name, w in pool:
        if name == "cx":
            partner.append(index ^ (bit(w[0]) << (n - 1 - w[1])))
            phase.append(np.ones(1 << n))
        else:
            partner.append(index if name == "rz" else index ^ (1 << (n - 1 - w)))
            phase.append({"rx": np.ones(1 << n), "ry": 1j * (2 * bit(w) - 1), "rz": 1 - 2 * bit(w)}[name])
    partner, phase = tf.constant(np.array(partner)), tf.constant(np.array(phase), tf.complex64)
    is_cx = tf.constant([float(name == "cx") for name, _ in pool])
    first = tf.constant(np.full(1 << n, 2 ** (-n / 2)) if bits is None else (index == sum(1 << (n - 1 - q) for q in bits)), tf.complex64)

    @tf.function(input_signature=[tf.TensorSpec((p, len(pool)), tf.float32), tf.TensorSpec((p,), tf.int32)])
    def energy_compiled(nnp, preset):
        half, cx, psi = tf.gather(nnp, preset, batch_dims=1) / 2, tf.gather(is_cx, preset), first
        for i in range(p):
            keep = tf.complex((1 - cx[i]) * tf.cos(half[i]), 0.0)
            move = tf.complex(cx[i], -(1 - cx[i]) * tf.sin(half[i]))
            psi = keep * psi + move * phase[preset[i]] * tf.gather(psi, partner[preset[i]])
        if H.shape.rank == 1:
            return tf.reduce_sum(H * tf.math.real(psi * tf.math.conj(psi)))
        return tf.math.real(tf.reduce_sum(tf.math.conj(psi) * tf.linalg.matvec(H, psi)))

    @tf.function(input_signature=energy_compiled.input_signature)
    def with_slopes(nnp, preset):
        with tf.GradientTape() as tape:
            tape.watch(nnp)
            e = energy_compiled(nnp, preset)
        return e, tf.convert_to_tensor(tape.gradient(e, nnp))

    def energy(nnp, preset):
        return with_slopes(tf.convert_to_tensor(nnp, tf.float32), tf.cast(preset, tf.int32))

    def energy_term_by_term(nnp, preset):        # the old way, only for --check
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
        calls["units"] += 1 + 2 * int(turns[np.asarray(preset)].sum())
        return energy(nnp, preset)

    if check:
        worst, sec = [0.0, 0.0], [0.0, 0.0]
        for k in range(12):
            nnp, preset = tf.constant(np.random.uniform(-np.pi, np.pi, (p, len(pool))), tf.float32), np.random.randint(len(pool), size=p)
            t = [time.time()]
            got = [[v.numpy() for v in energy(nnp, preset)]]
            t.append(time.time())
            with tf.GradientTape() as tape:
                tape.watch(nnp)
                e = energy_term_by_term(nnp, preset)
            got.append([float(e), tf.convert_to_tensor(tape.gradient(e, nnp)).numpy()])
            t.append(time.time())
            if k:                                # the first call compiles
                sec = [sec[0] + (t[1] - t[0]) / 11, sec[1] + (t[2] - t[1]) / 11]
            worst = [max(worst[0], abs(got[0][0] - got[1][0])), max(worst[1], float(np.abs(got[0][1] - got[1][1]).max()))]
        print(f"{n} qubits, {len(terms)} terms: largest difference energy {worst[0]:.1e}, slope {worst[1]:.1e}; "
              f"seconds per call {sec[0]:.4f} (new), {sec[1]:.3f} (term by term)")
        return

    batch = int(task.get("batch") or 16)
    n_calls, fine = int(task["budget_evals"]), 200
    if measured:                                                    # budget in measured values: energy 1, every slope 2; at the start all primitives are equally likely
        n_calls = int(n_calls / (1 + 2 * p * turns.mean()))
        fine = min(200, n_calls // 4)
        n_calls -= fine
    epochs = max(1, n_calls // batch)
    stp, nnp, hist = DQAS_search(kernel, op_pool=pool, p=p, batch=batch, epochs=epochs, verbose=False,
                                 history_func=None)
    preset = np.argmax(stp.numpy(), axis=1)
    theta = tf.Variable(nnp)
    opt = tf.keras.optimizers.Adam(learning_rate=0.05)
    hist_e = []
    for _ in range(fine):                                 # fine-tune the chosen structure
        e, slopes = energy(theta, preset)
        opt.apply_gradients([(slopes, theta)])
        calls["n"] += 1
        calls["units"] += 1 + 2 * int(turns[preset].sum())
        hist_e.append(float(e))
    E = float(energy(theta, preset)[0])
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n}];"]
    th = theta.numpy()
    for i, k in enumerate(preset):
        name, w = pool[int(k)]
        if name == "cx":
            lines.append(f"cx q[{w[0]}],q[{w[1]}];")
        else:
            lines.append(f"{name}({float(th[i, int(k)])!r}) q[{w}];")
    taskio.save(out_path, "\n".join(lines) + "\n", E, hist_e, calls["n"], t0,
                device="gpu" if tf.config.list_physical_devices("GPU") else "cpu", units=calls["units"],
                notes=f"p={p} batch={batch} epochs={epochs} structure={[pool[int(k)] for k in preset]}")


if __name__ == "__main__":
    if sys.argv[1] == "--check":
        for path in sys.argv[2:]:
            main(path, None, check=True)
    else:
        main(sys.argv[1], sys.argv[2])
