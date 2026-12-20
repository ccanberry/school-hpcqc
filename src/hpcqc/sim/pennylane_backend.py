"""PennyLane backend: the same circuit (list of Op) as a QNode on default.qubit / lightning.qubit / lightning.gpu,
with autograd or JAX. Used for test T1 (equality with the numpy engine), GPU/HPC runs, and the seminar's
optimisation "levels" (0 autograd, 1 JAX interface, 2 + optax, 3 + JIT fori_loop, 4 + VMAP batch).

Gate translation:
    PauliSum, single string         exp(-i s t c P)  -> qml.PauliRot(2 s t c, word)
    PauliSum, commuting terms       product of PauliRot
    PauliSum, general / Antisym / SparseHermitian / Diagonal / PermInvolution -> qml.exp or QubitUnitary (small n)
    FixedGate                       CNOT, CZ, Hadamard, PauliX, S, SWAP
"""

from __future__ import annotations

import numpy as np

from hpcqc.core.conventions import wire_bit
from hpcqc.core.ir import FixedGate


def _word(x, z, n):
    w, wires = "", []
    for q in range(n):
        b = wire_bit(q, n)
        o = {(0, 0): None, (1, 0): "X", (1, 1): "Y", (0, 1): "Z"}[(bool(x & b), bool(z & b))]
        if o:
            w += o
            wires.append(q)
    return w, wires


def apply_op_qml(op, theta, n, qml, np_):
    g = op.gen
    if isinstance(g, FixedGate):
        name = g.name
        if name in ("cx", "cnot"):
            qml.CNOT(wires=list(g.wires))
        elif name == "cz":
            qml.CZ(wires=list(g.wires))
        elif name == "h":
            qml.Hadamard(wires=g.wires[0])
        elif name == "x":
            qml.PauliX(wires=g.wires[0])
        elif name == "s":
            qml.S(wires=g.wires[0])
        elif name == "swap":
            qml.SWAP(wires=list(g.wires))
        else:
            raise ValueError(name)
        return
    kind = getattr(g, "kind", "")
    if kind == "pauli" and (len(g.terms) == 1 or g._commuting or g._diag_only):
        for c, x, z in g.terms:
            w, wires = _word(int(x), int(z), n)
            if not w:
                continue
            qml.PauliRot(2 * c * theta, w, wires=wires)
        return
    # general: exact unitary (small n only)
    from scipy.linalg import expm

    M = g.dense()
    qml.QubitUnitary(expm(-1j * float(theta) * M), wires=range(n))


class PennyLaneEngine:
    """Engine with the numpy_sv interface (run, energy, energy_grad, cand_grads) on a PennyLane device."""

    def __init__(self, device="default.qubit", interface="autograd", diff_method="best"):
        self.device_name, self.interface, self.diff_method = device, interface, diff_method
        self._cache = {}

    def _dev(self, n):
        import pennylane as qml

        if n not in self._cache:
            try:
                self._cache[n] = qml.device(self.device_name, wires=n)
            except Exception:
                self._cache[n] = qml.device("default.qubit", wires=n)
        return self._cache[n]

    def _qnodes(self, ops, n, psi0, H):
        import pennylane as qml
        from pennylane import numpy as pnp

        from hpcqc.core.generators import to_pennylane

        dev = self._dev(n)
        Hq = to_pennylane(H)

        def circuit(x):
            qml.StatePrep(np.asarray(psi0), wires=range(n))
            for op in ops:
                t = (x[op.param] if op.param is not None else op.angle) * op.scale
                apply_op_qml(op, t, n, qml, pnp)

        @qml.qnode(dev, interface=self.interface, diff_method=self.diff_method)
        def energy(x):
            circuit(x)
            return qml.expval(Hq)

        @qml.qnode(dev, interface=None if self.interface == "autograd" else self.interface)
        def state(x):
            circuit(x)
            return qml.state()

        return energy, state

    def run(self, ops, params, psi0):
        n = int(np.log2(len(psi0)))
        from hpcqc.core.generators import PauliSum

        _, st = self._qnodes(ops, n, psi0, PauliSum("I", n, [(1.0, 0, wire_bit(0, n))]))
        return np.asarray(st(np.asarray(params, dtype=float)))

    def energy(self, ops, params, psi0, H):
        n = int(np.log2(len(psi0)))
        e, _ = self._qnodes(ops, n, psi0, H)
        return float(e(np.asarray(params, dtype=float)))

    def energy_grad(self, ops, params, psi0, H, n_params=None):
        import pennylane as qml
        from pennylane import numpy as pnp

        n = int(np.log2(len(psi0)))
        e, _ = self._qnodes(ops, n, psi0, H)
        x = pnp.array(np.asarray(params, dtype=float), requires_grad=True)
        if len(x) == 0:
            return float(e(x)), np.zeros(0)
        E = float(e(x))
        g = np.asarray(qml.grad(e)(x), dtype=float)
        return E, g

    def cand_grads(self, psi, H, gens, Hpsi=None):
        from hpcqc.sim.numpy_sv import cand_grads

        return cand_grads(psi, H, gens, Hpsi)


def run_level(
    problem, p_layers, level=0, lr=0.01, epochs=50, device="lightning.qubit", seed=0, gamma=0.01, beta=0.01, batch=8
):
    """Seminar optimisation levels for fixed-depth QAOA (Adam):
    0 PennyLane autograd, 1 JAX interface, 2 JAX + optax, 3 + jax.jit(fori_loop), 4 + vmap over `batch` initial
    points with selection of the best. Returns dict(E, params, history, seconds)."""
    import time

    import pennylane as qml

    from hpcqc.core.generators import to_pennylane

    n = problem.n
    Hq = to_pennylane(problem.H)
    Mq = to_pennylane(problem.mixer)
    dev = qml.device(device, wires=n)
    t0 = time.time()

    def layers(x):
        for w in range(n):
            qml.Hadamard(wires=w)
        for l in range(p_layers):
            qml.qaoa.cost_layer(x[2 * l], Hq)
            qml.qaoa.mixer_layer(x[2 * l + 1], Mq)

    x0 = np.array([gamma, beta] * p_layers, dtype=float)
    if level == 0:
        from pennylane import numpy as pnp

        @qml.qnode(dev, interface="autograd")
        def cost(x):
            layers(x)
            return qml.expval(Hq)

        opt = qml.AdamOptimizer(lr)
        x = pnp.array(x0, requires_grad=True)
        hist = []
        for _ in range(epochs):
            x, c = opt.step_and_cost(cost, x)
            hist.append(float(c))
        return {"E": float(cost(x)), "params": np.asarray(x).tolist(), "history": hist, "seconds": time.time() - t0}
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)

    @qml.qnode(dev, interface="jax")
    def cost(x):
        layers(x)
        return qml.expval(Hq)

    if level == 1:
        x = jnp.array(x0)
        g = jax.grad(cost)
        hist = []
        m = v = jnp.zeros_like(x)
        for t in range(1, epochs + 1):
            gr = g(x)
            m = 0.9 * m + 0.1 * gr
            v = 0.999 * v + 0.001 * gr**2
            x = x - lr * (m / (1 - 0.9**t)) / (jnp.sqrt(v / (1 - 0.999**t)) + 1e-8)
            hist.append(float(cost(x)))
        return {"E": float(cost(x)), "params": np.asarray(x).tolist(), "history": hist, "seconds": time.time() - t0}
    import optax

    opt = optax.adam(lr)

    def step(carry, _=None):
        x, st = carry
        val, gr = jax.value_and_grad(cost)(x)
        up, st = opt.update(gr, st, x)
        return (optax.apply_updates(x, up), st), val

    if level == 2:
        x = jnp.array(x0)
        st = opt.init(x)
        hist = []
        for _ in range(epochs):
            (x, st), val = step((x, st))
            hist.append(float(val))
        return {"E": float(cost(x)), "params": np.asarray(x).tolist(), "history": hist, "seconds": time.time() - t0}

    @jax.jit
    def train(x):
        st = opt.init(x)
        (x, st), vals = jax.lax.scan(step, (x, st), None, length=epochs)
        return x, vals

    if level == 3:
        x, vals = train(jnp.array(x0))
        return {
            "E": float(cost(x)),
            "params": np.asarray(x).tolist(),
            "history": np.asarray(vals).tolist(),
            "seconds": time.time() - t0,
        }
    rng = np.random.default_rng(seed)
    X0 = jnp.array(np.stack([x0] + [rng.uniform(0, 0.2, len(x0)) for _ in range(batch - 1)]))
    Xs, vals = jax.vmap(train)(X0)
    final = jax.vmap(cost)(Xs)
    k = int(jnp.argmin(final))
    return {
        "E": float(final[k]),
        "params": np.asarray(Xs[k]).tolist(),
        "history": np.asarray(vals[k]).tolist(),
        "seconds": time.time() - t0,
        "batch_best": k,
    }
