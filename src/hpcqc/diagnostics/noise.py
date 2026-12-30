"""What a real (noisy) quantum computer would make of the circuit of a run. Opt-in: `diagnostics.noise.enabled: true`.

The method still grows and trains its circuit in the exact simulation. Afterwards the same circuit, with the same
angles, is written out gate by gate (the gate list behind the logged CNOT count) and run with random errors (model:
sim/noise.py). So this answers "how good are the answers of this circuit on a noisy machine", not "how well would the
method train on one". The start state is taken as perfect.

Every result carries `compile_error` = 1 - |<exact state | state of the gate list>|^2: 0 means that the gate list is
the simulated circuit. It is not 0 where an operator has no exact short circuit (sums of terms that do not commute,
e.g. the TSP mixer H_M: one Trotter step). `no_error` holds the metrics of the gate list without any error, so that the
two effects (other circuit, errors) can be told apart.
"""

from __future__ import annotations

import time

import numpy as np
from scipy.sparse import coo_matrix

from hpcqc.core.circuit_cost import _wht
from hpcqc.core.generators import PauliSum
from hpcqc.core.ir import FixedGate
from hpcqc.sim import noise as N

MAX_DENSE = 18  # qubits with all amplitudes
MAX_SPARSE = 50  # qubits with tours only
MAX_TOURS = 5040  # 8 cities
MAX_STATES = 4_000_000  # basis states at once (about 0.5 GB): an error can spread a tour state over millions of them
DEFAULTS = {"p2": 1e-3, "p1": 1e-4, "readout": 1e-2, "trajectories": 200, "seed": 0, "time_cap_s": 60}


# ------------------------------------------------------------------ circuits
def pauli_terms(g, tol=1e-10):
    """[(c, x, z)] with g = sum c P(x, z), for every kind of qubit generator"""
    kind = getattr(g, "kind", "")
    if kind == "pauli":
        return list(g.terms)
    if kind == "diag":
        c = _wht(g.diag) / g.d
        return [(float(c[z]), 0, int(z)) for z in np.flatnonzero(np.abs(c) > tol)]
    if kind not in ("antisym", "sparse", "perm"):
        raise ValueError(f"no gate list for the operator {g.name!r} (kind {kind!r})")
    if kind == "perm":  # exchanges on one-hot qubits (AHWO-QAOA): a table of partners, 0 outside its mask
        j = np.arange(g.d) if g.mask is None else np.flatnonzero(g.mask)
        M = coo_matrix((np.ones(len(j)), (g.perm[j], j)), shape=(g.d, g.d))
    else:
        M = (g.A * 1j if kind == "antisym" else g.H).tocoo()
    out, xs = [], M.row ^ M.col
    for x in np.unique(xs):
        s = xs == x
        band = np.zeros(g.d, complex)  # entry M[j ^ x, j] at j
        np.add.at(band, M.col[s], M.data[s])
        a = (_wht(band.real) + 1j * _wht(band.imag)) / g.d
        for z in np.flatnonzero(np.abs(a) > tol * max(1.0, np.abs(a).max())):
            c = a[z] / 1j ** ((int(x) & int(z)).bit_count() % 4)
            if abs(c.imag) > 1e-9:
                raise ValueError(f"operator {g.name!r} is not Hermitian")
            out.append((float(c.real), int(x), int(z)))
    return out


def gates_of(problem, ops, params):
    """(gate list, number of qubits) of a list of engine ops. Same counting rule as core/circuit_cost.py."""
    from hpcqc.problems.tsp_circuits import operator_circuit, pauli_gadget, register

    out = []
    if problem.kind == "feasible":
        if getattr(problem, "space", None) is None:
            raise ValueError("no hardware register for this problem")
        for op in ops:
            out += operator_circuit(problem, op.gen, op.theta(params))[0]
        return out, register(problem.space)["qubits"]
    n, cache = problem.n, {}
    for op in ops:
        g = op.gen
        if isinstance(g, FixedGate):
            w = tuple(g.wires)
            if g.name == "swap":
                out += [("cx", w, None), ("cx", w[::-1], None), ("cx", w, None)]
            else:
                out.append(({"cnot": "cx"}.get(g.name, g.name), w, None))
            continue
        th = op.theta(params)
        if id(g) not in cache:
            cache[id(g)] = [
                (c, [q for q in range(n) if (x | z) >> (n - 1 - q) & 1], x, z) for c, x, z in pauli_terms(g) if x | z
            ]
        for c, ws, x, z in cache[id(g)]:
            a = "".join("IXZY"[(x >> (n - 1 - q) & 1) + 2 * (z >> (n - 1 - q) & 1)] for q in ws)
            out += pauli_gadget(ws, a, th * c)
    return out, n


# ------------------------------------------------------------------ evaluation
def _tour_index(S, nq):
    """index of every tour on the one-hot register (ancilla 0)"""
    out = np.zeros(S.F, np.int64)
    for i in range(1, S.n):
        w = (S.T[:, i - 1].astype(np.int64) - 1) * S.m + (i - 1)
        out |= np.int64(1) << (nq - 1 - w)
    return out


def _metrics(problem, prob):
    """metrics of a distribution over basis states (exact for every quantity that is measured in this basis)"""
    return problem.metrics(np.sqrt(np.maximum(prob, 0)).astype(complex))


def evaluate(
    problem, ops, params, p2=1e-3, p1=1e-4, readout=1e-2, trajectories=200, seed=0, time_cap_s=60, psi=None
):
    """Run the circuit with errors. psi: final state of the exact simulation (for compile_error). -> dict (run JSON).
    After time_cap_s no new noisy runs are started: `trajectories_done` then says how many the result rests on."""
    t0, noise, rng = time.time(), N.Noise(p2, p1, readout), np.random.default_rng([int(seed), 7717])
    out = {"p2": p2, "p1": p1, "readout": readout, "trajectories": int(trajectories), "seed": int(seed)}
    try:
        tours = problem.kind == "feasible"
        if tours and (problem.d > MAX_TOURS or problem.space.m**2 + 1 > MAX_SPARSE):
            q = problem.space.m**2 + 1
            raise ValueError(f"too large: {problem.d} tours on {q} qubits (limit {MAX_TOURS} tours)")
        if not tours and (problem.n is None or problem.n > MAX_DENSE):
            raise ValueError(f"too large: {problem.n} qubits (limit {MAX_DENSE})")
        gates, n = gates_of(problem, ops, params)
    except ValueError as e:
        return {**out, "skipped": str(e)}
    q0 = float(np.prod(1 - N.rates(gates, noise)))
    out.update(qubits=n, cnots=sum(g[0] in ("cx", "cz") for g in gates), p_no_gate_error=q0)
    B = int(trajectories) if q0 < 1 else 0
    end = t0 + time_cap_s if time_cap_s else float("inf")
    try:
        out.update((_eval_tours if tours else _eval_qubits)(problem, gates, n, noise, B, rng, psi, end))
    except N.TooManyStates as e:
        return {**out, "skipped": str(e), "seconds": round(time.time() - t0, 3)}
    out["reached"] = problem.reached(out["metrics"])
    out["seconds"] = round(time.time() - t0, 3)
    return out


def _chunks(B, size, end):
    """sizes of the batches; at least two runs, then none after the time limit"""
    done = 0
    while done < B and (done < 2 or time.time() < end):
        b = min(B - done, size)
        yield b
        done += b


def _mix(q0, clean, vals):
    """q0 clean + (1 - q0) mean(vals) and its standard error"""
    v = np.asarray(vals, float)
    if not len(v):
        return float(clean), 0.0
    se = (1 - q0) * float(v.std(ddof=1)) / len(v) ** 0.5 if len(v) > 1 else None
    return q0 * float(clean) + (1 - q0) * float(v.mean()), se


def _eval_qubits(problem, gates, n, noise, B, rng, psi, end):
    psi0 = np.asarray(problem.psi0, complex)
    clean, H = N.run_dense(gates, n, psi0)[0], problem.H
    err = None if psi is None else max(0.0, float(1 - abs(np.vdot(np.asarray(psi), clean)) ** 2))
    diag = getattr(H, "diag", None)
    q0 = float(np.prod(1 - N.rates(gates, noise)))
    size = max(1, (1 << 22) // (1 << n))
    if diag is not None:  # everything is read off one distribution
        P, E, r = np.abs(clean) ** 2 * q0, [], noise.readout
        S = np.zeros(len(P))
        for b in _chunks(B, size, end):
            p = np.abs(N.run_dense(gates, n, psi0, N.sample_errors(gates, noise, b, rng)[1], b)) ** 2
            S += p.sum(0)
            E += (p @ diag).tolist()
        P = P + (1 - q0) * S / len(E) if E else P
        se = _mix(q0, 0.0, E)[1]
        m = _metrics(problem, N.flip_readout(P, r))
        no = _metrics(problem, np.abs(clean) ** 2)
        return {"compile_error": err, "no_error": no, "metrics": m, "E_se": se, "trajectories_done": len(E)}
    # energy from measured Pauli strings: a wrong reading of w qubits shrinks the mean of a string by (1 - 2 r)^w
    ro = isinstance(H, PauliSum)
    if ro:
        terms = [(c * (1 - 2 * noise.readout) ** (x | z).bit_count(), x, z) for c, x, z in H.terms]
        H = PauliSum("H read", n, terms) if terms else H
    E = []
    for b in _chunks(B, size, end):
        v = N.run_dense(gates, n, psi0, N.sample_errors(gates, noise, b, rng)[1], b)
        E += [H.expval(x) for x in v]
    e, se = _mix(q0, H.expval(clean), E)
    m = {"E": e}
    if problem.offset:
        m["E_abs"] = e + problem.offset
    if problem.E0 is not None:
        m["err"] = e - problem.E0
    no = {"E": problem.H.expval(clean)}
    out = {"compile_error": err, "no_error": no, "metrics": m, "E_se": se, "trajectories_done": len(E)}
    return out if ro else {**out, "note": "readout errors not applied"}


def _eval_tours(problem, gates, n, noise, B, rng, psi, end):
    T, a0 = _tour_index(problem.space, n), np.asarray(problem.psi0, complex)
    _, idx, amp = N.run_sparse(gates, n, T, a0)
    err = None
    if psi is not None:
        o = np.argsort(T)
        k = np.minimum(np.searchsorted(T[o], idx), len(T) - 1)
        ok = T[o][k] == idx
        err = max(0.0, float(1 - abs(np.vdot(np.asarray(psi)[o][k[ok]], amp[ok])) ** 2))
    q0 = float(np.prod(1 - N.rates(gates, noise)))
    reg, idx0, w0 = T >> 1, idx, np.abs(amp) ** 2  # the ancilla (last wire) is not read
    P0, rows = N.read_as(idx0 >> 1, w0, reg, n - 1, noise.readout), []
    for _ in _chunks(B, 1, end):  # one by one: a single run can need millions of basis states
        errs = N.sample_errors(gates, noise, 1, rng)[1]
        _, idx, amp = N.run_sparse(gates, n, T, a0, errs, max_states=MAX_STATES)
        rows.append(N.read_as(idx >> 1, np.abs(amp) ** 2, reg, n - 1, noise.readout))
    R = np.array(rows).reshape(-1, len(T))
    P = q0 * P0 + (1 - q0) * (R.mean(0) if len(R) else 0)
    valid = float(P.sum())  # results that are no tour are recognised and thrown away
    out = {"trajectories_done": len(rows), "compile_error": err, "valid": valid}
    out["valid_se"] = _mix(q0, P0.sum(), R.sum(1))[1]
    m = _metrics(problem, P / valid if valid > 0 else P)
    L = np.asarray(problem.L, float)
    out["E_se"] = _mix(q0, 0.0, (R @ L - R.sum(1) * float(P @ L) / valid) / valid)[1] if valid > 0 else None
    p0 = N.read_as(idx0 >> 1, w0, reg, n - 1, 0.0)
    return {**out, "no_error": _metrics(problem, p0 / p0.sum()), "metrics": m}


def make_evaluator(problem, cfg):
    """function(state) -> result, with the settings of `diagnostics.noise`"""
    kw = {k: cfg.get(k, v) for k, v in DEFAULTS.items()}
    return lambda s: evaluate(problem, s.ops(), s.params, psi=_host(s.psi), **kw)


def _host(psi):
    from hpcqc.sim.device import host

    return host(psi)
