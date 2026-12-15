"""Why did an adaptive run stop? Stall classification from the final state (ideas doc, "Telling the walls apart").

For the final state psi of a run, its operator pool P and (for QAOA-type growth) the cost generator H_C:

    block B   the smallest subspace that contains psi_0 and that every generator of P (and H_C) maps into itself.
              Exact size from the GF(p) Krylov block (dla.spaces.krylov_block). A floating-point orthonormal basis
              Q is built only for projections, and its size must equal the exact one (`block_size_float`).
    floor     the lowest eigenvalue of Q^dag H Q. No circuit made of P (and H_C) can reach a lower energy. Exact
              when the algebra acts as all of u(B), su(B) or so(B) on the block (`floor_exact`); otherwise a lower
              bound. floor = E0 exactly when a ground state lies in B (`ground_in_block`).
    Var       <H^2> - <H>^2. 2 Var is the squared norm of the full gradient over all of u(d): for an HS-orthonormal
              Hermitian basis {X_k} of u(d), sum_k a_k^2 = 2 Var with a_k = dE/dt of exp(-i t X_k) psi at t = 0
              = 2 Im <H psi | X_k psi>. Var = 0 exactly at an eigenstate.
    f_block   Var_B / Var with Var_B = |Q^dag H psi|^2 - E^2: the share of the gradient whose direction stays in B
              (1 when H maps B into itself, as in QAOA-type growth where H = H_C is a generator).
    f_alg     sum_k a_k^2 / (2 Var) over an HS-orthonormal basis {X_k} of the pool's algebra restricted to B: the
              share of the full gradient the algebra can follow by appending operators. When the algebra is all of
              u(B) / su(B) / so(B) (real psi and H) this equals f_block; otherwise it needs the float basis, whose
              size is checked against the exact GF(p) dimension (never decided in floating point).
    f_pool    max_j a_j^2 / (2 Var) over the single pool generators (restricted to B, HS-normalised): the share the
              best single operator sees at psi.
    f_layer   QAOA-type growth only: the same over the directions i[H_C, A_j] that a new cost + mixer layer opens at
              second order (exp(-i b A) exp(-i g H_C) has dE/dg = dE/db = 0 at a stationary psi, the mixed term
              d2E/dg db is the slope along i[H_C, A]). The pool quantity used for the classification is
              max(f_pool, f_layer).

Classification (`wall`), in this order:
    target        the run reached its target
    eigenstate    Var ~ 0 above the target: no local move helps (perturb or restart)
    algebra       f_alg ~ 0 and E ~ floor: the pool's algebra is exhausted; only a different algebra helps
    trapped       f_alg ~ 0, E above an exact floor: stationary inside the algebra (a saddle or trap), not its limit
    stationary    f_alg ~ 0 but the floor is only a lower bound (algebra not full on the block): limit not decidable
    pool          max(f_pool, f_layer) ~ 0 < f_alg: no single operator (or layer) sees the slope, the algebra does
    visible       a gradient is visible: the run stopped for another reason (threshold, step limit, optimiser)
"~ 0" is relative: Var < VAR_TOL * width^2 (width = spectral width of H), f < F_TOL.
"""

from __future__ import annotations

import time

import numpy as np

from hpcqc.core.conventions import P_DEFAULT
from hpcqc.core.ir import Op
from hpcqc.diagnostics.lie_variance import float_basis
from hpcqc.dla import spaces as SP
from hpcqc.dla.gfp import LieClosure
from hpcqc.dla.tracker import _block_bfs_sparse
from hpcqc.problems.base import make_problem, resolve_spec
from hpcqc.sim import numpy_sv as SV

VAR_TOL = 1e-10
F_TOL = 1e-6


# ------------------------------------------------------------------ rebuilding a run
def rebuild(run: dict):
    """Problem, pool generators, cost generator (or None) and final state of a run JSON."""
    pr, ops, params, pool, cost, pool_name = rebuild_circuit(run)
    return pr, pool, cost, SV.run(ops, params, pr.psi0), pool_name


def rebuild_circuit(run: dict):
    """Problem, circuit ops, final parameters, pool generators, cost generator (or None) and pool name of a run."""
    spec = run["problem_spec"]
    pr = make_problem(dict(spec))
    params = run["method"]["params"]
    pool_name = params.get("pool") or (getattr(pr, "default_pool", None) if "pool" in params else None)
    pool = pr.pool(pool_name) if pool_name else []
    cl = params.get("cost_layer")
    if cl == "auto":  # as AdaptPolicy resolves it
        from hpcqc.problems.base import default_cost_layer

        cl = default_cost_layer(pr)
    cost = pr.HC if cl else None
    names = {g.name: g for g in pool}
    names.setdefault("HC", pr.HC)
    names.setdefault(getattr(pr.HC, "name", "HC"), pr.HC)
    if getattr(pr, "mixer", None) is not None:
        names.setdefault(pr.mixer.name, pr.mixer)
    ops = []
    for o in run["circuit"]["ops"]:
        g = names.get(o["gen"])
        if g is None:
            raise KeyError(f"generator {o['gen']!r} not in pool {pool_name!r}")
        ops.append(Op(g, o["param"], o["scale"], o["angle"], o.get("tag", "")))
    return pr, ops, np.asarray(run["circuit"]["params"], dtype=float), pool, cost, pool_name


# ------------------------------------------------------------------ block and algebra
def float_block(psi0, gens, tol=1e-9, max_size=2048):
    """Orthonormal basis (d x b) of the smallest generator-invariant subspace containing psi0 (floats)."""
    d = len(psi0)
    Q = np.zeros((d, max_size), dtype=complex)
    q = np.asarray(psi0, dtype=complex)
    Q[:, 0] = q / np.linalg.norm(q)
    m, ptr = 1, 0
    while ptr < m:
        v = Q[:, ptr]
        ptr += 1
        for g in gens:
            w = np.asarray(g.matvec(v), dtype=complex)
            nw = np.linalg.norm(w)
            for _ in range(2):
                w = w - Q[:, :m] @ (Q[:, :m].conj().T @ w)
            if np.linalg.norm(w) > tol * max(nw, 1e-300):
                if m >= max_size:
                    raise RuntimeError(f"block larger than {max_size}")
                Q[:, m] = w / np.linalg.norm(w)
                m += 1
    return Q[:, :m]


def restrict(g, Q):
    """Q^dag G Q (Hermitian b x b)."""
    GQ = np.stack([np.asarray(g.matvec(Q[:, k]), dtype=complex) for k in range(Q.shape[1])], axis=1)
    M = Q.conj().T @ GQ
    return (M + M.conj().T) / 2


def _gfp_start(psi0, p):
    a = np.abs(psi0)
    nz = a > 1e-12
    if nz.sum() == 1:
        v = np.zeros(len(psi0))
        v[np.flatnonzero(nz)[0]] = 1
        return v
    if np.allclose(a[nz], a[nz][0]) and np.allclose(psi0[nz], psi0[nz][0]):
        return nz.astype(np.float64)
    return None


def exact_block_algebra(
    psi0, gens, p=P_DEFAULT, time_cap_s=300.0, max_block=512, max_d=256, max_bound=16000
):
    """Exact (GF(p)) block size and dimension of the algebra restricted to the block.
    Returns dict(block_size, dim_block, status, bound, kind, seconds). Skipped for d > max_d (dense GF(p) memory)."""
    t0 = time.monotonic()
    out = {"block_size": None, "dim_block": None, "status": "skipped", "bound": None, "kind": None}
    if len(psi0) > 4 * max_d:
        out["status"] = f"skipped: d > {4 * max_d}"
        return out
    v0 = _gfp_start(psi0, p)
    if v0 is None:
        out["status"] = "start state not a basis state or uniform"
        return out
    nz = np.flatnonzero(np.abs(psi0) > 1e-12)
    if len(nz) == 1 and all(getattr(g, "kind", "") in ("antisym", "pauli", "perm") for g in gens):
        # basis-state start with 0/+-1 sparse generators: block by BFS over nonzero entries (as the tracker does)
        block = _block_bfs_sparse(int(nz[0]), gens)
        b = int(len(block))
        out["block_size"], out["block_method"] = b, "bfs"
        subs = (SP.restrict_indices(g.gfp(p, 0), block) for g in gens)
    else:
        if len(psi0) > max_d:
            out["status"] = f"skipped: d > {max_d}"
            return out
        mats = [g.gfp(p, 0) for g in gens]
        S = SP.krylov_block(v0, mats, p)
        b = int(S.dim)
        out["block_size"], out["block_method"] = b, "krylov"
        subs = (SP.restrict_to_span(M, S, p) for M in mats)
    if b > max_block:
        out["status"] = f"block > {max_block}"
        return out
    real = all(getattr(g, "kind", "") == "antisym" for g in gens)
    out["kind"] = "so" if real else "u"
    out["bound"] = b * (b - 1) // 2 if real else b * b
    if out["bound"] > max_bound:
        out["status"] = f"skipped: bound {out['bound']} > {max_bound}"
        return out
    C = LieClosure(b, p, max_dim=out["bound"])
    dl = t0 + time_cap_s
    for M in subs:
        C.add_generator(M, dl)
        if C.status in ("timeout", "cap"):
            break
    out["status"] = C.status
    out["dim_block"] = C.dim if C.status in ("exact", "saturated") else None
    out["dim_block_lb"] = C.dim
    out["seconds"] = round(time.monotonic() - t0, 3)
    return out


def is_full(info) -> bool:
    """Does the algebra act as all of u(B), su(B) or so(B) on the block?"""
    d, b, kind = info.get("dim_block"), info.get("block_size"), info.get("kind")
    if d is None or b is None:
        return False
    if kind == "so":
        return d == b * (b - 1) // 2
    return d in (b * b, b * b - 1)


# ------------------------------------------------------------------ the diagnostic
def pool_floor(spec: dict, pool_name: str, cost_layer: bool, time_cap_s=300.0):
    """Pre-run score of a pool: reachable block, exact algebra on it, and the energy floor (no run needed)."""
    t0 = time.monotonic()
    pr = make_problem(dict(spec))
    pool = pr.pool(pool_name)
    gens = list(pool) + ([pr.HC] if cost_layer else [])
    info = exact_block_algebra(pr.psi0, gens, time_cap_s=time_cap_s)
    Q = float_block(pr.psi0, gens)
    floor = float(np.linalg.eigvalsh(restrict(pr.H, Q))[0])
    width, e0 = spectral_width(pr.H, pr.d)
    E0 = pr.E0 if pr.E0 is not None else e0
    full = is_full(info)
    return {
        "info": info,
        "problem": pr.name,
        "spec": spec,
        "pool": pool_name,
        "pool_size": len(pool),
        "cost_layer": cost_layer,
        "d": pr.d,
        "block_size": info.get("block_size"),
        "block_size_float": int(Q.shape[1]),
        "dim_block": info.get("dim_block"),
        "dim_block_lb": info.get("dim_block_lb"),
        "dim_block_status": info.get("status"),
        "algebra_kind": info.get("kind"),
        "algebra_full_on_block": full,
        "floor": floor,
        "E0": E0,
        "width": width,
        "floor_minus_E0": floor - E0,
        "ground_in_block": bool(abs(floor - E0) < 1e-8 * max(width, 1.0)),
        "floor_exact": full,
        "seconds": round(time.monotonic() - t0, 2),
    }


def spectral_width(H, d):
    if d <= 4096:
        w = np.linalg.eigvalsh(H.dense())
        return float(w[-1] - w[0]), float(w[0])
    raise ValueError("H too large for a dense spectrum")


def diagnose(run: dict, time_cap_s=300.0, max_basis=6000, info=None, mem_gb=1.5):
    t0 = time.monotonic()
    pr, pool, cost, psi, pool_name = rebuild(run)
    gens = list(pool) + ([cost] if cost is not None else [])
    final = run["final"]
    H = pr.H
    E = float(np.real(np.vdot(psi, H.matvec(psi))))
    Hpsi = np.asarray(H.matvec(psi), dtype=complex)
    var = float(np.real(np.vdot(Hpsi, Hpsi)) - E * E)
    width, e0 = spectral_width(H, pr.d)
    E0 = pr.E0 if pr.E0 is not None else e0

    if info is None:
        info = exact_block_algebra(pr.psi0, gens, time_cap_s=time_cap_s)
    Q = float_block(pr.psi0, gens)
    b = Q.shape[1]
    HB = restrict(H, Q)
    floor = float(np.linalg.eigvalsh(HB)[0])
    psiB = Q.conj().T @ psi
    phiB = Q.conj().T @ Hpsi
    in_block = float(np.real(np.vdot(psiB, psiB)))
    varB = float(np.real(np.vdot(phiB, phiB)) - E * E)
    full = is_full(info)

    res = {
        "run_id": run["run_id"],
        "problem": run["problem"]["name"],
        "method": run["method"]["name"],
        "pool": pool_name,
        "cost_layer": cost is not None,
        "stop_reason": final.get("stop_reason"),
        "reached": bool(final.get("reached")),
        "steps": final.get("steps"),
        "eps": run["method"]["params"].get("eps"),
        "last_selection_max_g": _logged_max_g(run),
        "E": E,
        "E_json": final["E"],
        "E0": E0,
        "width": width,
        "var": var,
        "var_rel": var / width**2,
        "block_size": info.get("block_size"),
        "block_size_float": b,
        "dim_block": info.get("dim_block"),
        "dim_block_lb": info.get("dim_block_lb"),
        "dim_block_status": info.get("status"),
        "algebra_kind": info.get("kind"),
        "algebra_full_on_block": full,
        "psi_in_block": in_block,
        "floor": floor,
        "floor_minus_E0": floor - E0,
        "floor_exact": full,
        "ground_in_block": bool(abs(floor - E0) < 1e-8 * max(width, 1.0)),
        "E_minus_floor": E - floor,
    }
    if var <= VAR_TOL * width**2:
        res.update(f_block=None, f_alg=None, f_pool=None)
    else:
        res["f_block"] = varB / var
        # single pool operators
        fp = []
        for g in pool:
            M = restrict(g, Q)
            nM = np.linalg.norm(M)
            if nM < 1e-12:
                fp.append(0.0)
                continue
            a = 2 * np.imag(np.vdot(phiB, (M / nM) @ psiB))
            fp.append(a * a / (2 * var))
        res["f_pool"] = float(max(fp)) if fp else None
        res["f_pool_argmax"] = pool[int(np.argmax(fp))].name if fp else None
        if cost is not None and pool:
            CB = restrict(cost, Q)
            fl = []
            for g in pool:
                A = restrict(g, Q)
                C = 1j * (CB @ A - A @ CB)
                C = (C + C.conj().T) / 2
                nC = np.linalg.norm(C)
                if nC < 1e-12:
                    fl.append(0.0)
                    continue
                a = 2 * np.imag(np.vdot(phiB, (C / nC) @ psiB))
                fl.append(a * a / (2 * var))
            res["f_layer"] = float(max(fl))
            res["f_layer_argmax"] = pool[int(np.argmax(fl))].name
        # the algebra
        if full and (info.get("kind") == "u" or (np.allclose(psi.imag, 0) and _real_H(H, pr.d))):
            res["f_alg"] = res["f_block"]
            res["f_alg_how"] = "full algebra on the block: f_alg = f_block"
        elif (
            info.get("dim_block") is not None
            and info["dim_block"] <= max_basis
            and info["dim_block"] * b * b * 16 < mem_gb * 2**30
        ):
            mats = [restrict(g, Q) for g in gens]
            B = float_basis(mats, info["dim_block"])
            res["basis_float_dim"] = int(B.shape[0])
            Xpsi = np.einsum("kij,j->ki", B, psiB)
            a = 2 * np.imag(Xpsi @ phiB.conj())
            res["f_alg"] = float(np.sum(a * a) / (2 * var))
            res["f_alg_how"] = f"float basis of the exact dimension {info['dim_block']}"
            if B.shape[0] != info["dim_block"]:
                res["f_alg_how"] += f" (float basis has {B.shape[0]}: MISMATCH)"
        else:
            res["f_alg"] = None
            res["f_alg_how"] = "algebra on the block not known exactly"
    res["wall"] = classify(res)
    res["seconds"] = round(time.monotonic() - t0, 2)
    return res


def _logged_max_g(run):
    for st in reversed(run.get("steps", [])):
        top = (st.get("selection") or {}).get("top") or []
        if top:
            t = top[0]
            return float(abs(t[2] if len(t) > 2 else t[1]))
    return None


def _real_H(H, d):
    return d <= 4096 and np.allclose(np.imag(H.dense()), 0)


def classify(r: dict) -> str:
    if r["reached"]:
        return "target"
    if r["var_rel"] <= VAR_TOL:
        return "eigenstate"
    fa = r.get("f_alg")
    fp = max(x for x in (r.get("f_pool"), r.get("f_layer"), -1.0) if x is not None)
    fp = None if fp < 0 else fp
    if fa is not None and fa < F_TOL:
        if not r["floor_exact"]:
            return "stationary"  # inside the algebra; whether it is the algebra's limit is not known exactly
        tol = 1e-8 * max(r["width"], 1.0)
        return "algebra" if r["E_minus_floor"] < tol else "trapped"
    if fp is not None and fp < F_TOL and (fa is None or fa >= F_TOL):
        return "pool"
    return "visible"


def problem_kind(spec) -> str:
    try:
        return resolve_spec(dict(spec)).get("type", "?")
    except Exception:  # noqa: BLE001
        return "?"
