"""Deep-circuit variance predicted from the Lie algebra (Ragone et al. 2024, Nat. Commun., arXiv:2309.09342).

Theorem 1 (Ragone 2024): if O in ig or rho in ig, and the circuit forms a 2-design on each simple / abelian
component of G = e^g, then
    Var_theta[l] = sum_j P_{g_j}(rho) P_{g_j}(O) / dim(g_j)          (simple ideals g_j only; the centre drops out)
with the g-purity P_g(H) = sum_a Tr[B_a H]^2 over an HS-orthonormal Hermitian basis {B_a} of i g.

Gradient (our derivation, the "straightforward modification" the paper mentions): for a gate exp(-i t A) in the
middle of a deep circuit, U = U_after exp(-i t A) U_before with U_after, U_before independent and Haar on G.
With X = U_after^dag O U_after (in i g) and Y = the projection of U_before rho U_before^dag onto i g,
dl/dt = <Y, i[A, X]>. The adjoint action of a simple ideal is a real irreducible orthogonal representation, so
E[Y Y^T] = P_j(rho)/dim_j * 1 and E[X X^T] = P_j(O)/dim_j * 1 on each ideal; cross terms vanish (zero means), hence
    Var[dl/dt] = sum_j P_{g_j}(rho) P_{g_j}(O) ||ad_A||_{F,j}^2 / dim(g_j)^2,
    ||ad_A||_{F,j}^2 = sum_{a in g_j} ||[A, B_a]||_HS^2          (= 2 D Tr A^2 - 2 (Tr A)^2 for g_j = su(D)).

Real orthogonal case (molecular pools on the HF block): generators are i*(real antisymmetric), the HF state is real
and O = H is real symmetric, so O is NOT in i g (its projection onto i so(N) is 0) and Theorem 1 does not apply.
If the block algebra is all of so(N) (dim N(N-1)/2, checked exactly), the deep circuit maps the HF vector to a
uniformly random point v of the real unit sphere S^{N-1}, so exactly
    Var[l] = 2 (Tr O_b^2 - (Tr O_b)^2 / N) / (N (N + 2)),
    dl/dt = v^T M v with M = O' A - A O' (O' = W^T O_b W, W Haar on SO(N)): Var = E_W[2 Tr M^2] / (N (N + 2)),
the last expectation by Monte Carlo over W (scipy.stats.special_ortho_group).

Dimensions: the exact dim g comes from the GF(p) closure (never from floating point). A floating-point orthonormal
basis is built only to compute projections; its size is compared with the exact dimension as a consistency check.
"""

from __future__ import annotations

import numpy as np


def dense(g, d):
    M = np.zeros((d, d), dtype=complex)
    e = np.zeros(d, dtype=complex)
    for k in range(d):
        e[k] = 1.0
        M[:, k] = g.matvec(e)
        e[k] = 0.0
    return M


def involution_sectors(perm):
    """Isometries onto the +1 / -1 eigenspaces of the permutation involution `perm` (d x d+, d x d-)."""
    d = len(perm)
    plus, minus = [], []
    for k in range(d):
        j = int(perm[k])
        if j == k:
            v = np.zeros(d)
            v[k] = 1
            plus.append(v)
        elif k < j:
            v = np.zeros(d)
            v[k] = v[j] = 2**-0.5
            plus.append(v.copy())
            v[j] = -(2**-0.5)
            minus.append(v)
    return [np.array(plus).T, np.array(minus).T]


def commutes_with_perm(M, perm):
    return np.allclose(M[np.ix_(perm, perm)], M, atol=1e-12)


def float_basis(gens, max_dim, tol=1e-9):
    """HS-orthonormal basis (Hermitian d x d) of i * Lie<i G> by BFS closure with brackets against the generators.
    Returns an array (m, d, d). Raises if it exceeds max_dim (the exact dimension)."""
    d = gens[0].shape[0]
    B = np.zeros((max_dim + 1, d * d), dtype=complex)
    m = 0
    scale = max(np.linalg.norm(g) for g in gens)

    def add(X):
        nonlocal m
        x = X.reshape(-1).copy()
        for _ in range(2):
            if m:
                x -= B[:m].T @ (B[:m].conj() @ x)
        n = np.linalg.norm(x)
        if n > tol * max(scale, np.linalg.norm(X), 1e-300):
            if m >= max_dim + 1:
                raise RuntimeError("float closure exceeds the exact dimension")
            B[m] = x / n
            m += 1
            return True
        return False

    frontier = []
    for g in gens:
        if add(g):
            frontier.append(m - 1)
    while frontier:
        new = []
        for i in frontier:
            X = B[i].reshape(d, d)
            for g in gens:
                Y = 1j * (g @ X - X @ g)
                Y = (Y + Y.conj().T) / 2
                if add(Y):
                    new.append(m - 1)
                    if m > max_dim:
                        raise RuntimeError(f"float closure exceeds the exact dimension {max_dim}")
        frontier = new
    return B[:m].reshape(m, d, d)


def _realvec(X):
    """Hermitian d x d -> real vector (Re, Im) whose dot product equals the HS inner product Tr[X Y]."""
    v = X.reshape(X.shape[0], -1) if X.ndim == 3 else X.reshape(1, -1)
    return np.concatenate([v.real, v.imag], axis=1)


def split_center(B, gens, tol=1e-9):
    """Centre (elements commuting with every generator) and its orthogonal complement [g, g], as Hermitian
    orthonormal bases. Real arithmetic: coefficient vectors c in R^m with sum_a c_a i[G, B_a] = 0 for all G."""
    m, d, _ = B.shape
    rows = []
    for g in gens:
        C = 1j * (np.einsum("ij,ajk->aik", g, B) - np.einsum("aij,jk->aik", B, g))
        rows.append(_realvec(C))
    Mt = np.concatenate(rows, axis=1)  # m x (K 2 d^2), real
    U, s, _ = np.linalg.svd(Mt, full_matrices=False)  # U is m x m whenever m <= columns
    smax = s.max() if s.size else 1.0
    rank = int(np.sum(s > 1e3 * tol * smax))
    Bc = np.einsum("ak,aij->kij", U[:, rank:], B)
    Bs = np.einsum("ak,aij->kij", U[:, :rank], B)
    return Bc, Bs


def _herm_normalise(X):
    H = (X + X.conj().T) / 2
    if np.linalg.norm(H) < 1e-8 * max(np.linalg.norm(X), 1e-300):
        H = (1j * X + (1j * X).conj().T) / 2
    return H / np.linalg.norm(H)


def _orthonormalise(Bs, tol=1e-9):
    if len(Bs) == 0:
        return Bs
    m, d, _ = Bs.shape
    V = Bs.reshape(m, -1)
    # Hermitian matrices: HS inner product is real; orthonormalise in the real span
    R = np.concatenate([V.real, V.imag], axis=1)
    Qm, Rm = np.linalg.qr(R.T)
    keep = np.abs(np.diag(Rm)) > tol * np.abs(np.diag(Rm)).max()
    Qm = Qm[:, keep].T
    W = Qm[:, : d * d] + 1j * Qm[:, d * d :]
    return W.reshape(-1, d, d)


def casimir_ideals(Bs, max_cost=1e11, rel_gap=1e-6):
    """Split the semisimple part into ideals by the eigenvalues of the adjoint Casimir sum_a ad_{B_a}^2 (one
    eigenvalue per simple ideal; ideals with equal Casimir values stay merged, flagged). Skipped (returns one
    block, flagged "assumed simple") above max_cost flops."""
    m, d, _ = Bs.shape
    if m == 0:
        return [], "empty"
    if m * m * d**3 * 2 > max_cost:
        return [Bs], "assumed simple (Casimir check too costly)"
    Q = np.einsum("aij,ajk->ik", Bs, Bs)
    V = Bs.reshape(m, -1)
    K = np.zeros((m, m))
    for b in range(m):
        X = Bs[b]
        S = np.einsum("aij,jk,akl->il", Bs, X, Bs, optimize=True)
        KX = Q @ X + X @ Q - 2 * S
        K[:, b] = (V.conj() @ KX.reshape(-1)).real  # HS coefficients (real for Hermitian KX)
    K = (K + K.T) / 2
    w, Ev = np.linalg.eigh(K)
    groups = []
    start = 0
    for i in range(1, m + 1):
        if i == m or abs(w[i] - w[start]) > rel_gap * max(abs(w).max(), 1e-300) * 1e3:
            groups.append((start, i))
            start = i
    out = []
    for a, b in groups:
        out.append(np.einsum("ak,aij->kij", Ev[:, a:b], Bs))  # Ev orthogonal, Bs orthonormal -> orthonormal
    note = (
        "simple (one Casimir eigenvalue)" if len(out) == 1 else f"{len(out)} Casimir eigenvalues -> {len(out)} ideals"
    )
    return out, note


def purity(Hm, Bj):
    return float(np.sum(np.einsum("aij,ji->a", Bj, Hm).real ** 2)) if len(Bj) else 0.0


def ad_norm2(A, Bj):
    if len(Bj) == 0:
        return 0.0
    C = np.einsum("ij,ajk->aik", A, Bj) - np.einsum("aij,jk->aik", Bj, A)
    return float(np.sum(np.abs(C) ** 2))


def su_formulas(Hm, D):
    return float(np.trace(Hm @ Hm).real - np.trace(Hm).real ** 2 / D)


def su_ad_norm2(A, D):
    return float(2 * D * np.trace(A @ A).real - 2 * np.trace(A).real ** 2)


def predict_unitary(gens, O, psi, pool_mats, pool_hs2, sectors, sector_full=None, max_basis=4000):
    """Theorem-1 prediction for loss and mid-gradient variance. sectors: list of isometries (d x d_j) on which the
    algebra acts block-diagonally; sector_full[j] = True if the exact dimension shows g restricted to sector j is all
    of u(d_j) (then su(d_j) formulas are used instead of a float basis)."""
    rho = np.outer(psi, psi.conj())
    out = {"ideals": [], "notes": []}
    var_l = 0.0
    var_g = np.zeros(len(pool_mats))
    for j, S in enumerate(sectors):
        Dj = S.shape[1]
        Gj = [S.conj().T @ g @ S for g in gens]
        Oj, rj = S.conj().T @ O @ S, S.conj().T @ rho @ S
        Aj = [S.conj().T @ A @ S for A in pool_mats]
        if sector_full and sector_full[j]:
            dim = Dj * Dj - 1
            Pr, Po = su_formulas(rj, Dj), su_formulas(Oj, Dj)
            ad = np.array([su_ad_norm2(A, Dj) for A in Aj])
            ideals = [("su(%d) [exact dim shows u(%d)]" % (Dj, Dj), dim, Pr, Po, ad, None)]
            out["notes"].append(f"sector {j}: d={Dj}, full u({Dj}) by exact dimension -> su({Dj}) formulas")
        else:
            B = float_basis(Gj, max_basis)
            Bc, Bs = split_center(B, Gj)
            parts, note = casimir_ideals(Bs)
            out["notes"].append(
                f"sector {j}: d={Dj}, float basis {len(B)} = centre {len(Bc)} + semisimple {len(Bs)}; {note}"
            )
            ideals = []
            for Bk in parts:
                Pr, Po = purity(rj, Bk), purity(Oj, Bk)
                ad = np.array([ad_norm2(A, Bk) for A in Aj])
                resid_O = float(np.linalg.norm(Oj - np.einsum("a,aij->ij", np.einsum("aij,ji->a", B, Oj).real, B)))
                ideals.append((f"ideal of dim {len(Bk)}", len(Bk), Pr, Po, ad, resid_O))
            out.setdefault("float_dims", []).append(
                {"sector": j, "g": len(B), "centre": len(Bc), "semisimple": len(Bs)}
            )
        for name, dim, Pr, Po, ad, res in ideals:
            var_l += Pr * Po / dim
            var_g += Pr * Po * ad / dim**2
            out["ideals"].append(
                {
                    "sector": j,
                    "ideal": name,
                    "dim": dim,
                    "P_rho": Pr,
                    "P_O": Po,
                    "loss_term": Pr * Po / dim,
                    "O_residual_outside_g": res,
                }
            )
    out["var_loss"] = var_l
    out["var_grad"] = float(np.mean(var_g))
    out["var_grad_norm"] = float(np.mean(var_g / np.asarray(pool_hs2)))
    return out


def predict_orthogonal(O_block, pool_blocks, pool_hs2, W_samples=400, seed=0):
    """Deep-circuit loss / mid-gradient variance for SO(N) acting on R^N with a real start vector."""
    from scipy.stats import special_ortho_group

    Ob = np.real(O_block)
    N = Ob.shape[0]
    var_l = 2 * (np.trace(Ob @ Ob) - np.trace(Ob) ** 2 / N) / (N * (N + 2))
    rng = np.random.default_rng(seed)
    Ws = special_ortho_group.rvs(N, size=W_samples, random_state=rng)
    vg = []
    for A in pool_blocks:
        Ar = np.real(-1j * A)  # G = i A_real  ->  A_real = -i G (real antisymmetric)
        t = 0.0
        for W in Ws:
            Op = W.T @ Ob @ W
            M = Op @ Ar - Ar @ Op
            t += 2 * np.trace(M @ M)
        vg.append(t / len(Ws) / (N * (N + 2)))
    vg = np.array(vg)
    return {
        "var_loss": float(var_l),
        "var_grad": float(vg.mean()),
        "var_grad_norm": float(np.mean(vg / np.asarray(pool_hs2))),
        "N": N,
        "O_projection_onto_i_so(N)": 0.0,
    }


def sample_deep(pr, pool, depth, S=300, seed=0, cost_layer=None):
    """Same ensemble as gradvar.fixed_depth (random pool operator per layer, cost layer with scaled H_C); returns
    the loss variance and the mid-gradient variance (raw and divided by ||A||_HS^2)."""
    from hpcqc.core.ir import Op
    from hpcqc.diagnostics.gradvar import C_COST, _hs2, cost_scale
    from hpcqc.sim import numpy_sv as sv

    if cost_layer is None:
        from hpcqc.problems.base import default_cost_layer

        cost_layer = default_cost_layer(pr)
    rng = np.random.default_rng(seed)
    d = pr.d
    scale = cost_scale(pr.HC, d)[1] if cost_layer else 1.0
    mid = depth // 2
    norms, E, g_raw, g_nrm = {}, [], [], []
    for _ in range(S):
        ops, params = [], []
        for l in range(depth):
            A = pool[int(rng.integers(len(pool)))]
            if cost_layer:
                ops.append(Op(pr.HC, len(params), 1.0 / scale))
                params.append(rng.uniform(0, 2 * np.pi) * C_COST)
            ops.append(Op(A, len(params), 1.0))
            if l == mid:
                k_mid, A_mid = len(params), A
            params.append(rng.uniform(0, 2 * np.pi))
        e, g = sv.energy_grad(ops, np.array(params), pr.psi0, pr.H, n_params=len(params))
        if A_mid.name not in norms:
            norms[A_mid.name] = _hs2(A_mid, d)
        E.append(e)
        g_raw.append(g[k_mid])
        g_nrm.append(g[k_mid] / np.sqrt(norms[A_mid.name]))
    return {
        "depth": depth,
        "S": S,
        "var_loss": float(np.var(E, ddof=1)),
        "mean_loss": float(np.mean(E)),
        "var_grad": float(np.var(g_raw, ddof=1)),
        "var_grad_norm": float(np.var(g_nrm, ddof=1)),
    }
