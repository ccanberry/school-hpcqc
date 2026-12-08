"""Known upper bounds for early stopping (rung R6) and for the analysis (spec 8.1).

u(d)/su(d): d^2 (d^2 - 1 when every generator is traceless); so(d): d(d-1)/2 for i*(real antisymmetric)
generators; ring/path with X-type generators: 2n(2n-1) / n(2n-1); block-diagonal (symmetry sectors):
sum over blocks of d_b^2 (minus the centre if traceless). Problems put a structural bound in problem.dla['bound'].
"""


def u_bound(d, traceless=False):
    return d * d - (1 if traceless else 0)


def so_bound(d):
    return d * (d - 1) // 2


def blocks_bound(dims, traceless_each=False):
    return sum(b * b - (1 if traceless_each else 0) for b in dims)


def ring_bound(n):
    return 2 * n * (2 * n - 1)


def path_bound(n):
    return n * (2 * n - 1)
