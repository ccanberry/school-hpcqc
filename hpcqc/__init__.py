"""hpcqc: one harness for static and dynamic variational ansaetze.

Static ansaetze (QAOA, HEA-VQE) and dynamic methods (ADAPT families, pruning, feedback, outer search)
are all policies that run in the same loop (hpcqc.policy.grow) on the same exact simulators, with exact
dynamical-Lie-algebra logging (hpcqc.diagnostics.dla). See README.md.
"""
__version__ = "0.2.0"

import os as _os

# BLAS threads (default 1, override with HPCQC_THREADS). Multithreaded BLAS level-1 calls (np.vdot -> zdotc) on
# vectors >= 2^14 are up to 50x slower when several runs share the machine, and the exact DLA is fastest
# single-threaded. Environment first (effective if numpy is not imported yet), threadpoolctl otherwise.
_n = _os.environ.get("HPCQC_THREADS", "1")
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_k, _n)
try:
    from threadpoolctl import threadpool_limits as _tl
    _tl(int(_n), user_api="blas")
except ImportError:
    pass
