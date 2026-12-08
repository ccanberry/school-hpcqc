"""Families 1 and 2 as configurations of the ADAPT core (methods/grow/adapt.py)."""
from functools import partial

from hpcqc.policy import register
from hpcqc.methods.grow.adapt import AdaptPolicy


def _cfg(name, family, applies, ref, code, doc, needs=(), **defaults):
    cls = type(f"P_{name}", (AdaptPolicy,), {"__doc__": doc})
    register(name, family, applies, reference=ref, code_source=code, needs=needs, doc=doc, **defaults)(cls)


ALL = {"qubit", "feasible", "molecule"}

# Family 1: grow from a pool
_cfg("adapt_vqe", 1, ALL, "Grimsley 2019", "this repo; cross-check qml.AdaptiveOptimizer",
     "ADAPT-VQE: argmax|g| from the pool, append exp(-i t G), re-optimise all", cost_layer=False)
_cfg("adapt_qaoa", 1, {"maxcut", "tsp", "chain", "feasible"}, "Zhu 2022", "cross-check CUDA-Q ADAPT-QAOA tutorial",
     "ADAPT-QAOA: cost layer + argmax|g| mixer, gamma0 = 0.01", cost_layer=True)
_cfg("random_adapt", 0, ALL, "spec control", "this repo", "random selection from the pool (no selection cost)",
     select="random")
_cfg("qubit_adapt", 1, {"molecule"}, "Tang 2021", "no public code", "qubit-ADAPT-VQE (qubit pool)",
     cost_layer=False, pool="qubit")
_cfg("ceo_adapt", 1, {"molecule"}, "Ramoa 2025", "pool and selection from the paper (Sec. II B); repo mafaldaramoa/ceo-adapt-vqe",
     "CEO-ADAPT-VQE*: OVP-CEO pool, MVP-CEO appended when > 1 QE has a nonzero gradient", cost_layer=False,
     pool="ceo_ovp", ceo_variant="mixed")
_cfg("ceo_adapt_ovp", 1, {"molecule"}, "Ramoa 2025", "paper (SI variant)", "CEO-ADAPT-VQE with OVP-CEOs only",
     cost_layer=False, pool="ceo_ovp")
_cfg("qeb_adapt", 1, {"molecule"}, "Yordanov 2021", "no public code",
     "QEB-ADAPT-VQE (n = 1): all single/double qubit excitations over all orbitals", cost_layer=False, pool="qeb_all")
_cfg("tetris_adapt", 1, ALL, "Anastasiou 2024", "no public code",
     "TETRIS-ADAPT: several disjoint-support operators per step", step_rule="tetris")
_cfg("geo_adapt", 1, ALL, "Sohail 2026", "paper (Sec. III, Alg. 1)",
     "Geo-ADAPT: argmax |F^-1 g|, stop on sqrt(g F^-1 g), skip a repeated operator, QNGD inner loop (5 steps)",
     select="geometric_full")
_cfg("geo_adapt_bfgs", 1, ALL, "Sohail 2026 + this repo", "variant",
     "Geo-ADAPT selection with BFGS re-optimisation instead of QNGD", select="geometric_full", geo_inner="bfgs")
_cfg("geo_adapt_spec", 1, ALL, "spec 7", "this repo",
     "spec 7 Geo rule (the pre-2026-12-08 geo_adapt): argmax |(F + 1e-3 I)^-1 g|, max|nu| stop, BFGS, repeats allowed",
     select="geometric_full", geo_eps=1e-3, geo_inner="bfgs", geo_stop="max_nu", geo_skip_repeat=False)
_cfg("geo_adapt_diag", 1, ALL, "spec 7", "variant (not in the paper)",
     "Geo-ADAPT with the diagonal metric, spec 7 form: argmax |g_j / (F_jj + 1e-3)|, max|nu| stop, BFGS",
     select="geometric_diag", geo_eps=1e-3, geo_inner="bfgs", geo_stop="max_nu", geo_skip_repeat=False)
_cfg("dynamic_adapt_qaoa", 1, {"maxcut", "tsp", "chain", "feasible"}, "Yanakiev 2024",
     "paper (Alg. 1, Eq. 16-18)", "Dynamic-ADAPT-QAOA: drop the cost layer when gamma* = 0 is a local minimum (B, C, D test)",
     cost_layer=True, step_rule="dynamic")
_cfg("ahwo_adapt_qaoa", 1, {"onehot"}, "this repo", "variant (pre-2026-12-08 ahwo_qaoa, not Hao's algorithm)",
     "ADAPT-QAOA with rectangle exchanges (real + imaginary) on one-hot TSP", needs=("feasible_start",),
     cost_layer=True, pool="hamming_weight")
_cfg("adapt_dla_weight", 1, ALL, "plan P4a", "this repo", "ADAPT with the dla_weight score |g|/max|g| + c * Delta dim / max Delta dim",
     select="dla_weight")
_cfg("adapt_algebra_aware", 1, ALL, "spec 7 optional / plan P4b", "this repo",
     "ADAPT with |g| / (1 + lambda Delta dim / d0)", select="algebra_aware")
_cfg("adapt_sat_reuse", 1, ALL, "plan P4d", "this repo",
     "ADAPT; when dim g stalls, skip pool scans for q steps (reuse the last ranking)", sat_stop="reuse")
_cfg("adapt_sat_feedback", 1, ALL, "plan P4d", "this repo",
     "ADAPT; when dim g stalls, switch to feedback layers on the selected operators", sat_stop="feedback")

# Family 2: grow and prune
_cfg("pruned_adapt", 2, ALL, "Vaquero-Sabater 2025", "paper (Sec. 3, Eq. 2-5, Alg. 1); code github.com/abelcarreras/VQEmulti",
     "ADAPT + removal of the operator with the largest exp(-10 i/N)/theta^2 if |theta| < 0.1 mean(last 4)",
     prune="pruned_adapt")
_cfg("pruned_adapt_spec", 2, ALL, "spec 7", "this repo", "ADAPT + the spec 7 pruning rule (oldest-first smallest |theta|, undo)",
     prune="pruned_adapt_spec")
_cfg("ha_adapt_placeholder", 2, ALL, "this repo", "variant (pre-2026-12-08 placeholder, not He 2026)",
     "ADAPT + removal of the operator with the smallest E(theta -> 0) - E if below 0.1 max|g|",
     prune="ha_adapt_placeholder")
_cfg("algebraic_prune", 2, ALL, "plan P4e", "this repo", "pruned_adapt that never shrinks the algebra",
     prune="algebraic")

# Family 3 member that reuses the ADAPT selection
_cfg("nova_adapt", 3, ALL, "Tang 2024", "paper (Sec. III, Eq. 5)",
     "NoVa-ADAPT: ADAPT selection, angle -gamma * dE/dtheta (gamma = 1), no re-optimisation", reopt="none",
     angle_rule="gradient_step")
_cfg("nova_adapt_newton", 3, ALL, "Tang 2024", "paper (Eq. 10)",
     "NoVa-ADAPT with the Newton step gamma* = 1/E''(0)", reopt="none", angle_rule="newton")
_cfg("nova_adapt_linesearch", 3, ALL, "this repo", "variant (not in the paper)",
     "NoVa-ADAPT with an exact 1-D line search for the new angle (our pre-2026-12-08 default)", reopt="none",
     angle_rule="exact_1d")

from hpcqc.methods.grow.pect import PectPolicy  # noqa: E402
from hpcqc.methods.grow.dropout import DropoutPolicy  # noqa: E402
from hpcqc.methods.grow.vans import VansPolicy  # noqa: E402
from hpcqc.methods.grow.ha_adapt import HaAdaptPolicy  # noqa: E402
from hpcqc.methods.grow.ahwo import AhwoPolicy  # noqa: E402

register("ahwo_qaoa", 1, {"onehot"}, reference="Hao 2026", code_source="paper (Sec. III C, Fig. 2, Eq. 9, 12)",
         needs=("feasible_start",),
         doc="AHWO-QAOA: multi-angle QAOA, mixer sum grows by Hamming Weight Operators")(AhwoPolicy)

register("ha_adapt", 2, {"molecule"}, reference="He 2026", code_source="paper (Sec. 3, Steps 1-7, Eq. 11)",
         doc="HA-ADAPT-VQE: score |h_i sin 2 theta*_i| from 1-D sub-Hamiltonian VQE, adaptive pruning")(HaAdaptPolicy)

register("pect", 2, ALL, reference="Sim 2021", code_source="no public code (TODO verify)",
         doc="PECT: train a fixed large ansatz with a rotating active parameter set")(PectPolicy)
register("quantum_dropout", 2, {"maxcut", "tsp", "chain", "feasible"}, reference="Wang 2023",
         code_source="tensorcircuit tutorial (ported)", doc="QAOA with clause-thinned cost layers")(DropoutPolicy)
register("vans", 2, {"qubit"}, reference="Bilkis 2023", code_source="rules ported from github.com/matibilkis/qvans",
         doc="VAns: insert identity blocks, simplify, accept if E decreases")(VansPolicy)
