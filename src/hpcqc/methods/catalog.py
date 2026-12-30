"""The method catalogue: every method the harness can run, in one table.

One entry per method: the policy class that implements it, its family, the problems it applies to, its reference and
code source, the parameters that distinguish it from its class defaults, and the metadata the tools need:
    demo     (preset, params, what to look for)    `hpcqc demo <method>` and the per-method smoke tests
    proxy    {lane: measured method key}          run-time estimate when the wall study has no run of this method
    dla      "grow" | "fixed"                       DLA cost class for estimates (fixed = one generator set per run)
    rounds   default rounds for estimates when the config gives none (feedback methods: 400 layers)
To add a method: write its policy class (or reuse one with different params) and add one `_m(...)` entry here.
The paper rule of each method is written in the docstring of its class / rule module (`hpcqc explain <method>`).
"""

from hpcqc.methods.feedback.falqon import FalqonPolicy, FqaPolicy, FqaPoolPolicy
from hpcqc.methods.feedback.falqon_c import FalqonC
from hpcqc.methods.feedback.large_steps import BlsFalqon, SoFalqon
from hpcqc.methods.grow.adapt import AdaptPolicy
from hpcqc.methods.grow.ahwo import AhwoPolicy
from hpcqc.methods.grow.ama import AmaPolicy
from hpcqc.methods.grow.dropout import DropoutPolicy
from hpcqc.methods.grow.ha_adapt import HaAdaptPolicy
from hpcqc.methods.grow.pect import PectPolicy
from hpcqc.methods.grow.vans import VansPolicy
from hpcqc.methods.registry import add
from hpcqc.methods.search.adapter_base import AdapterPolicy
from hpcqc.methods.static.qaoa import (
    HeaVqePolicy,
    HvaPolicy,
    LayerwisePolicy,
    MaQaoaPolicy,
    QaoaPolicy,
    UccsdPolicy,
    XqaoaPolicy,
)

ALL = {"qubit", "feasible", "molecule"}  # every problem kind
COST = {"maxcut", "tsp", "chain", "feasible", "qcbo", "nae3sat", "maxsat", "qubo"}  # problems with a cost Hamiltonian H_C


def _m(
    name, cls, family, *, applies, ref, code, doc, needs=(), demo=None, proxy=None, dla="grow", rounds=None, params=None
):
    add(
        name,
        cls,
        family,
        applies=applies,
        reference=ref,
        code_source=code,
        doc=doc,
        needs=needs,
        demo=demo,
        proxy=proxy or {},
        dla=dla,
        rounds=rounds,
        params=params or {},
    )


# ----------------------------------------------------------------------------------------------------
# Family 0: static ansaetze and controls

_m(
    "random_adapt",
    AdaptPolicy,
    0,
    applies=ALL,
    ref="spec control",
    code="this repo",
    doc="random selection from the pool (no selection cost)",
    demo=("maxcut6", {}, "random operator each step: the control for gradient selection"),
    proxy={"molecule": "adapt_vqe[fermionic]", "tsp": "adapt_qaoa[{pool}]"},
    params={"select": "random"},
)
_m(
    "qaoa",
    QaoaPolicy,
    0,
    applies=COST,
    ref="Farhi 2014",
    code="this repo",
    doc="fixed-depth QAOA, all layers optimised together",
    demo=("maxcut6", {"p": 4}, "all p layers optimised together"),
    proxy={"maxcut": "qaoa_layerwise", "tsp": "qaoa_layerwise"},
    dla="fixed",
    rounds=1,
)
_m(
    "qaoa_layerwise",
    LayerwisePolicy,
    0,
    applies=COST,
    ref="spec control",
    code="this repo",
    doc="layerwise QAOA: one fixed-mixer layer per step, re-optimise all",
    demo=("maxcut6", {}, "one fixed-mixer layer per step, r rises step by step"),
    dla="fixed",
)
_m(
    "uccsd",
    UccsdPolicy,
    0,
    applies={"molecule"},
    ref="Peruzzo 2014, as the rival in Grimsley 2019",
    code="this repo",
    doc="UCCSD: all single and double excitations at once, one Trotter step, all angles trained together",
    demo=("h4", {}, "a fixed circuit from chemistry, no growth"),
    proxy={"molecule": "adapt_vqe[fermionic]"},
    dla="fixed",
)
_m(
    "ma_qaoa",
    MaQaoaPolicy,
    0,
    applies={"maxcut", "qubo", "chain"},
    ref="Herrman 2022",
    code="this repo",
    doc="Multi-angle QAOA: the circuit of QAOA with an angle of its own for every edge and every node",
    demo=("maxcut6", {}, "a fixed circuit with many angles, no growth"),
    proxy={"maxcut": "qaoa_layerwise"},
    dla="fixed",
)
_m(
    "xqaoa",
    XqaoaPolicy,
    0,
    applies={"maxcut", "qubo"},
    ref="Vijendran 2024",
    code="this repo",
    doc="XQAOA: multi-angle QAOA with a Y rotation on every node; one layer, many starts",
    demo=("maxcut6", {}, "its two-qubit gates switch themselves off"),
    proxy={"maxcut": "qaoa_layerwise"},
    dla="fixed",
)
_m(
    "hva",
    HvaPolicy,
    0,
    applies={"spin"},
    ref="Wiersema 2020",
    code="this repo",
    doc="Hamiltonian variational ansatz: the parts of the spin Hamiltonian in turn, one more layer per step, all angles trained",
    demo=("heis6", {}, "a fixed circuit from physics, no growth"),
    proxy={"maxcut": "qaoa_layerwise"},
    dla="fixed",
)
_m(
    "hea_vqe",
    HeaVqePolicy,
    0,
    applies={"molecule", "qubit"},
    ref="Kandala 2017",
    code="this repo",
    doc="hardware-efficient ansatz (Rot + CNOT ring)",
    demo=("h2", {"layers": 2}, "hardware-efficient ansatz, no growth"),
    proxy={"maxcut": "qaoa_layerwise"},
    dla="fixed",
)

# ----------------------------------------------------------------------------------------------------
# Family 1: grow from a pool

_m(
    "adapt_vqe",
    AdaptPolicy,
    1,
    applies=ALL,
    ref="Grimsley 2019",
    code="this repo; cross-check qml.AdaptiveOptimizer",
    doc="ADAPT-VQE: argmax|g| from the pool, append exp(-i t G), re-optimise all",
    demo=("h4", {}, "fermionic pool, chemical accuracy in about 14-19 steps"),
    proxy={"maxcut": "adapt_qaoa[multi_qubit]", "molecule": "adapt_vqe[fermionic]", "tsp": "adapt_qaoa[{pool}]"},
    params={"cost_layer": False},
)
_m(
    "adapt_qaoa",
    AdaptPolicy,
    1,
    applies=COST,
    ref="Zhu 2022",
    code="cross-check CUDA-Q ADAPT-QAOA tutorial",
    doc="ADAPT-QAOA: cost layer + argmax|g| mixer, gamma0 = 0.01",
    demo=("maxcut6", {}, "exact cut in about 3 layers"),
    params={"cost_layer": True},
)
_m(
    "qubit_adapt",
    AdaptPolicy,
    1,
    applies={"molecule"},
    ref="Tang 2021",
    code="no public code",
    doc="qubit-ADAPT-VQE (qubit pool)",
    demo=("h4", {}, "qubit pool, chemical accuracy near step 14"),
    proxy={"maxcut": "adapt_qaoa[multi_qubit]"},
    params={"cost_layer": False, "pool": "qubit"},
)
_m(
    "ceo_adapt",
    AdaptPolicy,
    1,
    applies={"molecule"},
    ref="Ramoa 2025",
    code="pool and selection from the paper (Sec. II B); repo mafaldaramoa/ceo-adapt-vqe",
    doc="CEO-ADAPT-VQE*: OVP-CEO pool, MVP-CEO appended when > 1 QE has a nonzero gradient",
    demo=("h4", {}, "CEO-ADAPT-VQE*: OVP-CEOs, MVP-CEO when > 1 QE has a nonzero gradient"),
    params={"cost_layer": False, "pool": "ceo_ovp", "ceo_variant": "mixed"},
)
_m(
    "ceo_adapt_ovp",
    AdaptPolicy,
    1,
    applies={"molecule"},
    ref="Ramoa 2025",
    code="paper (SI variant)",
    doc="CEO-ADAPT-VQE with OVP-CEOs only",
    demo=("h4", {}, "CEO-ADAPT-VQE with OVP-CEOs only"),
    proxy={"molecule": "adapt_vqe[fermionic]"},
    params={"cost_layer": False, "pool": "ceo_ovp"},
)
_m(
    "qeb_adapt",
    AdaptPolicy,
    1,
    applies={"molecule"},
    ref="Yordanov 2021",
    code="no public code",
    doc="QEB-ADAPT-VQE (n = 1): all single/double qubit excitations over all orbitals",
    demo=("h4", {}, "QEB pool of the paper: all single/double qubit excitations (238 for H4)"),
    params={"cost_layer": False, "pool": "qeb_all"},
)
_m(
    "tetris_adapt",
    AdaptPolicy,
    1,
    applies=ALL,
    ref="Anastasiou 2024",
    code="no public code",
    doc="TETRIS-ADAPT: several disjoint-support operators per step",
    demo=("h4", {}, "several disjoint operators per step: fewer steps than adapt_vqe"),
    proxy={"molecule": "tetris_adapt[fermionic]", "tsp": "adapt_qaoa[{pool}]"},
    params={"step_rule": "tetris"},
)
_m(
    "geo_adapt",
    AdaptPolicy,
    1,
    applies=ALL,
    ref="Sohail 2026",
    code="paper (Sec. III, Alg. 1)",
    doc="Geo-ADAPT: argmax |F^-1 g|, stop on sqrt(g F^-1 g), skip a repeated operator, QNGD inner loop (5 steps)",
    demo=("h4", {}, "argmax |F^-1 g|, QNGD inner loop (5 steps, eta 0.1); may jump (paper too)"),
    proxy={"molecule": "qubit_adapt", "tsp": "geo_adapt[city]"},
    params={"select": "geometric_full"},
)
_m(
    "adapt_visibility",
    AdaptPolicy,
    1,
    applies=ALL,
    ref="this repo (Robertson bound)",
    code="variant",
    doc="ADAPT with selection by visibility |g_j| / dG_j (energy slope per unit of state motion); BFGS, max|g| stop",
    demo=("maxcut6", {}, "picks argmax |g_j| / dG_j instead of argmax |g_j|; everything else as ADAPT-QAOA"),
    proxy={"maxcut": "geo_adapt_diag[multi_qubit]", "molecule": "qubit_adapt", "tsp": "geo_adapt[city]"},
    params={"select": "visibility"},
)
_m(
    "geo_adapt_bfgs",
    AdaptPolicy,
    1,
    applies=ALL,
    ref="Sohail 2026 + this repo",
    code="variant",
    doc="Geo-ADAPT selection with BFGS re-optimisation instead of QNGD",
    demo=("h4", {}, "Geo-ADAPT selection with BFGS re-optimisation"),
    proxy={"maxcut": "geo_adapt_diag[multi_qubit]", "molecule": "qubit_adapt", "tsp": "geo_adapt[city]"},
    params={"select": "geometric_full", "geo_inner": "bfgs"},
)
_m(
    "geo_adapt_spec",
    AdaptPolicy,
    1,
    applies=ALL,
    ref="spec 7",
    code="this repo",
    doc="spec 7 Geo rule (the pre-2026-12-08 geo_adapt): argmax |(F + 1e-3 I)^-1 g|, max|nu| stop, BFGS, repeats allowed",
    demo=("maxcut6", {}, "spec 7 Geo rule: ridge (F + 1e-3 I)^-1 g, BFGS (the pre-fix geo_adapt)"),
    proxy={"maxcut": "geo_adapt_diag[multi_qubit]", "molecule": "qubit_adapt", "tsp": "geo_adapt[city]"},
    params={
        "select": "geometric_full",
        "geo_eps": 0.001,
        "geo_inner": "bfgs",
        "geo_stop": "max_nu",
        "geo_skip_repeat": False,
    },
)
_m(
    "geo_adapt_diag",
    AdaptPolicy,
    1,
    applies=ALL,
    ref="spec 7",
    code="variant (not in the paper)",
    doc="Geo-ADAPT with the diagonal metric, spec 7 form: argmax |g_j / (F_jj + 1e-3)|, max|nu| stop, BFGS",
    demo=("maxcut6", {}, "natural-gradient score with the diagonal metric (our variant)"),
    proxy={"molecule": "adapt_vqe[fermionic]", "tsp": "geo_adapt[city]"},
    params={
        "select": "geometric_diag",
        "geo_eps": 0.001,
        "geo_inner": "bfgs",
        "geo_stop": "max_nu",
        "geo_skip_repeat": False,
    },
)
_m(
    "dynamic_adapt_qaoa",
    AdaptPolicy,
    1,
    applies=COST,
    ref="Yanakiev 2024",
    code="paper (Alg. 1, Eq. 16-18)",
    doc="Dynamic-ADAPT-QAOA: drop the cost layer when gamma* = 0 is a local minimum (B, C, D test)",
    demo=("maxcut6", {"p_max": 12}, "B/C/D test drops the cost layer when gamma* = 0 is a minimum"),
    proxy={"tsp": "adapt_qaoa[{pool}]"},
    params={"cost_layer": True, "step_rule": "dynamic"},
)
_m(
    "ahwo_adapt_qaoa",
    AdaptPolicy,
    1,
    applies={"onehot"},
    ref="this repo",
    code="variant (pre-2026-12-08 ahwo_qaoa, not Hao's algorithm)",
    doc="ADAPT-QAOA with rectangle exchanges (real + imaginary) on one-hot TSP",
    needs={"feasible_start"},
    demo=("tsp4xy", {}, "our ADAPT-QAOA variant with rectangle exchanges"),
    proxy={"maxcut": "adapt_qaoa[multi_qubit]"},
    params={"cost_layer": True, "pool": "hamming_weight"},
)
_m(
    "adapt_dla_weight",
    AdaptPolicy,
    1,
    applies=ALL,
    ref="plan P4a",
    code="this repo",
    doc="ADAPT with the dla_weight score |g|/max|g| + c * Delta dim / max Delta dim",
    demo=("tsp5f", {"pool": "city"}, "P4a: score mixes |g| and the algebra growth"),
    proxy={"maxcut": "adapt_qaoa[multi_qubit]", "molecule": "adapt_vqe[fermionic]", "tsp": "adapt_qaoa[{pool}]"},
    params={"select": "dla_weight"},
)
_m(
    "adapt_algebra_aware",
    AdaptPolicy,
    1,
    applies=ALL,
    ref="spec 7 optional / plan P4b",
    code="this repo",
    doc="ADAPT with |g| / (1 + lambda Delta dim / d0)",
    demo=("tsp5f", {"pool": "city"}, "P4b: |g| / (1 + lambda Delta dim / d0)"),
    proxy={"maxcut": "adapt_qaoa[multi_qubit]", "molecule": "adapt_vqe[fermionic]", "tsp": "adapt_qaoa[{pool}]"},
    params={"select": "algebra_aware"},
)
_m(
    "adapt_dla_capped",
    AdaptPolicy,
    1,
    applies=ALL,
    ref="this thesis (hard algebra cap)",
    code="this repo",
    doc="ADAPT that never lets dim g exceed c * n^k: best-|g| candidate that keeps the algebra under the cap",
    demo=("maxcut6", {"dla_cap_c": 1.0}, "the cap rejects high-|g| operators once dim g nears c*n^2"),
    proxy={"maxcut": "adapt_qaoa[multi_qubit]", "molecule": "adapt_vqe[fermionic]", "tsp": "adapt_qaoa[{pool}]"},
    params={"select": "dla_cap"},
)
_m(
    "adapt_sat_reuse",
    AdaptPolicy,
    1,
    applies=ALL,
    ref="plan P4d",
    code="this repo",
    doc="ADAPT; when dim g stalls, skip pool scans for q steps (reuse the last ranking)",
    demo=("tsp5f", {"pool": "city"}, "P4d: skip pool scans while dim g is flat"),
    proxy={"maxcut": "adapt_qaoa[multi_qubit]", "molecule": "adapt_vqe[fermionic]", "tsp": "adapt_qaoa[{pool}]"},
    params={"sat_stop": "reuse"},
)
_m(
    "adapt_sat_feedback",
    AdaptPolicy,
    1,
    applies=ALL,
    ref="plan P4d",
    code="this repo",
    doc="ADAPT; when dim g stalls, switch to feedback layers on the selected operators",
    demo=("tsp5f", {"pool": "city"}, "P4d: feedback layers while dim g is flat"),
    proxy={"maxcut": "adapt_qaoa[multi_qubit]", "molecule": "adapt_vqe[fermionic]", "tsp": "adapt_qaoa[{pool}]"},
    params={"sat_stop": "feedback"},
)
_m(
    "ahwo_qaoa",
    AhwoPolicy,
    1,
    applies={"onehot", "qcbo"},
    ref="Hao 2026",
    code="paper (Sec. III C, Fig. 2, Eq. 9, 12)",
    doc="AHWO-QAOA: multi-angle QAOA, mixer sum grows by Hamming Weight Operators",
    needs={"feasible_start"},
    demo=("tsp4xy", {}, "multi-angle QAOA, mixer sum grows; feasibility stays exactly 1"),
    proxy={"maxcut": "adapt_qaoa[multi_qubit]"},
)

_m(
    "ama_qaoa_plus",
    AmaPolicy,
    1,
    applies={"mis"},
    ref="Ni 2024",
    code="paper (Algorithm 1, Table I); its code link is dead",
    doc="AMA-QAOA+: layers of constraint-keeping moves, chosen by average slope and energy at random angles",
    needs={"feasible_start"},
    demo=("mis8", {}, "every answer obeys the rule; several moves per layer"),
    proxy={"maxcut": "adapt_qaoa[multi_qubit]"},
    rounds=30,
)

# ----------------------------------------------------------------------------------------------------
# Family 2: grow and prune

_m(
    "pruned_adapt",
    AdaptPolicy,
    2,
    applies=ALL,
    ref="Vaquero-Sabater 2025",
    code="paper (Sec. 3, Eq. 2-5, Alg. 1); code github.com/abelcarreras/VQEmulti",
    doc="ADAPT + removal of the operator with the largest exp(-10 i/N)/theta^2 if |theta| < 0.1 mean(last 4)",
    demo=("h4", {}, "decision factor exp(-10 i/N)/theta^2; stops on an add/remove cycle"),
    proxy={"molecule": "pruned_adapt[fermionic]", "tsp": "adapt_qaoa[{pool}]"},
    params={"prune": "pruned_adapt"},
)
_m(
    "pruned_adapt_spec",
    AdaptPolicy,
    2,
    applies=ALL,
    ref="spec 7",
    code="this repo",
    doc="ADAPT + the spec 7 pruning rule (oldest-first smallest |theta|, undo)",
    demo=("maxcut8", {}, "spec 7 rule: removes small old angles, undo if E rises"),
    proxy={"maxcut": "pruned_adapt[multi_qubit]", "molecule": "pruned_adapt[fermionic]", "tsp": "adapt_qaoa[{pool}]"},
    params={"prune": "pruned_adapt_spec"},
)
_m(
    "ha_adapt_placeholder",
    AdaptPolicy,
    2,
    applies=ALL,
    ref="this repo",
    code="variant (pre-2026-12-08 placeholder, not He 2026)",
    doc="ADAPT + removal of the operator with the smallest E(theta -> 0) - E if below 0.1 max|g|",
    demo=("h4", {}, "our old placeholder rule (removal by E(theta -> 0) - E)"),
    proxy={"maxcut": "pruned_adapt[multi_qubit]", "molecule": "ha_adapt[fermionic]"},
    params={"prune": "ha_adapt_placeholder"},
)
_m(
    "algebraic_prune",
    AdaptPolicy,
    2,
    applies=ALL,
    ref="plan P4e",
    code="this repo",
    doc="pruned_adapt that never shrinks the algebra",
    demo=("tsp5f", {"pool": "city"}, "prunes only when dim g does not shrink"),
    proxy={"maxcut": "pruned_adapt[multi_qubit]", "molecule": "pruned_adapt[fermionic]", "tsp": "adapt_qaoa[{pool}]"},
    params={"prune": "algebraic"},
)
_m(
    "ha_adapt",
    HaAdaptPolicy,
    2,
    applies={"molecule"},
    ref="He 2026",
    code="paper (Sec. 3, Steps 1-7, Eq. 11)",
    doc="HA-ADAPT-VQE: score |h_i sin 2 theta*_i| from 1-D sub-Hamiltonian VQE, adaptive pruning",
    demo=("h4", {}, "score |h sin 2 theta*| from 1-D sub-Hamiltonian VQE; adaptive pruning"),
    proxy={"maxcut": "pruned_adapt[multi_qubit]", "molecule": "adapt_vqe[fermionic]"},
)
_m(
    "pect",
    PectPolicy,
    2,
    applies=ALL,
    ref="Sim 2021",
    code="no public code; paper (Sec. II, Alg. 1, Eq. 1)",
    doc="PECT: train a fixed large ansatz with a rotating active parameter set",
    demo=("h4", {}, "rotating active subset, adaptive pruning threshold (sparsity 0.5)"),
    proxy={"maxcut": "quantum_dropout"},
)
_m(
    "quantum_dropout",
    DropoutPolicy,
    2,
    applies=COST,
    needs={"cost_terms"},
    ref="Wang 2023",
    code="tensorcircuit tutorial (ported)",
    doc="QAOA with clause-thinned cost layers",
    demo=("maxcut6", {}, "drop 50 % of the clauses no low-lying excited state violates"),
    proxy={"tsp": "qaoa_layerwise"},
    dla="fixed",
)
_m(
    "vans",
    VansPolicy,
    2,
    applies={"qubit"},
    ref="Bilkis 2023",
    code="rules ported from github.com/matibilkis/qvans",
    doc="VAns: insert identity blocks, simplify, accept if E decreases",
    demo=("tfim4", {}, "qvans: insert blocks, rules 1-5, accept within 1 %, rule-6 removals"),
    proxy={"maxcut": "random_adapt[multi_qubit]"},
)

# ----------------------------------------------------------------------------------------------------
# Family 3: feedback (no optimiser)

_m(
    "nova_adapt",
    AdaptPolicy,
    1,  # chooses like ADAPT-VQE; only the angle comes from feedback
    applies=ALL,
    ref="Tang 2024",
    code="paper (Sec. III, Eq. 5)",
    doc="NoVa-ADAPT: ADAPT selection, angle -gamma * dE/dtheta (gamma = 1), no re-optimisation",
    demo=("h4", {"p_max": 150}, "ADAPT selection, angle = -gamma g (gamma = 1), no re-optimisation"),
    proxy={"molecule": "adapt_vqe[fermionic]", "tsp": "adapt_qaoa[{pool}]"},
    params={"reopt": "none", "angle_rule": "gradient_step"},
)
_m(
    "nova_adapt_newton",
    AdaptPolicy,
    1,  # chooses like ADAPT-VQE; only the angle comes from feedback
    applies=ALL,
    ref="Tang 2024",
    code="paper (Eq. 10)",
    doc="NoVa-ADAPT with the Newton step gamma* = 1/E''(0)",
    demo=("h4", {"p_max": 150}, "NoVa-ADAPT with the Newton step gamma* = 1/E''(0)"),
    proxy={"maxcut": "adapt_qaoa[multi_qubit]", "molecule": "adapt_vqe[fermionic]", "tsp": "adapt_qaoa[{pool}]"},
    params={"reopt": "none", "angle_rule": "newton"},
)
_m(
    "nova_adapt_linesearch",
    AdaptPolicy,
    1,  # chooses like ADAPT-VQE; only the angle comes from feedback
    applies=ALL,
    ref="this repo",
    code="variant (not in the paper)",
    doc="NoVa-ADAPT with an exact 1-D line search for the new angle (our pre-2026-12-08 default)",
    demo=("h4", {}, "NoVa-ADAPT with an exact 1-D line search (our variant)"),
    proxy={"maxcut": "adapt_qaoa[multi_qubit]", "molecule": "adapt_vqe[fermionic]", "tsp": "adapt_qaoa[{pool}]"},
    params={"reopt": "none", "angle_rule": "exact_1d"},
)
_m(
    "falqon",
    FalqonPolicy,
    3,
    applies={"chain", "feasible", "maxcut", "qcbo", "qubo", "spin", "tsp"},
    ref="Magann 2022",
    code="cross-check PennyLane FALQON demo",
    doc="FALQON: beta_{k+1} = -<i[H_d, H_p]>, no optimiser",
    demo=("maxcut6", {"layers": 200}, "beta_k+1 = -A_k; E falls layer by layer"),
    proxy={"molecule": "fqa"},
    dla="fixed",
    rounds=400,
)
_m(
    "so_falqon",
    SoFalqon,
    3,
    applies={"chain", "feasible", "maxcut", "qcbo", "qubo", "spin", "tsp"},
    ref="Arai 2025",
    code="paper (Eq. 11-13 of Huang 2026, Algorithm 2)",
    doc="SO-FALQON: second-order feedback angle, larger time steps",
    demo=("maxcut6", {"layers": 60, "dt": 0.1}, "larger steps: two more quantities are measured per layer"),
    proxy={"maxcut": "falqon", "tsp": "falqon"},
    dla="fixed",
    rounds=400,
)
_m(
    "bls_falqon",
    BlsFalqon,
    3,
    applies={"chain", "feasible", "maxcut", "qcbo", "qubo", "spin", "tsp"},
    ref="Huang 2026",
    code="paper (Algorithm 3)",
    doc="BLS-FALQON: FALQON that takes a step back when the energy rises",
    demo=("maxcut6", {"layers": 60, "dt": 0.1}, "when E rises, the last angle is turned around and made 4 times smaller"),
    proxy={"maxcut": "falqon", "tsp": "falqon"},
    dla="fixed",
    rounds=400,
)
_m(
    "fqa",
    FqaPolicy,
    3,
    applies={"hubbard", "molecule"},
    ref="Larsen 2023",
    code="paper (Sec. 2.5, 3.1, 3.2)",
    doc="FQA: feedback with the driver H_1 / T from its ground state",
    needs={"driver_start"},
    demo=("h4d", {"layers": 2000}, "driver H_1 from its ground state; slow monotone descent"),
    proxy={"maxcut": "falqon", "tsp": "falqon"},
    dla="fixed",
    rounds=400,
)
_m(
    "fqa_multi",
    FqaPolicy,
    3,
    applies={"hubbard", "molecule"},
    ref="Larsen 2023",
    code="paper (App. B)",
    doc="FQA with one feedback angle per commuting group of driver terms",
    needs={"driver_start"},
    demo=("hubbard2x2d", {"layers": 1000}, "hopping T split into commuting groups, one angle each"),
    proxy={"maxcut": "falqon", "molecule": "fqa"},
    dla="fixed",
    rounds=400,
    params={"split": True},
)
_m(
    "fqa_pool",
    FqaPoolPolicy,
    3,
    applies={"chain", "feasible", "maxcut", "molecule", "spin", "tsp"},
    ref="this repo",
    code="variant (pre-2026-12-08 fqa, not Larsen's)",
    doc="multi-driver feedback, one angle per pool operator",
    demo=("tsp5f", {"layers": 200, "drivers": "city"}, "our variant: one feedback angle per city-pool driver"),
    proxy={"maxcut": "falqon", "molecule": "fqa", "tsp": "falqon"},
    dla="fixed",
    rounds=400,
)
_m(
    "falqon_c",
    FalqonC,
    3,
    applies={"onehot", "qcbo"},
    ref="Rahman 2024",
    code="paper (Sec. 3, Eq. 13, 15)",
    doc="FALQON-C: cost-only circuit, feedback on L = H_c + gamma * penalty",
    demo=("tsp4p", {"layers": 200}, "FALQON-C: cost-only circuit, feedback on cost + penalty"),
    proxy={"maxcut": "falqon"},
    dla="fixed",
    rounds=400,
)

# ----------------------------------------------------------------------------------------------------
# Family 4: outer search (official codes through adapters/)

_m(
    "rl_qas",
    AdapterPolicy,
    4,
    applies={"qubit"},
    ref="Ostaszewski 2021",
    code="github.com/mostaszewski314/RL_for_optimization_of_VQE_circuit_architectures",
    doc="Family 4: rl_qas (adapter)",
    demo=("h2", {"budget_evals": 2000}, "DDQN gate-placing agent"),
)
_m(
    "crlqas",
    AdapterPolicy,
    4,
    applies={"qubit"},
    ref="Patel 2024",
    code="anonymised link only; rl_qas adapter + curriculum",
    doc="Family 4: crlqas (adapter)",
    demo=("h2", {"budget_evals": 2000}, "RL-QAS + curriculum threshold"),
    proxy={"search": "rl_qas"},
)
_m(
    "tensorrl_qas",
    AdapterPolicy,
    4,
    applies={"qubit"},
    ref="Kundu 2025",
    code="github.com/Aqasch/TensorRL-QAS",
    doc="Family 4: tensorrl_qas (adapter)",
    demo=("h2", {"budget_evals": 2000}, "tensor-network warm start + RL"),
    proxy={"search": "rl_qas"},
)
_m(
    "gqe",
    AdapterPolicy,
    4,
    applies={"qubit"},
    ref="Nakaji 2024",
    code="CUDA-Q Solvers gqe (fallback: small torch GPT)",
    doc="Family 4: gqe (adapter)",
    demo=("h2", {"budget_evals": 2000}, "generative model over operator sequences"),
)
_m(
    "conditional_gqe",
    AdapterPolicy,
    4,
    applies={"maxcut", "onehot"},
    ref="Minami 2025",
    code="github.com/shunyaist/generative-quantum-combinatorial-optimization (GQCO, pretrained model from Zenodo 15858977)",
    doc="Family 4: conditional_gqe (adapter)",
    demo=("maxcut6", {"budget_evals": 2000}, "pretrained GQCO model (general checkpoint)"),
    params={"checkpoint": "general", "temperature": 2.0},
)
_m(
    "dqas",
    AdapterPolicy,
    4,
    applies={"qubit"},
    ref="Zhang 2022",
    code="tensorcircuit applications (DQAS)",
    doc="Family 4: dqas (adapter)",
    demo=("h2", {"budget_evals": 2000}, "differentiable architecture search"),
    params={"slopes": "free"},
)
_m(
    "evqe",
    AdapterPolicy,
    4,
    applies={"qubit"},
    ref="Rattew 2019",
    code="QUEASARS (DLR)",
    doc="Family 4: evqe (adapter)",
    demo=("h2", {"budget_evals": 2000}, "genetic search with speciation"),
)
_m(
    "quantumnas",
    AdapterPolicy,
    4,
    applies={"qubit"},
    ref="Wang 2022",
    code="github.com/mit-han-lab/torchquantum",
    doc="Family 4: quantumnas (adapter)",
    demo=("h2", {"budget_evals": 2000}, "SuperCircuit + evolutionary sub-circuit"),
    params={"slopes": "free"},
)
