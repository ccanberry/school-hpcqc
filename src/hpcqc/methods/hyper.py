"""What every hyperparameter means, in plain words, and where its default comes from (the GUI's hyperparameter step).

describe(spec) -> one record per parameter:
    name, default        as in the method (registry)
    label, help          plain name and one or two sentences
    group                key of GROUPS (what the setting is about)
    kind                 int | num | switch | choice | text;  choices = [[value, text], ...]
    auto                 what "empty / automatic" means, for defaults that are None
    when                 {other parameter: [values]}: the setting only matters then (the page hides it otherwise)
    na, block            thesis experiments only: why it does not apply (always / under the conditions "if")
    scope                "cost": only with a cost layer (MaxCut, TSP, rings); "molecule": only for molecules
    src, note            where the DEFAULT comes from:
                           paper  the value the method's paper uses or prescribes (note: where it says so)
                           code   the authors' published code
                           ours   not given by the paper, or different from it: chosen for this thesis (note: why)

The sources were checked against the PDFs in Thesis/Papers on 2026-12-08 (FINDINGS 3.6) and 2026-12-16.
"""

from __future__ import annotations

GROUPS = {
    "stop": ("When it stops", "A run ends at the first of these that is met."),
    "choose": ("How it chooses the next operator", "Which operators it may use and how it ranks them."),
    "remove": ("How it removes operators", "When an operator that no longer helps is taken out again."),
    "angles": ("How it sets the angles", "The classical optimizer has its own tab, “Optimizer & repeats”."),
    "circuit": ("The circuit", "Its size and its building blocks."),
    "start": ("Start values", "Where the angles begin."),
    "extra": ("Thesis experiments (not in the papers)", "All off. Leave them off to run the method as published."),
    "rules": ("The method's own rules", "These make the method what it is. Changing one gives a different method."),
}

P, C, O = "paper", "code", "ours"
ON_OFF = None
POOL = "automatic: the usual pool of the problem (fermionic excitations for molecules, city swaps for tours)"

# name -> (group, label, kind, help, src, note, {extra keys})
H: dict[str, tuple] = {
    # ------------------------------------------------------------ stop
    "p_max": ("stop", "Most steps", "int", "The run ends after this many steps. Each step adds one operator (or layer).", O,
              "Papers stop by a threshold or at a depth chosen per figure. Ours keeps runs comparable.",
              {"auto": "automatic: 40 (molecules with the qubit pool 80, tours 60, rings 3 × qubits)"}),
    "eps": ("stop", "Stop when every gradient is below", "num",
            "If no operator promises more than this, the method counts as finished. Smaller = runs longer, gets more exact.", O,
            "The papers test several values (ADAPT-VQE: 0.1, 0.01, 0.001; CEO-ADAPT: 10^-2 to 10^-5).",
            {"auto": "automatic: 0.0001 (molecules, spin models) or 0.001 (MaxCut, tours, rings)", "when": {"stop_rule": ["abs"]}}),
    "stop_err": ("stop", "Stop when the energy error is below (Hartree)", "num",
                 "Needs the exact energy, so it only works in a simulation. Chemical accuracy is 0.0016.", O,
                 "Saves time once a run is exact.", {"scope": "molecule"}),
    "stop_at_target": ("stop", "Stop as soon as the target is reached", "switch",
                       "Target: chemical accuracy for molecules, the target ratio for MaxCut and tours.", O, "Off: the whole curve is recorded.", {}),
    "stop_rule": ("extra", "Kind of stop rule", "choice",
                  "Published: stop when the largest gradient is below a fixed number. The right number depends on the energy scale of the problem. "
                  "Relative: compare with the start of the run; it also tells a finished run from a stuck one.", O,
                  "", {"choices": [["abs", "fixed limit (published)"], ["relative", "relative (variant)"]]}),
    "ties": ("rules", "Equally good operators", "choice",
             "Symmetric operators often have exactly the same score. Then rounding decides, and another computer may choose differently. "
             "With “the first one in the list” the run is the same everywhere. “By chance” is what noise does on a real machine: use several "
             "seeds. On graphs with equal weights the two can end very differently.", O, "",
             {"choices": [[None, "rounding decides"], ["first", "the first one in the list"], ["random", "by chance (seed)"]]}),
    "first_operator": ("extra", "First operator", "choice",
                       "A growing method always goes the same way. If its run ends early, a new start brings nothing. With “drawn” the first "
                       "operator is drawn, with a chance proportional to its slope, and everything after it is as published. Use several seeds.", O,
                       "Published: the best one.", {"choices": [["best", "the best one (published)"], ["drawn", "drawn (seed)"]]}),
    "stop_delta": ("extra", "Relative rule: converged below", "num", "Energy spread compared with the first step.", O, "", {"when": {"stop_rule": ["relative"]}}),
    "stop_tau": ("extra", "Relative rule: stalled below", "num", "How visible the best operator still is (0 to 1).", O, "", {"when": {"stop_rule": ["relative"]}}),
    "iterations": ("stop", "Number of rounds", "int", "One round = insert gates, simplify, optimise, accept or reject.", O, "The paper shows runs of 30 to 50 rounds.", {}),
    "rounds": ("stop", "Most rounds", "int", "One round = optimise the active angles, then switch some off and others on.", O, "", {}),
    "tol": ("stop", "Stop when a round gains less than", "num", "Energy gain that still counts as progress.", O, "", {}),
    "patience": ("stop", "Rounds without progress before stopping", "int", "", O, "", {}),
    "budget_evals": ("stop", "Circuit evaluations for the search", "int", "How many circuits the official code may try.", O, "The papers train far longer.", {}),
    "slopes": ("stop", "Price of a slope during the search", "choice",
               "A simulator gives all slopes of a circuit together with one energy, so the authors' programs count both as one evaluation. A real machine "
               "has to measure every slope. “Measured” charges 2 per slope, as for every other method here, so the search gets far fewer steps.", O, "",
               {"choices": [["free", "free (as in the authors' programs)"], ["measured", "2 measured values each"]]}),
    "timeout_s": ("stop", "Time limit of the search (seconds)", "int", "", O, "", {}),
    # ------------------------------------------------------------ choose
    "pool": ("choose", "Operator pool", "pool", "The building blocks the method may add.", O, "The paper's pool where it names one.", {"auto": POOL}),
    "repeat": ("choose", "May use an operator more than once", "switch", "", P, "ADAPT-VQE keeps the whole pool at every step.", {}),
    "pool_filter": ("extra", "Keep only symmetric operators", "choice", "Removes operators that break a symmetry of the problem. If none is left, the run ends without a step.", O,
                    "",
                    {"choices": [[None, "no"], ["auto", "yes, the problem's symmetry"]]}),
    "geo_rcond": ("choose", "Metric: ignore directions weaker than", "num", "Very small values of the metric are noise and would give huge steps.", O,
                  "The paper assumes the metric can be inverted.", {"when": {"select": ["geometric_full"]}}),
    "geo_eps": ("choose", "Metric: added to the diagonal", "num", "0 = the plain inverse of the metric.", P, "Sec. III, Alg. 1 uses the plain inverse.", {}),
    "geo_skip_repeat": ("choose", "Never the same operator twice in a row", "switch", "", P, "Alg. 1.", {}),
    "vis_tol": ("choose", "Ignore operators that cannot move the state", "num", "", O, "", {"when": {"select": ["visibility"]}}),
    "tetris_eps": ("choose", "Add operators with a gradient above", "num", "Within one step, operators on different qubits are added until none is above this.", O,
                   "The paper adds all with a nonzero gradient.", {}),
    "ceo_zero_tol": ("choose", "A gradient counts as zero below", "num", "Decides whether the coupled version with one angle or with several angles is added.", O, "The paper says: nonzero.", {}),
    "gamma0": ("choose", "Trial angle of the cost layer", "num", "Gradients are measured after a tiny cost layer with this angle; at exactly 0 they would mislead.", P,
               "ADAPT-QAOA: 0.01, because 0 is a critical point.", {"scope": "cost"}),
    "dyn_gamma": ("choose", "Trial angle when testing the cost layer", "num", "", P, "Dynamic-ADAPT-QAOA, simulation parameters: 0.1.", {}),
    "dyn_delta1": ("choose", "Cost layer is dropped if its curvature is below", "num", "", O, "The paper sets 0; this is 0 up to rounding.", {}),
    "dyn_delta2": ("choose", "… and the product of slopes is above", "num", "Must be above 0: at 0, rounding noise drops every cost layer.", O, "The paper tunes it per graph between 0 and 0.0001; 1e-6 is used for all graphs.", {}),
    "dyn_swaps": ("choose", "Make this test for swaps of two cities, too", "bool", "Only for valid tours.", O, "The paper makes the test for Pauli strings only; its proof also holds for a swap.", {}),
    "dyn_eps_E": ("stop", "Stop when a step changes the energy by less than", "num", "0 = never, it runs to the last step.", P, "Dynamic-ADAPT-QAOA, simulation parameters: 0.", {}),
    "rate": ("choose", "Average number of blocks inserted per round", "num", "", C, "github.com/matibilkis/qvans.", {}),
    "p_two": ("choose", "Share of two-qubit blocks", "num", "The rest are single-qubit blocks.", C, "github.com/matibilkis/qvans.", {}),
    "select": ("rules", "Ranking rule", "choice", "", P, "", {"choices": [["gradient", "largest gradient"], ["geometric_full", "natural gradient, full metric"], ["geometric_diag", "natural gradient, diagonal"],
               ["random", "random"], ["visibility", "gradient per state motion (this thesis)"], ["dla_weight", "weighted by dim(DLA) (this thesis)"], ["algebra_aware", "penalised by dim(DLA) (this thesis)"], ["dla_cap", "under a dim(DLA) limit (this thesis)"], ["energy", "lowest energy"], ["optimized", "lowest energy after optimising"]]}),
    "step_rule": ("rules", "Operators per step", "choice", "", P, "", {"choices": [["single", "one"], ["tetris", "several on different qubits"], ["dynamic", "one, cost layer only when useful"]]}),
    "cost_layer": ("rules", "Cost layer before each operator", "choice", "", P, "", {"choices": [["auto", "automatic (MaxCut, tours, rings: yes)"], [True, "yes"], [False, "no"]]}),
    "ceo_variant": ("rules", "Coupled operators", "choice", "", P, "", {"choices": [[None, "one angle each"], ["mixed", "several angles when several gradients are nonzero"]]}),
    # ------------------------------------------------------------ remove
    "prune_m": ("remove", "Compare with the last … operators", "int", "Their average angle sets the threshold.", P, "Pruned-ADAPT-VQE, Sec. 3: N_L = 4.", {}),
    "prune_kappa": ("remove", "Remove if the angle is below this share of the average", "num", "0.1 = ten times smaller than the recent ones.", P, "Pruned-ADAPT-VQE, Eq. 5: 0.1.", {}),
    "prune_alpha": ("remove", "Preference for old operators", "num", "Larger = early operators are removed first.", P, "Pruned-ADAPT-VQE, Sec. 3: about 10.", {"when": {"prune": ["pruned_adapt"]}}),
    "prune_zero_tol": ("remove", "An angle counts as zero below", "num", "A new operator with angle zero ends the run.", O, "The paper says: zero.", {}),
    "prune_cycle_stop": ("remove", "Also stop when the circuit has the same operators as at an earlier time", "switch",
                         "Ends runs that remove and add the same operators again and again.", P,
                         "Off, as in the paper: it stops only when the last operator is removed again (Sec. 2, criterion 3).",
                         {"when": {"prune": ["pruned_adapt"]}}),
    "prune_undo_tol": ("remove", "Put it back if the energy rises by more than", "num", "", O, "", {"when": {"prune": ["pruned_adapt_spec", "ha_adapt_placeholder", "algebraic"]}}),
    "ha_alpha": ("remove", "Removal threshold, as a share of the largest gradient", "num", "", O, "", {}),
    "ha_eps": ("stop", "Stop when the gradient norm is below", "num", "", P, "HA-ADAPT-VQE, numerical setup: 10^-4.", {}),
    "ha_tol0": ("remove", "Energy rise allowed by a removal, at the start", "num", "Halved whenever a removal costs too much.", P, "HA-ADAPT-VQE, numerical setup: 5·10^-4.", {}),
    "ha_dE": ("remove", "Halve it if the energy rose by more than", "num", "", P, "HA-ADAPT-VQE, numerical setup: 10^-7 Hartree.", {}),
    "Np": ("remove", "Angles switched off per round", "int", "", O, "The paper tunes it per circuit (Table I).", {"auto": "automatic: a tenth of the active angles"}),
    "H0": ("remove", "Switch off angles smaller than", "num", "Start value; it adapts so that the number above is met.", P, "PECT, Sec. II and Table I: 0.01.", {}),
    "delta": ("remove", "How closely that number is kept", "num", "", P, "PECT, Sec. II: 0.1.", {}),
    "accept": ("remove", "Accept a change if the energy rises less than", "num", "As a share of the best energy. It shrinks with every new best energy.", C, "github.com/matibilkis/qvans.", {}),
    "accept_decay": ("remove", "Shrink it by this factor", "num", "", C, "github.com/matibilkis/qvans.", {}),
    "wait": ("remove", "Return to the best circuit after … rounds without progress", "int", "", C, "github.com/matibilkis/qvans.", {}),
    "prune": ("rules", "Removal rule", "choice", "", P, "", {"choices": [[None, "none"], ["pruned_adapt", "small angle and early position"], ["pruned_adapt_spec", "smallest old angle"], ["ha_adapt_placeholder", "small energy contribution"], ["algebraic", "only if dim(DLA) stays the same (this thesis)"]]}),
    # ------------------------------------------------------------ angles
    "geo_kappa": ("angles", "Natural-gradient steps after each new operator", "int", "More steps = better angles and a longer run.", P, "Geo-ADAPT, numerical results: 5 in all experiments.", {"when": {"geo_inner": ["qngd"]}}),
    "geo_eta": ("angles", "Size of these steps", "num", "Too large jumps over the minimum, too small is slow.", O, "The paper searches for the best value between 0.1 and 0.0001 for every problem; this is the largest.", {"when": {"geo_inner": ["qngd"]}}),
    "geo_inner": ("rules", "Optimizer of the angles", "choice", "", P, "Geo-ADAPT, Alg. 1.", {"choices": [["qngd", "natural gradient (paper)"], ["bfgs", "the classical optimizer"]]}),
    "geo_stop": ("rules", "What has to get small to stop", "choice", "", P, "Geo-ADAPT, Alg. 1.", {"choices": [["nu", "length of the natural gradient (paper)"], ["max_nu", "its largest entry"], ["grad", "largest gradient"]]}),
    "reopt": ("rules", "Re-optimise all angles after each step", "choice", "", P, "", {"choices": [["all", "yes, all"], ["none", "no, old angles stay"]]}),
    "angle_rule": ("rules", "Angle of the new operator", "choice", "", P, "NoVa-ADAPT, Eq. 5 and 10.", {"choices": [["gradient_step", "step along the gradient"], ["newton", "Newton step"], ["exact_1d", "best angle (this thesis)"]]}),
    "nova_eta": ("angles", "Step along the gradient", "num", "New angle = minus this number times the gradient.", P, "NoVa-ADAPT: 1 (and 0.75).", {"when": {"angle_rule": ["gradient_step", "newton"]}}),
    "dt": ("angles", "Time step", "num", "Larger = faster descent, but too large and the energy can rise.", O, "", {}),
    "f1": ("choose", "Weight of the slope in the score", "num", "The rest is the weight of the energy.", P, "AMA-QAOA+: 1/3.", {}),
    "signed": ("choose", "Average the slopes with their sign", "bool", "Off: their size is averaged.", O, "AMA-QAOA+, Eq. 15, can be read both ways.", {}),
    "samples": ("choose", "Random angles per score", "int", "Slope and energy are averaged over them.", P, "AMA-QAOA+: 10.", {}),
    "train": ("angles", "Training of the angles", "choice", "", P, "AMA-QAOA+: Adam, stopped early.", {"choices": [["paper", "as in the paper (Adam, stopped early)"], ["full", "to the end, with the optimizer of the run"]]}),
    "lr": ("angles", "Learning rate", "num", "", O, "The paper does not state it.", {}),
    "inner_tol": ("angles", "Training stops when the energy changes less than", "num", "Three steps in a row.", P, "AMA-QAOA+: 0.01.", {}),
    "tau": ("angles", "Factor of a step back", "num", "When the energy rises, the last angle is multiplied by this. Negative: it is also turned around.", P, "BLS-FALQON: -1/4.", {}),
    "tries": ("angles", "Most steps back per layer", "int", "", O, "The paper has no limit; without one the method can hang.", {}),
    "remeasure": ("angles", "Measure the slope again after a step back", "bool", "", P, "BLS-FALQON, Algorithm 3: no.", {}),
    "K": ("angles", "Strength of the feedback", "num", "", P, "FALQON-C, simulations: 1.", {}),
    "center": ("angles", "Shift the costs to average zero (tours)", "switch", "Only changes the overall phase.", O, "", {"scope": "cost"}),
    # ------------------------------------------------------------ circuit
    "p": ("circuit", "Layers", "int", "More layers can represent better solutions but have more angles.", O, "The papers use several depths.", {}),
    "layers": ("circuit", "Layers", "int", "", O, "", {}),
    "cost": ("circuit", "Two-qubit gates", "switch", "Off: the classical control, only one angle for every node.", O, "", {}),
    "reps": ("circuit", "Copies of the pool in the circuit", "int", "Used for molecules.", O, "", {}),
    "sparsity": ("circuit", "Share of the angles that is switched off", "num", "0.5 = half of the gates are inactive at any time.", O, "The paper tunes it per circuit (Table I: 0.1 to 0.6).", {}),
    "ansatz": ("circuit", "Fixed circuit", "text", "", O, "", {}),
    "max_gates": ("circuit", "Most gates", "int", "Larger circuits are rejected.", O, "", {}),
    "mixer": ("circuit", "Mixer", "text", "The operator that moves between solutions.", P, "The standard mixer of the problem.", {}),
    "drivers": ("circuit", "Driver operators", "text", "", P, "", {"auto": "automatic: the standard mixer (FQA: the one-body part of the energy)"}),
    "hp": ("rules", "Operator that is minimised", "text", "", P, "", {}),
    "split": ("rules", "One feedback angle per group of driver terms", "switch", "", P, "FQA, App. B.", {}),
    "R": ("circuit", "Share of the clauses that is dropped", "num", "", P, "Quantum dropout, App. D: 50 %.", {}),
    "subset": ("circuit", "Clauses that may be dropped", "choice", "", P, "Quantum dropout, App. D.", {"choices": [["compatible", "those satisfied by the low-lying states"], ["all", "all (this thesis)"]]}),
    "n_ex": ("circuit", "Low-lying states that decide it", "int", "", O, "The paper takes what simulated annealing finds.", {}),
    "mode": ("circuit", "Same clauses in every layer", "choice", "", P, "Quantum dropout, App. D.", {"choices": [["isotropic", "yes"], ["random", "no, new draw per layer"]]}),
    "gate_set": ("circuit", "Gates the search may use", "text", "", O, "", {}),
    "checkpoint": ("rules", "Trained model", "text", "", C, "The authors' published model.", {}),
    "temperature": ("choose", "Sampling temperature", "num", "Higher = more varied circuits.", C, "The authors' published setting.", {}),
    "device": ("rules", "Device of the search code", "choice", "", O, "", {"choices": [["auto", "automatic"], ["cpu", "CPU"], ["gpu", "GPU"]]}),
    # ------------------------------------------------------------ start
    "init_gamma": ("start", "First angle of a new cost layer", "num", "", P, "ADAPT-QAOA: 0.01, because 0 is a critical point.", {"scope": "cost"}),
    "init_beta": ("start", "First angle of a new operator", "num", "0 = the circuit starts where the last step ended.", O, "", {"scope": "cost"}),
    "param_init": ("start", "Start angles", "choice", "", O, "", {"choices": [["linear_ramp", "ramp (like slow annealing)"], ["heuristic", "the two values below"], ["random", "random"], ["small", "random, close to 0 (-0.1 to 0.1)"]]}),
    "multi_angle": ("angles", "One angle per term", "bool", "Every term of the cost and of the mixer gets an angle of its own (ma-QAOA): fewer layers, many more angles.", O, "Off: plain QAOA.", {}),
    "gamma": ("start", "Start angle of the cost layers", "num", "", O, "", {}),
    "beta": ("start", "Start angle of the mixer layers", "num", "", O, "", {}),
    "init_seed": ("start", "Random start of the first layer: seed", "int", "", O, "", {"auto": "automatic: fixed start values"}),
    "init_scale": ("start", "Spread of the random start angles", "num", "", O, "", {}),
    "start": ("start", "Start angles of a new layer", "choice", "Multi-angle QAOA has many angles, so the training can end in different valleys.", O,
              "Random angles as in the usual tests; the published start at multiples of π/8 solved no more of our calibration graphs.",
              {"choices": [["small", "random, close to 0"], ["ramp", "ramp of QAOA (like slow annealing)"], ["eighths", "random multiples of π/8"]]}),
    "free": ("circuit", "Every bond has its own angles", "switch", "Off: all bonds of the same kind share one angle.", O, "Off, as in the paper. On: more angles, fewer layers.", {}),
    "init_range": ("start", "Start angles are random up to ±", "num", "", P, "AHWO-QAOA: uniform in (-0.1, 0.1).", {}),
    "init": ("start", "Start angles", "choice", "", P, "PECT, Sec. II.", {"choices": [["small", "small (-0.1 to 0.1)"], ["wide", "wide (0 to 4π)"]]}),
    "epsilon": ("start", "Start angle of new gates (±)", "num", "", C, "github.com/matibilkis/qvans.", {}),
    "disturb": ("start", "Chance to disturb all angles before a training", "num", "0 = never, as in the paper. The program of the authors uses 0.5.", C, "github.com/matibilkis/qvans (variational.py); the paper does not mention it.", {}),
    # ------------------------------------------------------------ additions of this thesis
    "gamma0_unit": ("extra", "Trial angle measured in", "choice",
                    "Operators are ranked after a small cost step, the trial angle. In units of the energy spread, the ranking stays the same when all costs are multiplied by 10.", O, "", {"choices": [["abs", "plain angle (published)"], ["dH0", "units of the problem's energy spread"]]}),
    "opt_unit": ("extra", "Optimizer works on", "choice",
                 "Divided by its spread, the stop limit of the optimizer means the same on every problem.", O, "", {"choices": [["H", "the energy (published)"], ["dH0", "the energy divided by its spread"]]}),
    "stall_escape": ("extra", "Way out when all gradients vanish", "choice",
                     "When a run is stuck, pick the next operator by its exact energy drop instead of its gradient.", O,
                     "",
                     {"choices": [[None, "off"], ["energy", "pick by the exact energy drop"]]}),
    "stall_tau": ("extra", "… counts as vanished below", "num", "", O, "", {"when": {"stall_escape": ["energy"]}}),
    "stall_delta": ("extra", "… while the energy spread is above", "num", "", O, "", {"when": {"stall_escape": ["energy"]}}),
    "sat_stop": ("extra", "When dim(DLA) stops growing", "choice",
                 "Saves pool scans once the algebra is full. Works only with “dim(DLA) after every step” switched on in Run settings.", O,
                 "", {"choices": [[None, "carry on as usual"], ["reuse", "reuse the last ranking for some steps"], ["feedback", "switch to feedback layers"]]}),
    "sat_s": ("extra", "… it has stopped after … steps without change", "int", "", O, "", {"when": {"sat_stop": ["reuse", "feedback"]}}),
    "sat_q": ("extra", "… steps that reuse the ranking", "int", "", O, "", {"when": {"sat_stop": ["reuse"]}}),
    "sat_dt": ("extra", "… time step of the feedback layers", "num", "", O, "", {"when": {"sat_stop": ["feedback"]}}),
    "sat_fb_max": ("extra", "… most feedback layers", "int", "", O, "", {"when": {"sat_stop": ["feedback"]}}),
    "dla_c": ("extra", "Weight of dim(DLA) in the ranking", "num", "", O, "", {"when": {"select": ["dla_weight"]}}),
    "dla_lambda": ("extra", "Penalty for growing dim(DLA)", "num", "", O, "", {"when": {"select": ["algebra_aware"]}}),
    "dla_d0": ("extra", "Reference dimension of the penalty", "int", "", O, "", {"auto": "automatic: dim(DLA) of the standard mixer", "when": {"select": ["algebra_aware"]}}),
    "dla_delta": ("extra", "How the growth of dim(DLA) is computed", "choice", "", O, "", {"when": {"select": ["dla_weight", "algebra_aware"]},
                  "choices": [["full", "exactly"], ["one_bracket", "one step (faster)"], ["membership", "only whether it grows"]]}),
    "dla_delta_cap_s": ("extra", "… seconds per operator", "num", "", O, "", {"when": {"select": ["dla_weight", "algebra_aware", "dla_cap"]}}),
    "dla_cap_c": ("extra", "Limit of dim(DLA) = c · n^k: c", "num", "", O, "", {"when": {"select": ["dla_cap"]}}),
    "dla_cap_power": ("extra", "Limit of dim(DLA) = c · n^k: k", "num", "", O, "", {"when": {"select": ["dla_cap"]}}),
    "dla_cap_abs": ("extra", "Limit of dim(DLA) as a number", "int", "", O, "", {"auto": "not used: the formula above", "when": {"select": ["dla_cap"]}}),
    "dla_cap_finish_s": ("extra", "Seconds to finish a dim(DLA)", "num", "", O, "", {"when": {"select": ["dla_cap"]}}),
    "seed": ("rules", "Random seed", "int", "Set by “Repeats”.", O, "", {}),
}

# (method, parameter) -> (src, note[, label or None, help or None]): where a method differs from the entry above
SPECIAL: dict[tuple[str, str], tuple] = {
    ("ha_adapt", "p_max"): (P, "HA-ADAPT-VQE, numerical setup: at most 120 operators."),
    ("geo_adapt", "eps"): (O, "The paper leaves the tolerance open.", "Stop when the natural gradient is below", None),
    ("geo_adapt_bfgs", "eps"): (O, "The paper leaves the tolerance open.", "Stop when the natural gradient is below", None),
    ("geo_adapt_spec", "geo_eps"): (O, "The paper uses the plain inverse."),
    ("geo_adapt_diag", "geo_eps"): (O, "Not in the paper."),
    ("tetris_adapt", "eps"): (O, "The paper stops at 10^-7 (norm over the pool)."),
    ("ceo_adapt", "eps"): (O, "The paper tests 10^-2 to 10^-5; its convergence plots run until the energy changes by less than 10^-10."),
    ("ceo_adapt_ovp", "eps"): (O, "The paper tests 10^-2 to 10^-5."),
    ("ceo_adapt", "pool"): (P, "CEO-ADAPT-VQE, Sec. II B."),
    ("ceo_adapt_ovp", "pool"): (P, "CEO-ADAPT-VQE, Sec. II B."),
    ("qubit_adapt", "pool"): (P, "qubit-ADAPT-VQE."),
    ("qeb_adapt", "pool"): (P, "QEB-ADAPT-VQE."),
    ("fqa", "dt"): (P, "FQA, simulations: 0.01."),
    ("fqa_multi", "dt"): (P, "FQA, simulations: 0.01."),
    ("falqon_c", "dt"): (P, "FALQON-C, simulations: 0.02."),
    ("falqon", "dt"): (O, "The paper picks it per problem (0.08 in its Fig. 4)."),
    ("qaoa", "dt"): (O, "", "Size of the start ramp", "The first angles grow from 0 to this value."),
    ("falqon", "layers"): (O, "The paper's Fig. 4 shows 400 layers."),
    ("falqon_c", "layers"): (O, "The paper uses 200 layers."),
    ("falqon_c", "gamma"): (O, "", "Penalty for breaking a constraint", None),
    ("hva", "layers"): (O, "", None, "0 = one more layer per step. A number = a circuit of this length, trained once."),
    ("ma_qaoa", "layers"): (O, "", None, "0 = one more layer per step. A number = a circuit of this length, trained once."),
    ("ma_qaoa", "dt"): (O, "", "Size of the start ramp", "Only for the start “ramp”: the first angles grow from 0 to this value."),
    ("xqaoa", "layers"): (O, "", None, "The paper uses one layer. 0 = one more layer per step."),
    ("xqaoa", "mixer"): (P, "XQAOA, Fig. 3: X = Y is the best of the three.", "Rotations on every node", None, {
        "kind": "choice", "choices": [["x=y", "X and Y with one angle"], ["xy", "X and Y, two angles"], ["y", "only Y"]]}),
    ("xqaoa", "start"): (P, "XQAOA: random start values.", "Start angles", None, {
        "choices": [["random", "anywhere on the circle"], ["small", "random, close to 0"]]}),
    ("ahwo_qaoa", "p_max"): (O, "", "Most operators", None),
}
AUTO = {("falqon_c", "gamma"): "automatic: the penalty weight of the problem"}


# settings that belong to one rule, by the start of their name
RULE_OF = {
    "geo_": {"select": ["geometric_full", "geometric_diag"]},
    "dyn_": {"step_rule": ["dynamic"]},
    "prune_": {"prune": ["pruned_adapt", "pruned_adapt_spec", "ha_adapt_placeholder", "algebraic"]},
    "ha_alpha": {"prune": ["ha_adapt_placeholder"]},
    "ceo_zero_tol": {"ceo_variant": ["mixed"]},
    "tetris_": {"step_rule": ["tetris"]},
    "nova_eta": {"reopt": ["none"]},
    "angle_rule": {"reopt": ["none"]},
}
# settings a method inherits from the ADAPT loop and never reads
_NO_POOL = {"pool", "repeat", "select", "step_rule", "gamma0", "gamma0_unit", "pool_filter", "eps", "stop_rule", "ceo_variant",
            "stall_escape", "sat_stop", "cost_layer"}  # fmt: skip
UNUSED = {"qaoa_layerwise": _NO_POOL | {"ties", "first_operator"}, "ha_adapt": {"first_operator"},
          "random_adapt": {"eps", "gamma0", "gamma0_unit", "stop_rule", "stall_escape", "ties", "first_operator"}}  # fmt: skip


# The thesis experiments are built into the ADAPT loop. Where one has no effect, or would break the run, the GUI shows
# it greyed out with the reason. Checked by running every method with every switch (tests/unit/test_hyper.py).
SWITCHES = ("stop_rule", "gamma0_unit", "opt_unit", "pool_filter", "sat_stop", "stall_escape")
_OWN = {
    "qaoa": "The circuit is fixed from the start: no operator is ever chosen.",
    "hea_vqe": "The circuit is fixed from the start: no operator is ever chosen.",
    "quantum_dropout": "The circuit is fixed from the start: no operator is ever chosen.",
    "pect": "It starts with the full circuit and switches angles on and off: no operator is chosen by its gradient.",
    "vans": "It inserts random gates and keeps what helps: no operator is chosen by its gradient.",
    "ahwo_qaoa": "It has its own way to choose operators and its own stop rule.",
}
_FAMILY = {3: "Feedback sets the angles: no operator is ranked and no optimizer runs.",
           4: "The official code of the authors does the whole search."}  # fmt: skip
_LAYERS = "Every layer is the same: no operator is ranked."
_RANDOM = "Operators are picked at random, not by their gradient."
_HA = "HA-ADAPT has its own score, stop rule and start angle."
NOT_FOR = {
    "qaoa_layerwise": {k: _LAYERS for k in SWITCHES if k != "opt_unit"},
    "ha_adapt": {k: _HA for k in ("stop_rule", "opt_unit", "sat_stop", "stall_escape")},
}
# switch -> [(condition on other settings, reason)]; every entry of a condition must hold
BLOCK = {
    "stop_rule": [({"select": ["random"]}, _RANDOM)],
    "gamma0_unit": [
        ({"cost_layer": [False]}, "Only for circuits with a cost step (ADAPT-QAOA type)."),
        ({"select": ["random"]}, _RANDOM),
        ({"step_rule": ["dynamic"]}, "Dynamic-ADAPT has its own trial angle."),
    ],
    "opt_unit": [
        ({"reopt": ["none"]}, "No optimizer runs: each new angle is set once, by a rule."),
        ({"select": ["geometric_full", "geometric_diag"], "geo_inner": ["qngd"]}, "Natural-gradient steps take the place of the optimizer."),
    ],
    "sat_stop": [({"select": ["random"]}, "Operators are picked at random: there is no ranking to save.")],
    "stall_escape": [
        ({"select": ["random"]}, _RANDOM),
        ({"select": ["dla_cap"]}, "The limit on dim(DLA) already decides which operator is taken."),
        ({"step_rule": ["tetris"]}, "TETRIS adds several operators at once, by their gradients."),
        ({"step_rule": ["dynamic"]}, "Dynamic-ADAPT has its own test for this."),
        ({"reopt": ["none"]}, "The angle is set by the rule of the method, so it cannot start at the energy minimum."),
        ({"stop_rule": ["abs"]}, "Set “Kind of stop rule” to relative first: only that rule notices a stuck run."),
    ],
}  # fmt: skip


def not_for(spec) -> list[dict]:
    """The thesis switches a method does not have at all, with the reason (shown greyed out)."""
    why = _OWN.get(spec.name) or _FAMILY.get(spec.family, "Not built into this method.")
    opt = why if spec.family > 2 else "Only built into the ADAPT loop, not into this method."
    return [{"name": k, "label": H[k][1], "help": H[k][3], "na": opt if k == "opt_unit" else why}
            for k in SWITCHES if k not in spec.params]  # fmt: skip


def _of_a_plugin(name, default) -> tuple:
    """A setting that is not in the table: it belongs to a method of the user."""
    kinds = {bool: "switch", int: "int", float: "num"}
    more = {"kind": kinds.get(type(default), "text")}
    return "rules", name.replace("_", " ").capitalize(), more["kind"], "A setting of this plugin.", O, "", more


def describe(spec) -> list[dict]:
    """One record per parameter of a method (see the module text)."""
    out = []
    for name in spec.params:
        group, label, kind, text, src, note, more = H.get(name) or _of_a_plugin(name, spec.params[name])
        sp = SPECIAL.get((spec.name, name))
        if sp:
            src, note = sp[0], sp[1]
            label, text = (sp[2] or label, sp[3] or text) if len(sp) > 2 else (label, text)
            more = {**more, **(sp[4] if len(sp) > 4 else {})}  # its own choices
            kind = more.get("kind", kind)
        r = {"name": name, "label": label, "help": text, "group": group, "kind": kind, "src": src, "note": note}
        r.update({k: more[k] for k in ("choices", "scope", "auto") if k in more})
        rule = next((c for start, c in RULE_OF.items() if name.startswith(start)), {})
        when = {k: v for k, v in {**rule, **more.get("when", {})}.items() if k in spec.params}
        if when:
            r["when"] = when
        r["unused"] = name in UNUSED.get(spec.name, ()) and name not in SWITCHES
        if name in NOT_FOR.get(spec.name, {}):
            r["na"] = NOT_FOR[spec.name][name]
        block = [{"if": c, "why": w} for c, w in BLOCK.get(name, []) if set(c) <= set(spec.params)]
        if block:
            r["block"] = block
        if (spec.name, name) in AUTO:
            r["auto"] = AUTO[spec.name, name]
        if spec.is_variant and name in spec.defaults and src == P and not sp:
            r["src"], r["note"] = O, "Set by this variant."  # a variant's own setting is not the paper's
        out.append(r)
    return out
