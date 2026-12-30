# Methods

`hpcqc list methods` prints the catalogue and `hpcqc explain METHOD` explains one method. Every method is one
entry in [`src/hpcqc/methods/catalog.py`](../src/hpcqc/methods/catalog.py).

| family | paper methods | variants (spec, earlier or our rules) |
|---|---|---|
| 0 static and controls | `qaoa`, `qaoa_layerwise`, `ma_qaoa` (an angle for every edge and node), `xqaoa` (with `cost: false`: no two-qubit gate at all), `hva` (spin models), `uccsd` (molecules), `hea_vqe`, `random_adapt` | |
| 1 grow from a pool | `adapt_vqe`, `adapt_qaoa`, `qubit_adapt`, `qeb_adapt`, `ceo_adapt`, `tetris_adapt`, `geo_adapt`, `dynamic_adapt_qaoa`, `ahwo_qaoa`, `ama_qaoa_plus`, `nova_adapt` | `ceo_adapt_ovp`, `geo_adapt_bfgs`, `geo_adapt_spec`, `geo_adapt_diag`, `ahwo_adapt_qaoa`, `nova_adapt_newton`, `nova_adapt_linesearch` |
| 1 DLA in the loop (plan P4) | | `adapt_dla_weight`, `adapt_algebra_aware`, `adapt_sat_reuse`, `adapt_sat_feedback` |
| 2 grow and prune | `pruned_adapt`, `ha_adapt`, `pect`, `quantum_dropout`, `vans` | `pruned_adapt_spec`, `ha_adapt_placeholder`, `algebraic_prune` |
| 3 feedback | `falqon`, `fqa`, `falqon_c`, `so_falqon`, `bls_falqon` | `fqa_multi` (App. B), `fqa_pool` |
| 4 outer search (official codes) | `rl_qas`, `crlqas`, `tensorrl_qas`, `gqe`, `conditional_gqe`, `dqas`, `evqe`, `quantumnas` | |

**Paper rules and variants.**
- Every reimplemented method was checked against its paper. Its docstring cites the sections and equations it
  implements.
- Each paper method carries the paper's name. The earlier or spec rules stay under their own names, so older
  numbers remain reproducible.

**New starts.** Methods with random start angles take another `seed`. A growing method always goes the same way;
with `first_operator: drawn` its first operator is drawn (chance proportional to its slope, seed of the run) and
everything after it is as published.

**Rules on problems that their papers do not have.** A rule can be right on the example of its paper and fail on
another kind of problem. These cases are known and handled:
- `vans` begins in |0...0>, because two of its rules for removing gates are only true there. A first layer turns the
  start state of the problem into |0...0>; an entangled start is refused.
- `so_falqon` changes the sign of its formula when the curvature is negative (the paper says so; on its graphs it never
  happens, on tours it does).
- `tetris_adapt` on valid tours: a swap of two cities acts on the qubits of both cities in the usual encoding, so two
  swaps of four different cities fit into one step.
- `nova_adapt_newton` divides the slope by the curvature. The paper does not say what to do if it is negative or zero:
  we use its absolute value, so that every step goes downhill, and the first rule of the paper where it is zero.
- `dynamic_adapt_qaoa` makes its test for the cost layer only for Pauli strings, as in the paper. `dyn_swaps: true` makes
  it for swaps of two cities, too (ours; the proof of the paper covers it).

**Requirements.**
- `fqa` needs a driver-start preset (`h2d`, `h4d`, `hubbard2x2d`).
- `ahwo_qaoa` needs a feasible start (`tsp4xy`).
- Family 4 runs the official codes in their own environments under `adapters/` (each has a `setup.sh`).

## How a method is built

Every method is a **policy** driven by one loop (`hpcqc.core.policy.grow`):

```
s = policy.init_state(ctx)
while not done:
    cands  = policy.propose(s, ctx)                 # candidate structure changes
    scores = policy.score(s, cands, ctx)            # charges the measurement budget
    chosen, why = policy.select(s, cands, scores, ctx)   # [] + reason -> stop
    s = policy.accept(s, chosen, ctx)               # append + optimise, or set feedback angles
    s = policy.post_accept(s, ctx)                  # pruning hook
    -> DLA update, metrics, log record, trace (and the teaching narration at -vv)
```

How the families map onto this loop:
- **Families 1 and 2** mostly share one class, `AdaptPolicy` (`methods/grow/adapt.py`), with pluggable rules in
  `methods/grow/rules/`: selection (`select.py`), step (`step.py`), pruning (`prune.py`), and the NoVa angle
  rules (`feedback/nova.py`).
- **Own policy classes:** PECT, quantum dropout, VAns, HA-ADAPT and AHWO.
- **Feedback methods** set angles from measured commutators (`feedback/falqon.py`).
- **Family 4** calls the official code through `methods/search/adapter_base.py` and re-evaluates the returned
  circuit in our engine.

## Adding a method

1. **A new rule for an existing class.** Add a parameter and its branch in that class (for ADAPT, often a
   function in `rules/`), with the rule written in the function's docstring: equation, paper section, and what
   differs from the paper. `hpcqc explain` shows this docstring.
2. **A new kind of method.** Write a `Policy` subclass in the family's package. Implement `init_state`,
   `propose`, `score`, `select`, `accept` and `done` (and `post_accept`/`hint_generators` if needed). Set
   `dla_rule` (which operators generate the algebra). Put the paper's rule in the module docstring.
3. **Register it.** Add one entry to `methods/catalog.py`:

   ```python
   _m("my_method", MyPolicy, 1,
      applies=COST, ref="Author 2026", code="paper (Sec. 3, Eq. 7)",
      doc="one line: what it does",
      demo=("maxcut6", {}, "what to look for when it runs"),
      params={"select": "gradient"})       # only the values that differ from the class defaults
   ```

4. **Check it.**
   - `hpcqc explain my_method`;
   - `hpcqc try my_method -vv`;
   - `make test`. `tests/integration/test_every_method.py` runs every catalogue entry on its demo problem with
     the exact DLA on, and the architecture test checks that the entry is complete.
   - `tests/integration/test_audit.py` runs every method on every kind of problem that it can play and calculates every
     decision again (operator, angle, removal, stop, price) with a second calculator that shares no code with the
     simulator (`tests/audit/`). If your method has a rule of its own, write the rule once more in
     `tests/audit/audit_rules.py`, from the formula of the paper.
