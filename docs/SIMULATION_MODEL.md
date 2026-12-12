# Simulation model

What every number produced by this suite means, what is modelled, and what is not. Decision D18 in
`reports/FINDINGS.md`; the TSP evidence is in section 17 there.

## What is computed

**Exact, noiseless statevector simulation with exact operators.** Each run applies its circuit's unitaries
exactly to a complex128 state vector and evaluates energies, probabilities and gradients exactly (adjoint method).
The results are those of the **ideal circuit**: an error-free quantum computer, measured with infinitely many shots.

- **Gates are exact exponentials** `exp(−iθG)` of the method's generators: Pauli strings, fermionic excitations,
  the cost Hamiltonian, the mixers. Where a generator is a sum of non-commuting terms (the TSP mixer H_M, the ring-XY
  mixer, FALQON/FQA layers on molecules and spin chains), the exact exponential is applied, as in the method papers.
  A device would run a compiled product (Trotter steps), which is a slightly different unitary. Gate counts for
  those operators are given for one Trotter step and marked as not exact.
- **Measurement cost is counted, not simulated.** The budget (spec §5.3) charges every energy, gradient component
  and pool screening as the number of circuit evaluations a device would need; the evaluations themselves are
  exact.
- **The exact Lie-algebra dimension (DLA) is a classical diagnostic**, computed over GF(p), never in floating
  point. It is not part of the quantum algorithm.

## Encodings and qubit counts

Every problem is a circuit on a stated number of qubits. Reported qubit counts are always **hardware** qubits.

| problem | register | simulated as |
|---|---|---|
| MaxCut, spin chains | one qubit per node / site | all 2^n amplitudes |
| molecules | one qubit per spin orbital (Jordan–Wigner) | all 2^n amplitudes |
| TSP, one-hot + penalty / ring-XY | (n−1)² qubits (fixed start city) | all 2^((n−1)²) amplitudes |
| TSP, tour encoding ("feasible") | (n−1)² qubits **+ 1 ancilla** | the (n−1)! valid-tour amplitudes only |

**The tour encoding is an exact compression, not an approximation.** Its operators (city swaps, position swaps,
rectangle exchanges, the cost layer) map valid one-hot tables to valid tables, and the start state is a
superposition of valid tours. Every other amplitude of the circuit therefore stays exactly zero, and storing only
the tour amplitudes gives the same state vector without its zeros. This is checked, not assumed:
`tests/unit/test_tsp.py::test_T2_feasible_equals_qubit` (equal probabilities on the full register) and
`tests/unit/test_tsp_circuits.py` (every operator compiled to gates and run gate by gate on the full register:
same state, ancilla back to |0⟩, no amplitude outside the valid tours). The gate-level circuits are in
`src/hpcqc/problems/tsp_circuits.py`; `to_qasm` writes a run's circuit as OpenQASM 2.

**What is identical to a full-register simulator, and what is not.** States, tour probabilities, energies (up to
the constant offset between the tour length L and ⟨H_cost⟩ on the one-hot register), gradients, the optimiser path
and the budget are the same as those of a traditional simulator running the same circuit on all qubits, up to
floating-point rounding (~1e-13). Two points differ by definition and are stated wherever they are used:

- the TSP mixer H_M is applied as the exact exponential; a simulator running its compiled (Trotterised) circuit
  computes a different unitary;
- **the DLA dimension of a TSP tour-encoding run is the dimension of the algebra restricted to the valid-tour
  subspace** (the space the state explores; spec §4.2, tracker space `feasible`). The algebra of the same operators
  on the full one-hot register is larger, because it also acts on bit strings the state never reaches. Both are
  well defined; this suite reports the restricted one for the tour encoding.

**Which representation a method gets is decided by its operators, not chosen for speed.** The tour engine can
only apply tour permutations (swaps, rectangle exchanges, 2-opt reversals, H_M) and the diagonal cost layer, so an operator that
would move amplitude onto invalid bit strings cannot even be written in it. Methods whose operators leak (the
X mixer with a penalty, the ring-XY mixer, the `multi_qubit` Pauli pool, FALQON-C, AHWO on the one-hot register)
run on the one-hot register and are simulated in full, all 2^((n−1)²) amplitudes, with the same limit as any
statevector simulator (about 5 cities = 16 qubits comfortably, 6 cities = 25 qubits at the edge of 15 GB). The
fraction of probability on valid tours is logged for them (metric `feas`). So leaking algorithms are
simulated correctly too, only not compressed.

## Default instances

The random TSP is the **random Euclidean TSP**, the standard benchmark of the QAOA-TSP literature: n cities
uniform in the unit square (numpy `default_rng(seed)`), **every pair connected** (complete graph), cost = the
straight-line distance divided by the largest one (the longest connection costs 1; the optimal tour does not
change); city 0 is the fixed start. Presets `tsp4f`/`tsp5f`/`tsp6f` are seeds 9100/9101/9102. The
GUI builder's Create uses the same generator, so a built instance with the same n and seed is the preset.
(Restricted road networks and arbitrary cost matrices are supported through `roads`/`dist` in the YAML, but
are not used in the experiments.) MaxCut uses weighted random 3-regular graphs, weights uniform in (0, 1]
(Zhu 2022), and optionally `graph: connected` with connectivity p (a random tree plus every other pair with
probability p; p = 1 is the complete graph).

## Same results on other simulators

Because the simulation is exact, any other exact statevector simulator (PennyLane `default.qubit`,
`lightning.qubit`, Qiskit Aer statevector) running the same circuit gives the same numbers. A method run is
reproduced when the problem instance, the pool, the start state, the optimiser and its settings, and the seed are
the same; the choice of simulator does not enter. Checked in `tests/integration/test_cross_simulator.py`:

| method (maxcut6) | numpy engine vs PennyLane `default.qubit` |
|---|---|
| Geo-ADAPT, 8 steps (paper default: QNGD inner loop) | same 8 operators in the same order; energies equal to 1e-8 |
| ADAPT-QAOA, 5 layers (BFGS) | same operators; energies equal to 1e-6 (tested bound) |
| pool gradients (selection scores) | our formula 2 Im⟨ψ|HG|ψ⟩ = PennyLane autodiff of the full circuit to 1e-9 |

plus `tests/unit/test_engine.py::test_T1_pennylane_equals_numpy` (energies 1e-10, gradients 1e-9 on random
circuits) and the TSP tests above (tour encoding = full one-hot register, gate by gate).

What can still differ between two correct simulators, in any study and not specific to this suite:
- **ties**: two candidates whose scores agree to ~1e-13 (symmetric pairs such as Z2Y3 / Y2Z3 can differ by only
  ~1e-4, exact ties happen on symmetric graphs) may be chosen in a different order; the runs are then different
  but equally valid trajectories;
- **optimiser sensitivity**: BFGS and QNGD amplify rounding; differences grow from 1e-13 to 1e-9…1e-8 over a few
  steps (see the table) without changing a choice here;
- **random methods** (random_adapt, quantum dropout, PECT, VAns, the Family 4 searches) need the same random number
  stream: our seed reproduces our runs exactly, but PennyLane/Qiskit with their own generators draw other numbers.

Simulator wall-clock time is not a property of the quantum algorithm and is not used as a result; the reported
costs are hardware quantities (qubits, CNOTs, layers, parameters, measurement budget).

## Why this is standard practice

Restricting a constraint-preserving circuit to its feasible subspace is how these algorithms are defined and
analysed: the Quantum Alternating Operator Ansatz is formulated on the feasible subspace with mixers that preserve
it [1]; constraint-preserving mixers are characterised by the subspace they leave invariant [2]; Grover-mixer
QAOA moves the problem to the feasible-state superposition and its evaluation needs only the feasible states [3].
Exact exponentials of non-commuting mixers versus their Trotterised circuits are a separate, documented question
[4], which is why H_M is marked "not exact" in the gate counts. Swap-based TSP mixers on the one-hot register,
whose circuits our tour operators correspond to, are a current research topic [5].

[1] S. Hadfield et al., "From the Quantum Approximate Optimization Algorithm to a Quantum Alternating Operator
    Ansatz", *Algorithms* 12(2):34, 2019.
    https://consensus.app/papers/details/w:5690c6a6-bd73-410b-b0ad-51a336130899/
[2] F. G. Fuchs et al., "Constraint preserving mixers for the quantum approximate optimization algorithm",
    *Algorithms* 15(6):202, 2022. https://consensus.app/papers/details/w:27df760b-e1f4-46db-bb75-ffb624d03e1e/
[3] A. Bärtschi, S. Eidenbenz, "Grover Mixers for QAOA: Shifting Complexity from Mixer Design to State
    Preparation", IEEE QCE 2020. https://consensus.app/papers/details/w:b48bd0b5-569c-4ea8-a74d-396aa0f3e32f/
[4] A. Awasthi et al., "Constraint Preserving XY-Mixers under Trotterized Adiabatic Evolution", arXiv, 2026.
    https://consensus.app/papers/details/w:7720149b-2930-4c54-a28a-627f312481a0/
[5] D. Kim et al., "Feasibility-Preserving Quantum Search for Constrained Transportation Routing", arXiv, 2026
    (column-wise swap moves = our position swaps T(i,j)).
    https://consensus.app/papers/details/w:55b56743-f501-4b41-98a8-b24ec8e3592f/

## Gate counts

CNOT counts are reported per step (`steps[].cnots` in each run JSON), for an all-to-all device with the gate set
{h, cx, rz, rx} and no routing:

- qubit problems: the Pauli-gadget rule of `core/circuit_cost.py`, 2(w−1) CNOTs per Pauli string of weight w. This
  is an upper bound: optimised circuits (shared ladders, QEB/CEO circuits) use fewer;
- TSP tour encoding: counted from the compiled circuits (city/position swap 16(n−1), rectangle exchange 48,
  2-opt segment reversal V(i,j) 16(n−1)⌊(j−i+1)/2⌋, cost layer 2(n−1)(n−2)², H_M 8(n−1)²(n−2) per Trotter step),
  on the full register, although only the tours are simulated.

Note: a single 2-qubit XY / adjacent-swap gate (about 4 CNOTs) does not keep TSP tours valid (test T8: 17 % of
the probability stays on valid tours); keeping tours valid needs whole row/column swaps or the 4-qubit rectangle
exchange. Compare methods by quality against cumulative CNOTs (GUI chart "Quality against circuit CNOTs"), not
only against layers.

## Not modelled

Noise and decoherence (on a device, the tour encoding leaks into invalid bit strings), finite-shot statistics,
qubit connectivity and routing (SWAP overhead), state preparation of non-product start states (the uniform
superposition of tours, Hartree–Fock is a product state), and hardware-specific native gates. Claims in the
thesis are about the ideal algorithms: convergence, trainability and the algebra of the ansatz.
