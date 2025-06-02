# 📦 tsp.py
import pennylane as qml
import networkx as nx
import matplotlib.pyplot as plt
from pennylane import numpy as np
import numpy as numpy_orig  # Regular numpy for some operations
from collections import defaultdict
import itertools

def create_random_tsp_graph(n_cities, seed=None, min_dist=1, max_dist=10):
    if seed is not None:
        numpy_orig.random.seed(seed)
    G = nx.complete_graph(n_cities)
    for u, v in G.edges():
        G[u][v]['weight'] = numpy_orig.random.uniform(min_dist, max_dist)
    # Compute positions
    pos = nx.spring_layout(G, seed=seed)
    # Draw nodes and edges
    plt.figure(figsize=(6, 6))
    nx.draw(G, pos, with_labels=True, node_color='lightblue')
    # Format the edge labels to 2 decimals
    raw_labels = nx.get_edge_attributes(G, 'weight')
    edge_labels = {edge: f"{w:.2f}" for edge, w in raw_labels.items()}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=8)
    plt.title(f"Random TSP Graph ({n_cities} cities, seed={seed})")
    plt.axis('off')
    return plt, G

def build_qubo(G, penalty=100):
    n_cities = len(G.nodes)
    Q = defaultdict(float)

    A = penalty  # Penalty for constraints

    # Objective: minimize travel distance
    for i in range(n_cities):
        for j in range(n_cities):
            if i != j:
                d = G[i][j]['weight']
                for t in range(n_cities):
                    next_t = (t + 1) % n_cities
                    Q[((i, t), (j, next_t))] += d

    # Constraint 1: Each city appears exactly once in the tour
    # (sum_{t} x_{i,t} - 1)^2 = sum_{t} x_{i,t}^2 - 2*sum_{t} x_{i,t} + 1
    for i in range(n_cities):
        # Linear terms: -2*A*x_{i,t}
        for t in range(n_cities):
            Q[((i, t), (i, t))] -= 2 * A
        
        # Quadratic terms: A * x_{i,t1} * x_{i,t2} for t1 != t2
        for t1 in range(n_cities):
            Q[((i, t1), (i, t1))] += A  # Diagonal term
            for t2 in range(t1 + 1, n_cities):
                Q[((i, t1), (i, t2))] += 2 * A  # Off-diagonal term

    # Constraint 2: Each position is filled by exactly one city
    # (sum_{i} x_{i,t} - 1)^2 = sum_{i} x_{i,t}^2 - 2*sum_{i} x_{i,t} + 1
    for t in range(n_cities):
        # Linear terms: -2*A*x_{i,t}
        for i in range(n_cities):
            Q[((i, t), (i, t))] -= 2 * A
        
        # Quadratic terms: A * x_{i1,t} * x_{i2,t} for i1 != i2
        for i1 in range(n_cities):
            Q[((i1, t), (i1, t))] += A  # Diagonal term
            for i2 in range(i1 + 1, n_cities):
                Q[((i1, t), (i2, t))] += 2 * A  # Off-diagonal term

    # Flatten variable mapping
    var_index = {}
    index_var = {}
    counter = 0

    for i in range(n_cities):
        for t in range(n_cities):
            var_index[(i, t)] = counter
            index_var[counter] = (i, t)
            counter += 1

    return Q, index_var, var_index

def qubo_to_ising_hamiltonian(Q, var_index, penalty_weight=100, n_cities=None):
    """
    Converts a QUBO dictionary Q[(i, j)] = q_ij into a PennyLane Ising Hamiltonian.

    Args:
        Q: dict mapping variable pairs (i, j) to QUBO weights
        var_index: dict mapping (i, t) → qubit index (flattened index)
        penalty_weight: penalty weight for constant offset calculation
        n_cities: number of cities for constant offset calculation

    Returns:
        qml.Hamiltonian object representing the Ising Hamiltonian
    """
    ising_h = defaultdict(float)
    ising_J = defaultdict(float)
    
    # Calculate the number of cities if not provided
    if n_cities is None:
        import math
        n_cities = int(math.sqrt(len(var_index)))
    
    # Constant offset from constraint penalties: 2 * n_cities * penalty_weight
    offset = 2 * n_cities * penalty_weight

    for (u, v), qval in Q.items():
        if u == v:
            # Diagonal term
            ising_h[u] -= qval / 2
            offset     += qval / 2
        else:
            # Off-diagonal term
            ising_J[(u, v)] += qval / 4
            ising_h[u]      -= qval / 4
            ising_h[v]      -= qval / 4
            offset          += qval / 4

    coeffs = []
    ops = []

    # Linear Z terms
    for var, hval in ising_h.items():
        qubit = var_index[var]
        coeffs.append(hval)
        ops.append(qml.PauliZ(wires=qubit))

    # Quadratic Z⊗Z terms
    for (u, v), jval in ising_J.items():
        qubit_u = var_index[u]
        qubit_v = var_index[v]
        coeffs.append(jval)
        ops.append(qml.PauliZ(wires=qubit_u) @ qml.PauliZ(wires=qubit_v))

    # Constant offset (as identity on any wire, say 0)
    coeffs.append(offset)
    ops.append(qml.Identity(wires=0))

    return qml.Hamiltonian(coeffs, ops)

# Function to test the Hamiltonian against classical and Ising-model tours
def hamiltonian_test(tours_to_test, G, n_cities, cost_H):  # type: ignore
    def tour_to_onehot_flat(tour, n):
        flat = []
        for t, city in enumerate(tour):
            if city < n:
                # valid city → one-hot of length n
                onehot = [1 if i == city else 0 for i in range(n)]
                flat.extend(onehot[::-1])

            else:
                # invalid city → inject its raw binary representation
                bin_str = bin(city)[2:].zfill(n)  # pad to n bits
                bin_digits = [int(bit) for bit in bin_str]
                flat.extend(bin_digits[::-1])
        return flat

    # Calculate tours in classical way
    calc_tours_classical = []
    for tour in tours_to_test:
        loop = tour + [tour[0]]
        calc_tours_classical.append(sum(G[u][v]['weight'] for u, v in zip(loop[:-1], loop[1:])))

    # Calculate tours in Ising-model
    tests_onehot = []
    for tour in tours_to_test:
        tests_onehot.append(tour_to_onehot_flat(tour, n_cities))

    for i, row in enumerate(tests_onehot):
        print(i, row)

    n_qubits = n_cities * n_cities
    # --- 2) Set up PennyLane device and QNode ---
    dev = qml.device("lightning.gpu", wires=n_qubits)

    @qml.qnode(dev)
    def eval_cost(bitstring):
        # Prepare computational-basis state
        qml.BasisState(np.array(bitstring), wires=range(n_qubits))
        # Measure expectation of your cost Hamiltonian
        return qml.expval(cost_H)

    # --- 3) Evaluate and print energies ---
    calc_tours_ising = []
    for tour in tests_onehot:
        calc_tours_ising.append(eval_cost(tour))

    return calc_tours_classical, calc_tours_ising

def ring_mixer(n_cities, var_to_index):
    """
    Create ring mixer for TSP that preserves the constraint structure.
    This mixer performs rotations between adjacent positions for each city,
    which helps maintain the one-hot constraint structure.
    
    Args:
        n_cities: Number of cities
        var_to_index: Variable to qubit index mapping
    
    Returns:
        qml.Hamiltonian: Ring mixer
    """
    coeffs = []
    ops = []
    
    # Ring mixer: swap adjacent positions for each city
    for city in range(n_cities):
        for pos in range(n_cities):
            next_pos = (pos + 1) % n_cities
            var1 = (city, pos)
            var2 = (city, next_pos)
            qubit1 = var_to_index[var1]
            qubit2 = var_to_index[var2]
            
            # XX + YY terms (XY interaction)
            coeffs.append(0.5)
            ops.append(qml.PauliX(wires=qubit1) @ qml.PauliX(wires=qubit2))
            coeffs.append(0.5)
            ops.append(qml.PauliY(wires=qubit1) @ qml.PauliY(wires=qubit2))
    
    # Ring mixer: swap adjacent cities for each position
    for pos in range(n_cities):
        for city in range(n_cities):
            next_city = (city + 1) % n_cities
            var1 = (city, pos)
            var2 = (next_city, pos)
            qubit1 = var_to_index[var1]
            qubit2 = var_to_index[var2]
            
            # XX + YY terms (XY interaction)
            coeffs.append(0.5)
            ops.append(qml.PauliX(wires=qubit1) @ qml.PauliX(wires=qubit2))
            coeffs.append(0.5)
            ops.append(qml.PauliY(wires=qubit1) @ qml.PauliY(wires=qubit2))
    
    return qml.Hamiltonian(coeffs, ops)

def constrained_xy_mixer(n_cities, var_index):
    """
    Build a one-hot-preserving mixer Hamiltonian for TSP.

    Args:
        n_cities (int): number of cities (also number of tour positions).
        var_index (dict[(city, pos) -> wire]): mapping from (city, position) to qubit index.

    Returns:
        qml.Hamiltonian: mixer Hamiltonian = sum_{valid swaps} (X_i X_j + Y_i Y_j).
    """
    coeffs = []
    ops = []

    # 1) Swap between different cities at the same tour position
    for pos in range(n_cities):
        for i in range(n_cities):
            for j in range(i+1, n_cities):
                q1 = var_index[(i, pos)]
                q2 = var_index[(j, pos)]
                # XY swap = ½(X X + Y Y), but scaling can be absorbed into overall schedule.
                coeffs += [1.0, 1.0]
                ops    += [qml.PauliX(q1) @ qml.PauliX(q2),
                           qml.PauliY(q1) @ qml.PauliY(q2)]

    # 2) Swap between different positions for the same city
    for city in range(n_cities):
        for p in range(n_cities):
            for q in range(p+1, n_cities):
                q1 = var_index[(city, p)]
                q2 = var_index[(city, q)]
                coeffs += [1.0, 1.0]
                ops    += [qml.PauliX(q1) @ qml.PauliX(q2),
                           qml.PauliY(q1) @ qml.PauliY(q2)]

    return qml.Hamiltonian(coeffs, ops)

def onehot_to_tour(onehot_bitstring, n_cities):
    # 3) Convert the one-hot vector to a tour
    tour_by_time = []
    for t in range(n_cities):
        bits = onehot_bitstring[t * n_cities : (t + 1) * n_cities]
        if "1" in bits:
            city = bits.index("1")
        else:
            city = 0
        tour_by_time.append(city)
    return tour_by_time

def run_qaoa(cost_H, mixer_H, var_index, p=2, lr=0.1, epochs=100):
    # 1. Infer #qubits and #cities
    n_qubits = len(var_index)
    import math
    n_cities = int(math.sqrt(n_qubits))

    # 2. Prepare a valid initial tour: city i at position i
    initial_state = np.zeros(n_qubits, dtype=int)
    for i in range(n_cities):
        initial_state[var_index[(i, i)]] = 1

    print(f"Initial state: {initial_state}")
    print(f"Initial tour: {[i for i in range(n_cities)]}")
    
    # 4. Device and wires
    dev = qml.device("lightning.gpu", wires=n_qubits)
    wires = list(range(n_qubits))

    # 5. QAOA layer definition
    def qaoa_layer(gamma, alpha):
        qml.qaoa.cost_layer(gamma, cost_H)
        qml.qaoa.mixer_layer(alpha, mixer_H)

    # 6. QNode for optimization
    @qml.qnode(dev)
    def qaoa_circuit(params):
        qml.BasisState(initial_state, wires=wires)
        qml.layer(qaoa_layer, p, params[0], params[1])
        return qml.expval(cost_H)

    @qml.qnode(dev)
    def probs_circuit(params):
        qml.BasisState(initial_state, wires=wires)
        qml.layer(qaoa_layer, p, params[0], params[1])
        return qml.probs(wires=wires)

    # Check baseline energy
    baseline_energy = qaoa_circuit(np.array([[0.0] * p, [0.0] * p]))
    print(f"Baseline energy (no rotations): {baseline_energy}")

    # 7. Optimization loop with better initialization
    opt = qml.AdamOptimizer(stepsize=lr)
    # Initialize parameters with small random values
    numpy_orig.random.seed(42)
    params = np.array([
        numpy_orig.random.uniform(0, 0.1, p),  # gamma parameters (small)
        numpy_orig.random.uniform(0, 0.1, p)   # beta parameters (small)
    ], requires_grad=True)

    best_energy = float('inf')
    best_params = params.copy()
    best_bitstring = ""
    best_tour = []

    print(f"Starting optimization with {epochs} epochs...")
    
    for epoch in range(epochs):
        params, energy = opt.step_and_cost(qaoa_circuit, params)
        
        if energy < best_energy:
            best_energy = energy
            best_params = params.copy()
            
        # Every 10 epochs, sample the current best state
        if epoch % 10 == 0 or epoch == epochs - 1:
            probs = probs_circuit(best_params)
            max_idx = numpy_orig.argmax(probs)
            best_bitstring = format(max_idx, f"0{n_qubits}b")
            best_tour = onehot_to_tour(best_bitstring, n_cities)
            
            print(f"Epoch {epoch:3d}: Energy = {energy:.6f}, Best = {best_energy:.6f}")
            print(f"            Best tour: {best_tour}, params: γ={params[0][:3]}, β={params[1][:3]}")

    return best_tour, best_bitstring, best_energy


def run_tsp(n_cities=5, seed=None, epochs=10, lr=0.1, p=2, A=100):
    plt ,G = create_random_tsp_graph(n_cities, seed=seed)
    Q, index_var, var_index = build_qubo(G, A)
    cost_h = qubo_to_ising_hamiltonian(Q, var_index)
    mixer_h = ring_mixer(n_cities, var_index)
    tour_by_time, best_bitstring, energy = run_qaoa(cost_h, mixer_h, var_index, p=p, lr=lr, epochs=epochs)
    print("Best tour by time:", tour_by_time)


run_tsp(n_cities=4, seed=10, epochs=100, lr=0.01, p=10, A=5000)