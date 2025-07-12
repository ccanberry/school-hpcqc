# 📦 tsp.py
import pennylane as qml
import networkx as nx
import matplotlib.pyplot as plt
from pennylane import numpy as np
from collections import defaultdict
import itertools

def create_random_tsp_graph(n_cities, seed=None, min_dist=1, max_dist=10):
    if seed is not None:
        np.random.seed(seed)
    G = nx.complete_graph(n_cities)
    for u, v in G.edges():
        G[u][v]['weight'] = np.random.uniform(min_dist, max_dist)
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

def build_qubo(G, penalty_weight):
    """
    Build QUBO formulation for TSP.
    
    Args:
        G: NetworkX graph
        penalty_weight: Weight for constraint violations
    
    Returns:
        tuple: (Q_dict, index_to_var, var_to_index)
    """
    n_cities = len(G.nodes())
    Q = defaultdict(float)
    
    # Create variable mapping: (city, position) -> qubit_index
    var_to_index = {}
    index_to_var = {}
    qubit_idx = 0
    
    for city in range(n_cities):
        for pos in range(n_cities):
            var_to_index[(city, pos)] = qubit_idx
            index_to_var[qubit_idx] = (city, pos)
            qubit_idx += 1
    
    # Build QUBO matrix
    Q = defaultdict(float)
    
    # Objective: minimize tour cost
    # Add cost for edges in the tour
    for city1 in range(n_cities):
        for city2 in range(n_cities):
            if city1 != city2 and G.has_edge(city1, city2):
                weight = G[city1][city2]['weight']
                for pos in range(n_cities):
                    next_pos = (pos + 1) % n_cities
                    # Cost for going from city1 at pos to city2 at next_pos
                    var1 = (city1, pos)
                    var2 = (city2, next_pos)
                    Q[(var1, var2)] += weight

    # Constraint 1: Each city visited exactly once
    # Add penalty: penalty_weight * (sum_{pos} x_{city,pos} - 1)²
    for city in range(n_cities):
        # (sum x - 1)² = sum x² + sum_{i≠j} x_i*x_j - 2*sum x + 1
        for pos in range(n_cities):
            var = (city, pos)
            # x² term (coefficient 1 from expansion)
            Q[(var, var)] += penalty_weight
            # -2x term (coefficient -2 from expansion)
            Q[(var, var)] -= 2 * penalty_weight
            
        # Cross terms x_i * x_j for i ≠ j
        for pos1 in range(n_cities):
            for pos2 in range(pos1 + 1, n_cities):
                var1 = (city, pos1)
                var2 = (city, pos2)
                Q[(var1, var2)] += 2 * penalty_weight

    # Constraint 2: Each position has exactly one city
    # Add penalty: penalty_weight * (sum_{city} x_{city,pos} - 1)²
    for pos in range(n_cities):
        # (sum x - 1)² = sum x² + sum_{i≠j} x_i*x_j - 2*sum x + 1
        for city in range(n_cities):
            var = (city, pos)
            # x² term (coefficient 1 from expansion)
            Q[(var, var)] += penalty_weight
            # -2x term (coefficient -2 from expansion)
            Q[(var, var)] -= 2 * penalty_weight
            
        # Cross terms x_i * x_j for i ≠ j
        for city1 in range(n_cities):
            for city2 in range(city1 + 1, n_cities):
                var1 = (city1, pos)
                var2 = (city2, pos)
                Q[(var1, var2)] += 2 * penalty_weight

    # Add constant terms from constraints: penalty_weight * n_cities * 2 (for both constraint types)
    # This will be handled in the Hamiltonian conversion

    return Q, index_to_var, var_to_index

def qubo_to_ising_hamiltonian(Q, var_to_index, penalty_weight=100, n_cities=None):
    """
    Convert QUBO to Ising Hamiltonian for TSP.
    
    Args:
        Q: QUBO dictionary
        var_to_index: Variable to qubit index mapping
        penalty_weight: Penalty weight for constraints
        n_cities: Number of cities (for constant offset calculation)
    
    Returns:
        qml.Hamiltonian: Ising Hamiltonian
    """
    ising_h = defaultdict(float)
    ising_J = defaultdict(float)
    
    # Constant offset from the expansion of (sum x_i - 1)²
    # Each constraint contributes +penalty_weight to the constant term
    # We have 2*n_cities constraints total (n_cities for each city, n_cities for each position)
    offset = 2 * n_cities * penalty_weight if n_cities is not None else 0.0

    for (var1, var2), qval in Q.items():
        qubit1 = var_to_index[var1]
        qubit2 = var_to_index[var2]
        
        if var1 == var2:
            # Diagonal term: Q[i,i] * x_i -> -Q[i,i]/2 * Z_i + Q[i,i]/2
            ising_h[qubit1] -= qval / 2
            offset += qval / 2
        else:
            # Off-diagonal term: Q[i,j] * x_i * x_j -> Q[i,j]/4 * (I - Z_i - Z_j + Z_i*Z_j)
            ising_J[(qubit1, qubit2)] += qval / 4
            ising_h[qubit1] -= qval / 4
            ising_h[qubit2] -= qval / 4
            offset += qval / 4

    coeffs = []
    ops = []

    # Linear Z terms
    for qubit, hval in ising_h.items():
        coeffs.append(hval)
        ops.append(qml.PauliZ(wires=qubit))

    # Quadratic Z⊗Z terms
    for (qubit1, qubit2), jval in ising_J.items():
        coeffs.append(jval)
        ops.append(qml.PauliZ(wires=qubit1) @ qml.PauliZ(wires=qubit2))

    # Constant offset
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
    for tour in valid_tours:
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
    n_cities = int(np.sqrt(n_qubits)) # type: ignore

    # 2. Prepare a valid initial tour: city i at position i
    initial_state = np.zeros(n_qubits, dtype=int) # type: ignore
    for i in range(n_cities):
        initial_state[ var_index[(i, i)] ] = 1

    print (initial_state)
    # 4. Device and wires
    dev    = qml.device("lightning.gpu", wires=n_qubits)
    wires  = list(range(n_qubits))

    # 5. QAOA layer definition
    def qaoa_layer(gamma, alpha):
        qml.qaoa.cost_layer(gamma, cost_H)
        qml.qaoa.mixer_layer(alpha, mixer_H)

    # 6. QNodes — all now start in the valid tour state
    @qml.qnode(dev)
    def counts_circuit(params):
        qml.BasisState(initial_state, wires=wires)
        qml.layer(qaoa_layer, p, params[0], params[1])
        return qml.counts(wires=wires)

    @qml.qnode(dev)
    def sample_circuit(params):
        qml.BasisState(initial_state, wires=wires)
        qml.layer(qaoa_layer, p, params[0], params[1])
        return qml.sample(wires=wires)

    @qml.qnode(dev)
    def probs_circuit(params):
        qml.BasisState(initial_state, wires=wires)
        qml.layer(qaoa_layer, p, params[0], params[1])
        return qml.probs(wires=wires)

    @qml.qnode(dev)
    def qaoa_circuit(params):
        qml.BasisState(initial_state, wires=wires)
        qml.layer(qaoa_layer, p, params[0], params[1])
        return qml.expval(cost_H)

    @qml.qnode(dev)
    def baseline():
        qml.BasisState(initial_state, wires=wires)
        return qml.expval(cost_H)

    # 7. Optimization loop (unchanged)
    opt = qml.AdamOptimizer(stepsize=lr)
    params = np.array([[0.5] * p, [0.5] * p], requires_grad=True)

    epoch = 0
    energy = 0
    best_bitstring = ""
    tour_by_time = []
    for epoch in range(epochs):
        params, energy = opt.step_and_cost(qaoa_circuit, params)
        print (params)
        # Sample a bitstring for this epoch
        probs = probs_circuit(params)
        # 1) Get the index of the max probability
        max_idx = np.argmax(probs) # type: ignore
        # 2) Convert that index to a bitstring of length num_qubits
        best_bitstring = format(max_idx, f"0{n_qubits}b")
        print("possible_bitstring:", best_bitstring)
        # 3) Convert the bitstring to a tour
        tour_by_time = onehot_to_tour(best_bitstring, n_cities)
        print("Sampled tour at epoch {} (energy {}): {}".format(epoch, energy, tour_by_time))


    return tour_by_time, best_bitstring, energy


def run_tsp(n_cities=5, seed=None, epochs=10, lr=0.1, p=2, A=100):
    plt ,G = create_random_tsp_graph(n_cities, seed=seed)
    Q, index_var, var_index = build_qubo(G, A)
    cost_h = qubo_to_ising_hamiltonian(Q, var_index)
    mixer_h = ring_mixer(n_cities, var_index)
    tour_by_time, best_bitstring, energy = run_qaoa(cost_h, mixer_h, var_index, p=p, lr=lr, epochs=epochs)
    print("Best tour by time:", tour_by_time)


run_tsp(n_cities=4, seed=10, epochs=100, lr=0.01, p=10, A=5000)