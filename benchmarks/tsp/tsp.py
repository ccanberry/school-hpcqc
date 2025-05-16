import numpy as np
import networkx as nx
from collections import defaultdict
import pennylane as qml
from pennylane import numpy as pnp

def create_random_tsp_graph(n_cities, seed=None):
    """
    Create a random complete graph for TSP.
    
    Args:
        n_cities: Number of cities
        seed: Random seed for reproducibility
    
    Returns:
        tuple: (adjacency_matrix, networkx_graph)
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Create complete graph
    G = nx.complete_graph(n_cities)
    
    # Add random weights to edges
    for u, v in G.edges():
        weight = np.random.uniform(1, 10)
        G[u][v]['weight'] = weight
    
    # Create adjacency matrix
    adj_matrix = nx.adjacency_matrix(G, weight='weight').todense()
    
    return adj_matrix, G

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

def standard_mixer(n_qubits):
    """
    Create standard X mixer Hamiltonian.
    
    Args:
        n_qubits: Number of qubits
    
    Returns:
        qml.Hamiltonian: Standard mixer
    """
    coeffs = []
    ops = []
    
    for i in range(n_qubits):
        coeffs.append(1.0)
        ops.append(qml.PauliX(wires=i))
    
    return qml.Hamiltonian(coeffs, ops)

def constrained_xy_mixer(n_cities, var_to_index):
    """
    Create constrained XY mixer for TSP that preserves the constraint structure.
    
    Args:
        n_cities: Number of cities
        var_to_index: Variable to qubit index mapping
    
    Returns:
        qml.Hamiltonian: Constrained XY mixer
    """
    coeffs = []
    ops = []
    
    # XY mixer terms that preserve constraints
    for city in range(n_cities):
        for pos1 in range(n_cities):
            for pos2 in range(pos1 + 1, n_cities):
                var1 = (city, pos1)
                var2 = (city, pos2)
                qubit1 = var_to_index[var1]
                qubit2 = var_to_index[var2]
                
                # XX + YY terms
                coeffs.append(0.5)
                ops.append(qml.PauliX(wires=qubit1) @ qml.PauliX(wires=qubit2))
                coeffs.append(0.5)
                ops.append(qml.PauliY(wires=qubit1) @ qml.PauliY(wires=qubit2))
    
    for pos in range(n_cities):
        for city1 in range(n_cities):
            for city2 in range(city1 + 1, n_cities):
                var1 = (city1, pos)
                var2 = (city2, pos)
                qubit1 = var_to_index[var1]
                qubit2 = var_to_index[var2]
                
                # XX + YY terms
                coeffs.append(0.5)
                ops.append(qml.PauliX(wires=qubit1) @ qml.PauliX(wires=qubit2))
                coeffs.append(0.5)
                ops.append(qml.PauliY(wires=qubit1) @ qml.PauliY(wires=qubit2))
    
    return qml.Hamiltonian(coeffs, ops)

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

def onehot_to_tour(bitstring, n_cities):
    """
    Convert one-hot encoded bitstring to TSP tour.
    
    Args:
        bitstring: Binary string representing the solution
        n_cities: Number of cities
    
    Returns:
        list: Tour as sequence of cities
    """
    tour = [None] * n_cities
    
    for i, bit in enumerate(bitstring):
        if bit == '1':
            city = i // n_cities
            pos = i % n_cities
            tour[pos] = city
    
    # Handle invalid solutions by filling missing positions
    for pos in range(n_cities):
        if tour[pos] is None:
            # Find unassigned city
            assigned_cities = set(c for c in tour if c is not None)
            for city in range(n_cities):
                if city not in assigned_cities:
                    tour[pos] = city
                    break
    
    return tour

def tour_to_onehot(tour, n_cities):
    """
    Convert TSP tour to one-hot encoded bitstring.
    
    Args:
        tour: Tour as sequence of cities
        n_cities: Number of cities
    
    Returns:
        str: One-hot encoded bitstring
    """
    bitstring = ['0'] * (n_cities * n_cities)
    
    for pos, city in enumerate(tour):
        bit_index = city * n_cities + pos
        bitstring[bit_index] = '1'
    
    return ''.join(bitstring)

def find_greedy_tsp_solution(G, n_cities, seed=None):
    """
    Find a good TSP solution using greedy heuristic.
    Returns the tour as a list of cities.
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Start from random city
    current_city = np.random.randint(0, n_cities)
    tour = [current_city]
    unvisited = set(range(n_cities)) - {current_city}
    
    # Greedily visit nearest unvisited city
    while unvisited:
        nearest_city = None
        min_distance = float('inf')
        
        for city in unvisited:
            if G.has_edge(current_city, city):
                distance = G[current_city][city]['weight']
                if distance < min_distance:
                    min_distance = distance
                    nearest_city = city
        
        if nearest_city is not None:
            tour.append(nearest_city)
            unvisited.remove(nearest_city)
            current_city = nearest_city
        else:
            # No direct edge, pick random unvisited city
            nearest_city = np.random.choice(list(unvisited))
            tour.append(nearest_city)
            unvisited.remove(nearest_city)
            current_city = nearest_city
    
    return tour

def evaluate_tsp_tour_cost(G, tour):
    """
    Evaluate the cost of a TSP tour.
    
    Args:
        G: NetworkX graph
        tour: Tour as sequence of cities
    
    Returns:
        float: Total tour cost
    """
    total_cost = 0
    n_cities = len(tour)
    
    for i in range(n_cities):
        current_city = tour[i]
        next_city = tour[(i + 1) % n_cities]
        
        if G.has_edge(current_city, next_city):
            total_cost += G[current_city][next_city]['weight']
        else:
            total_cost += float('inf')  # Invalid edge
    
    return total_cost