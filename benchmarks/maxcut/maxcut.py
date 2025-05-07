import pennylane as qml
import networkx as nx
import matplotlib.pyplot as plt
from pennylane import numpy as np
import numpy as onp
from collections import defaultdict
import itertools

def create_random_maxcut_graph(n_nodes, edge_prob=0.5, seed=None, min_weight=1, max_weight=10):
    """Create a random graph for MaxCut problem."""
    if seed is not None:
        onp.random.seed(seed)
    
    G = nx.erdos_renyi_graph(n_nodes, edge_prob, seed=seed)
    
    # Add random weights to edges
    for (u, v) in G.edges():
        G[u][v]['weight'] = onp.random.uniform(min_weight, max_weight)
    
    # Visualize the graph
    pos = nx.spring_layout(G, seed=seed)
    plt.figure(figsize=(8, 6))
    nx.draw(G, pos, with_labels=True, node_color='lightblue', node_size=500)
    edge_labels = nx.get_edge_attributes(G, 'weight')
    edge_labels = {k: f"{v:.1f}" for k, v in edge_labels.items()}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels)
    plt.title(f"MaxCut Graph ({n_nodes} nodes)")
    plt.show()
    return plt, G

def build_maxcut_qubo(G):
    """
    Build QUBO formulation for MaxCut problem.
    
    For MaxCut QUBO, we want to MINIMIZE the cost of edges within the same partition.
    Cost = sum_{(i,j) in E} w_{ij} * (1 - x_i ⊕ x_j)
    where x_i ⊕ x_j = x_i + x_j - 2*x_i*x_j
    
    So: Cost = sum_{(i,j) in E} w_{ij} * (1 - (x_i + x_j - 2*x_i*x_j))
              = sum_{(i,j) in E} w_{ij} * (1 - x_i - x_j + 2*x_i*x_j)
    """
    n_nodes = len(G.nodes)
    Q = defaultdict(float)
    
    # Create variable index mapping
    var_index = {}
    index_var = {}
    for i, node in enumerate(G.nodes):
        var_index[node] = i
        index_var[i] = node
    
    # MaxCut objective: MINIMIZE cost of edges within same partition
    # Cost = sum_{(i,j) in E} w_{ij} * (1 - x_i - x_j + 2*x_i*x_j)
    constant_offset = 0.0
    
    for (u, v) in G.edges():
        weight = G[u][v]['weight']
        
        # Constant term: +w_{ij}
        constant_offset += weight
        
        # Linear terms: -w_{ij} * x_i and -w_{ij} * x_j
        Q[(u, u)] -= weight
        Q[(v, v)] -= weight
        
        # Quadratic term: +2*w_{ij} * x_i * x_j
        Q[(u, v)] += 2 * weight
    
    return Q, index_var, var_index, constant_offset

def qubo_to_ising_hamiltonian(Q, var_index, constant_offset=0.0):
    """
    Convert QUBO to Ising Hamiltonian for MaxCut.
    """
    ising_h = defaultdict(float)
    ising_J = defaultdict(float)
    offset = constant_offset  # Start with the QUBO constant

    for (u, v), qval in Q.items():
        if u == v:
            ising_h[u] -= qval / 2
            offset     += qval / 2
        else:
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

    # Constant offset - this is crucial for matching classical costs
    coeffs.append(offset)
    ops.append(qml.Identity(wires=0))

    return qml.Hamiltonian(coeffs, ops)

def standard_mixer(n_qubits):
    """
    Standard X-mixer Hamiltonian H = sum_i X_i
    """
    coeffs = [1.0] * n_qubits
    ops    = [qml.PauliX(wires=i) for i in range(n_qubits)]
    return qml.Hamiltonian(coeffs, ops)

def bitstring_to_partition(bitstring, node_list):
    """
    Convert bitstring to partition for MaxCut.
    
    Args:
        bitstring: binary string (e.g., "1010")
        node_list: list of nodes in order
        
    Returns:
        partition_0: nodes with bit value 0
        partition_1: nodes with bit value 1
    """
    partition_0 = []
    partition_1 = []
    
    for i, bit in enumerate(bitstring):
        if bit == '0':
            partition_0.append(node_list[i])
        else:
            partition_1.append(node_list[i])
    
    return partition_0, partition_1



def hamiltonian_test_maxcut(G, cost_H):
    """
    Test MaxCut Hamiltonian against classical evaluation.
    """
    n_nodes = len(G.nodes)
    node_list = list(G.nodes)
    
    # Test all possible partitions for small graphs
    if n_nodes <= 6:  # Only for small graphs
        print("Testing Hamiltonian vs Classical:")
        
        try:
            dev = qml.device("lightning.gpu", wires=n_nodes)
        except:
            dev = qml.device("lightning.qubit", wires=n_nodes)
        
        @qml.qnode(dev)
        def eval_cost(bitstring):
            qml.BasisState(onp.array(bitstring), wires=range(n_nodes))
            return qml.expval(cost_H)
        
        for i in range(min(8, 2**n_nodes)):  # Test first 8 configurations
            bitstring = format(i, f'0{n_nodes}b')
            partition_0, partition_1 = bitstring_to_partition(bitstring, node_list)
            
            # Quantum evaluation
            quantum_cost = eval_cost([int(b) for b in bitstring])
            
            print(f"Bitstring: {bitstring}, Partitions: {partition_0}|{partition_1}")
            print(f"  Quantum cost: {quantum_cost:.4f}")
            print()

def find_greedy_maxcut_solution(G, num_trials=10):
    """
    Find a good MaxCut solution using greedy heuristic.
    Returns the bitstring representation of the partition.
    
    Args:
        G: NetworkX graph
        num_trials: number of random starting points to try
    """
    nodes = list(G.nodes())
    n_nodes = len(nodes)
    
    def evaluate_cost(partition_0, partition_1):
        """Calculate cost of edges within same partition"""
        cost = 0.0
        for (u, v) in G.edges():
            weight = G[u][v]['weight']
            # Add cost if both nodes are in the same partition
            if (u in partition_0 and v in partition_0) or (u in partition_1 and v in partition_1):
                cost += weight
        return cost
    
    # Try multiple random starting points
    best_cost = float('inf')
    best_bitstring = None
    
    for seed in range(num_trials):
        partition_0 = []
        partition_1 = []
        
        # Randomly assign first node
        np.random.seed(seed)
        if np.random.random() > 0.5:
            partition_0.append(nodes[0])
        else:
            partition_1.append(nodes[0])
        
        # Greedily assign remaining nodes
        for node in nodes[1:]:
            # Calculate cost if we add node to partition_0
            cost_0 = evaluate_cost(partition_0 + [node], partition_1)
            cost_1 = evaluate_cost(partition_0, partition_1 + [node])
            
            if cost_0 <= cost_1:
                partition_0.append(node)
            else:
                partition_1.append(node)
        
        # Calculate final cost
        final_cost = evaluate_cost(partition_0, partition_1)
        if final_cost < best_cost:
            best_cost = final_cost
            # Convert partition to bitstring
            bitstring = ['0'] * n_nodes
            for node in partition_1:
                bitstring[node] = '1'
            best_bitstring = ''.join(bitstring)
    
    return best_bitstring, best_cost

def run_maxcut_example(n_nodes=4, seed=42, epochs=100, lr=0.1, p=2):
    """
    Run a complete MaxCut example.
    """
    # Create graph
    plt, G = create_random_maxcut_graph(n_nodes, seed=seed)
    
    # Build QUBO and convert to Ising
    Q, index_var, var_index, constant_offset = build_maxcut_qubo(G)
    cost_h = qubo_to_ising_hamiltonian(Q, var_index, constant_offset)
    mixer_h = standard_mixer(n_nodes)
    
    # Test Hamiltonian (for small graphs)
    if n_nodes <= 6:
        hamiltonian_test_maxcut(G, cost_h)
    
    print(f"MaxCut problem with {n_nodes} nodes created.")
    print(f"Graph edges: {list(G.edges(data=True))}")
    
    return G, cost_h, mixer_h, var_index

def evaluate_maxcut_value(G, partition):
    """
    Evaluate the MaxCut value (number of edges cut) for a given partition.
    
    Args:
        G: NetworkX graph
        partition: tuple of two lists (partition_0, partition_1)
    
    Returns:
        float: Total weight of edges cut between partitions
    """
    partition_0, partition_1 = partition
    cut_value = 0
    
    for edge in G.edges():
        u, v = edge
        weight = G[u][v].get('weight', 1)
        # Check if nodes are in different partitions
        if (u in partition_0 and v in partition_1) or (u in partition_1 and v in partition_0):
            cut_value += weight
    
    return cut_value

if __name__ == "__main__":
    # Example usage
    G, cost_h, mixer_h, var_index = run_maxcut_example(n_nodes=4, seed=42)