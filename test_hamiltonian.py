#!/usr/bin/env python3
"""
Test the full TSP pipeline with Hamiltonian conversion.
"""

import sys
import os
sys.path.insert(0, os.path.abspath('.'))

from benchmarks.tsp.tsp import (
    build_qubo,
    qubo_to_ising_hamiltonian,
    find_greedy_tsp_solution,
    evaluate_tsp_tour_cost,
    tour_to_onehot
)
import networkx as nx
import numpy as np
import pennylane as qml

def test_hamiltonian_evaluation():
    """Test that the Hamiltonian gives reasonable expectation values."""
    
    # Create a simple 3-city TSP
    n_cities = 3
    G = nx.complete_graph(n_cities)
    
    # Set simple weights
    weights = {
        (0, 1): 1.0,
        (0, 2): 2.0,
        (1, 2): 3.0
    }
    
    for (u, v), w in weights.items():
        G[u][v]['weight'] = w
    
    print("Graph weights:")
    for u, v in G.edges():
        print(f"  {u} -> {v}: {G[u][v]['weight']}")
    
    # Valid tour: 0 -> 1 -> 2 -> 0, cost = 1 + 3 + 2 = 6
    valid_tour = [0, 1, 2]
    expected_cost = 6.0
    
    penalty_weight = 100
    Q, index_to_var, var_to_index = build_qubo(G, penalty_weight)
    
    # Convert to Hamiltonian
    H = qubo_to_ising_hamiltonian(Q, var_to_index, penalty_weight=penalty_weight, n_cities=n_cities)
    
    print(f"\\nHamiltonian has {len(H.coeffs)} terms")
    print(f"Constant term: {H.coeffs[-1]}")
    
    # Create quantum device
    n_qubits = len(var_to_index)
    dev = qml.device('default.qubit', wires=n_qubits)
    
    # Test with valid tour state
    bitstring = tour_to_onehot(valid_tour, n_cities)
    print(f"\\nValid tour bitstring: {bitstring}")
    
    # Create quantum circuit that prepares the valid tour state
    @qml.qnode(dev)
    def cost_function():
        # Prepare the valid tour state
        for i, bit in enumerate(bitstring):
            if bit == '1':
                qml.PauliX(wires=i)
        
        return qml.expval(H)
    
    hamiltonian_cost = cost_function()
    print(f"\\nHamiltonian expectation value: {hamiltonian_cost}")
    print(f"Expected tour cost: {expected_cost}")
    print(f"Difference: {abs(hamiltonian_cost - expected_cost)}")
    
    # The Hamiltonian expectation should be close to the tour cost for valid solutions
    if abs(hamiltonian_cost - expected_cost) < 1e-6:
        print("✅ Hamiltonian evaluation is correct!")
    else:
        print("⚠️  Hamiltonian evaluation differs from expected cost")
        
        # Let's check the manual calculation with the constant offset
        manual_qubo_cost = -594.0  # From previous debug
        constant_offset = 2 * n_cities * penalty_weight  # = 6 * 100 = 600
        corrected_cost = manual_qubo_cost + constant_offset
        print(f"\\nManual QUBO cost: {manual_qubo_cost}")
        print(f"Constant offset: {constant_offset}")
        print(f"Corrected cost: {corrected_cost}")
        
        if abs(corrected_cost - expected_cost) < 1e-6:
            print("✅ Manual calculation with offset is correct!")
        else:
            print("⚠️  Still incorrect after adding constant offset")


if __name__ == "__main__":
    test_hamiltonian_evaluation()
