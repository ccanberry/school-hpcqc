#!/usr/bin/env python3
"""
Test script to verify TSP cost function produces reasonable values.
"""

import sys
import os
sys.path.insert(0, os.path.abspath('.'))

from benchmarks.tsp.tsp import (
    create_random_tsp_graph,
    build_qubo,
    qubo_to_ising_hamiltonian,
    find_greedy_tsp_solution,
    evaluate_tsp_tour_cost,
    tour_to_onehot,
    onehot_to_tour
)
import numpy as np

def test_tsp_cost_function():
    """Test that the TSP cost function produces reasonable values."""
    print("Testing TSP cost function...")
    
    # Create a small TSP instance
    n_cities = 4
    _, G = create_random_tsp_graph(n_cities, seed=42)
    
    # Print graph weights
    print(f"\nGraph weights:")
    for u, v in G.edges():
        print(f"  {u} -> {v}: {G[u][v]['weight']:.3f}")
    
    # Find greedy solution
    greedy_tour = find_greedy_tsp_solution(G, n_cities)
    greedy_cost = evaluate_tsp_tour_cost(G, greedy_tour)
    print(f"\nGreedy tour: {greedy_tour}")
    print(f"Greedy cost: {greedy_cost:.3f}")
    
    # Convert to bitstring and back
    bitstring = tour_to_onehot(greedy_tour, n_cities)
    recovered_tour = onehot_to_tour(bitstring, n_cities)
    print(f"Bitstring: {bitstring}")
    print(f"Recovered tour: {recovered_tour}")
    
    # Test different penalty weights
    penalty_weights = [10, 50, 100, 500]
    
    for penalty in penalty_weights:
        print(f"\n--- Testing with penalty weight: {penalty} ---")
        
        # Build QUBO
        Q, _, var_index = build_qubo(G, penalty)
        
        # Convert to Hamiltonian
        cost_H = qubo_to_ising_hamiltonian(Q, var_index, penalty_weight=penalty, n_cities=n_cities)
        
        # Test with greedy solution bitstring
        # Convert bitstring to quantum state representation
        # For testing, we'll create a simple state vector
        
        # Create all-zero state (corresponds to classical bitstring 00000...)
        all_zero_state = np.zeros(2**len(var_index))
        all_zero_state[0] = 1.0
        
        # Create greedy solution state
        greedy_state_idx = int(bitstring, 2)
        greedy_state = np.zeros(2**len(var_index))
        greedy_state[greedy_state_idx] = 1.0
        
        print(f"  Greedy solution corresponds to state index: {greedy_state_idx}")
        print(f"  Classical tour cost: {greedy_cost:.3f}")
        
        # For a valid tour, the QUBO cost should be close to the classical cost
        # (penalty terms should be zero for valid solutions)
        
        # Manual QUBO evaluation for greedy solution
        qubo_cost = 0.0
        bitstring_array = [int(b) for b in bitstring]
        
        for (var1, var2), qval in Q.items():
            idx1 = var_index[var1]
            idx2 = var_index[var2]
            
            if var1 == var2:
                qubo_cost += qval * bitstring_array[idx1]
            else:
                qubo_cost += qval * bitstring_array[idx1] * bitstring_array[idx2]
        
        print(f"  QUBO cost for greedy solution: {qubo_cost:.3f}")
        print(f"  Difference from classical cost: {abs(qubo_cost - greedy_cost):.3f}")
        
        # The difference should be small for valid tours
        if abs(qubo_cost - greedy_cost) > 1e-6:
            print(f"  ⚠️  Large difference detected! Check constraint formulation.")
        else:
            print(f"  ✅ Cost function working correctly!")

if __name__ == "__main__":
    test_tsp_cost_function()
