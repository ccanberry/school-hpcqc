#!/usr/bin/env python3
"""
Debug TSP QUBO formulation.
"""

import sys
import os
sys.path.insert(0, os.path.abspath('.'))

from benchmarks.tsp.tsp import build_qubo
import networkx as nx

def debug_qubo():
    """Debug the QUBO formulation for a simple 3-city TSP."""
    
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
    
    # Valid tour: 0 -> 1 -> 2 -> 0
    # Cost: 1 + 3 + 2 = 6
    valid_tour = [0, 1, 2]
    
    # One-hot encoding for valid tour:
    # x_{0,0} = 1, x_{1,1} = 1, x_{2,2} = 1, all others = 0
    # Variables: (city, position)
    # (0,0), (0,1), (0,2), (1,0), (1,1), (1,2), (2,0), (2,1), (2,2)
    #   1      0      0      0      1      0      0      0      1
    
    penalty_weight = 100
    Q, index_to_var, var_to_index = build_qubo(G, penalty_weight)
    
    print(f"\\nVariable mapping:")
    for i, var in index_to_var.items():
        print(f"  {i}: {var}")
    
    print(f"\\nQUBO matrix entries:")
    for (var1, var2), qval in Q.items():
        if abs(qval) > 1e-10:
            print(f"  Q[{var1}, {var2}] = {qval}")
    
    # Manual calculation for valid tour
    print(f"\\nManual QUBO evaluation for valid tour [0,1,2]:")
    
    # Set up bitstring for valid tour
    bitstring = [0] * 9  # 3x3 variables
    bitstring[var_to_index[(0, 0)]] = 1  # city 0 at position 0
    bitstring[var_to_index[(1, 1)]] = 1  # city 1 at position 1
    bitstring[var_to_index[(2, 2)]] = 1  # city 2 at position 2
    
    print(f"Bitstring: {bitstring}")
    
    # Calculate QUBO cost
    total_cost = 0
    objective_cost = 0
    constraint_cost = 0
    
    for (var1, var2), qval in Q.items():
        idx1 = var_to_index[var1]
        idx2 = var_to_index[var2]
        
        if var1 == var2:
            contribution = qval * bitstring[idx1]
        else:
            contribution = qval * bitstring[idx1] * bitstring[idx2]
        
        total_cost += contribution
        
        # Check if this is an objective or constraint term
        if is_objective_term(var1, var2, n_cities):
            objective_cost += contribution
        else:
            constraint_cost += contribution
            
        if abs(contribution) > 1e-10:
            print(f"  Q[{var1}, {var2}] * x_{var1} * x_{var2} = {qval} * {bitstring[idx1]} * {bitstring[idx2]} = {contribution}")
    
    print(f"\\nTotal QUBO cost: {total_cost}")
    print(f"Objective cost: {objective_cost}")
    print(f"Constraint cost: {constraint_cost}")
    print(f"Expected tour cost: 6.0")


def is_objective_term(var1, var2, n_cities):
    """Check if a QUBO term is part of the objective function."""
    city1, pos1 = var1
    city2, pos2 = var2
    
    # Objective terms are for consecutive cities in the tour
    if pos2 == (pos1 + 1) % n_cities:
        return True
    return False


if __name__ == "__main__":
    debug_qubo()
