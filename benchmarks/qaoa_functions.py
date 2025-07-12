"""
Reusable mixer Hamiltonians for QAOA implementations.

This module provides various mixer Hamiltonians that can be used across different
combinatorial optimization problems like TSP, MaxCut, etc.
"""

import pennylane as qml
from pennylane import numpy as pnp


def standard_mixer(n_qubits):
    """
    Create standard X mixer Hamiltonian.
    
    This is the most common mixer used in QAOA, providing equal superposition
    across all computational basis states.
    
    Args:
        n_qubits (int): Number of qubits
    
    Returns:
        qml.Hamiltonian: Standard X mixer H = sum_i X_i
    """
    coeffs = [1.0] * n_qubits
    ops = [qml.PauliX(wires=i) for i in range(n_qubits)]
    return qml.Hamiltonian(coeffs, ops)


def xy_mixer(qubit_pairs, weight=0.5):
    """
    Create XY mixer Hamiltonian for specified qubit pairs.
    
    The XY mixer preserves the total number of excitations and is useful
    for problems with one-hot constraints.
    
    Args:
        qubit_pairs (list): List of (qubit1, qubit2) tuples
        weight (float): Weight for each XY term (default: 0.5)
    
    Returns:
        qml.Hamiltonian: XY mixer H = weight * sum_{(i,j)} (X_i X_j + Y_i Y_j)
    """
    coeffs = []
    ops = []
    
    for qubit1, qubit2 in qubit_pairs:
        # XX term
        coeffs.append(weight)
        ops.append(qml.PauliX(wires=qubit1) @ qml.PauliX(wires=qubit2))
        
        # YY term
        coeffs.append(weight)
        ops.append(qml.PauliY(wires=qubit1) @ qml.PauliY(wires=qubit2))
    
    return qml.Hamiltonian(coeffs, ops)


def constrained_xy_mixer_tsp(n_cities, var_to_index):
    """
    Create constrained XY mixer for TSP that preserves the constraint structure.
    
    This mixer allows transitions between valid TSP states by swapping cities
    within the same position or positions within the same city.
    
    Args:
        n_cities (int): Number of cities
        var_to_index (dict): Variable (city, position) to qubit index mapping
    
    Returns:
        qml.Hamiltonian: Constrained XY mixer for TSP
    """
    qubit_pairs = []
    
    # XY mixer terms that preserve constraints
    # Allow swapping positions for the same city
    for city in range(n_cities):
        for pos1 in range(n_cities):
            for pos2 in range(pos1 + 1, n_cities):
                var1 = (city, pos1)
                var2 = (city, pos2)
                qubit1 = var_to_index[var1]
                qubit2 = var_to_index[var2]
                qubit_pairs.append((qubit1, qubit2))
    
    # Allow swapping cities for the same position
    for pos in range(n_cities):
        for city1 in range(n_cities):
            for city2 in range(city1 + 1, n_cities):
                var1 = (city1, pos)
                var2 = (city2, pos)
                qubit1 = var_to_index[var1]
                qubit2 = var_to_index[var2]
                qubit_pairs.append((qubit1, qubit2))
    
    return xy_mixer(qubit_pairs)


def ring_mixer_tsp(n_cities, var_to_index):
    """
    Create ring mixer for TSP that preserves the constraint structure.
    
    This mixer performs rotations between adjacent positions for each city
    and adjacent cities for each position, which helps maintain the one-hot
    constraint structure while allowing exploration of the solution space.
    
    Args:
        n_cities (int): Number of cities
        var_to_index (dict): Variable (city, position) to qubit index mapping
    
    Returns:
        qml.Hamiltonian: Ring mixer for TSP
    """
    qubit_pairs = []
    
    # Ring mixer: swap adjacent positions for each city
    for city in range(n_cities):
        for pos in range(n_cities):
            next_pos = (pos + 1) % n_cities
            var1 = (city, pos)
            var2 = (city, next_pos)
            qubit1 = var_to_index[var1]
            qubit2 = var_to_index[var2]
            qubit_pairs.append((qubit1, qubit2))
    
    # Ring mixer: swap adjacent cities for each position
    for pos in range(n_cities):
        for city in range(n_cities):
            next_city = (city + 1) % n_cities
            var1 = (city, pos)
            var2 = (next_city, pos)
            qubit1 = var_to_index[var1]
            qubit2 = var_to_index[var2]
            qubit_pairs.append((qubit1, qubit2))
    
    return xy_mixer(qubit_pairs)


def parity_mixer(n_qubits, parity_groups):
    """
    Create parity mixer for problems with parity constraints.
    
    This mixer preserves the parity of specified groups of qubits,
    useful for problems with conservation laws.
    
    Args:
        n_qubits (int): Total number of qubits
        parity_groups (list): List of lists, each containing qubit indices
                             that should have their parity preserved
    
    Returns:
        qml.Hamiltonian: Parity-preserving mixer
    """
    coeffs = []
    ops = []
    
    for group in parity_groups:
        if len(group) < 2:
            continue
            
        # Create XY terms for consecutive pairs in the group
        for i in range(len(group) - 1):
            qubit1 = group[i]
            qubit2 = group[i + 1]
            
            # XX term
            coeffs.append(0.5)
            ops.append(qml.PauliX(wires=qubit1) @ qml.PauliX(wires=qubit2))
            
            # YY term  
            coeffs.append(0.5)
            ops.append(qml.PauliY(wires=qubit1) @ qml.PauliY(wires=qubit2))
    
    return qml.Hamiltonian(coeffs, ops)


def grover_mixer(n_qubits, marked_states=None):
    """
    Create Grover-like mixer that amplifies marked states.
    
    This mixer can be used when we have knowledge of good solutions
    and want to bias the search towards them.
    
    Args:
        n_qubits (int): Number of qubits
        marked_states (list): List of bitstrings representing marked states
                             If None, defaults to standard mixer
    
    Returns:
        qml.Hamiltonian: Grover-like mixer
    """
    if marked_states is None:
        return standard_mixer(n_qubits)
    
    coeffs = []
    ops = []
    
    # For simplicity, this implementation uses the standard mixer
    # A full Grover mixer would require more complex state preparation
    # TODO: Implement full Grover mixer with oracle
    return standard_mixer(n_qubits)


def custom_mixer_from_adjacency(adjacency_matrix, mixer_type='xy'):
    """
    Create custom mixer based on adjacency relationships.
    
    Args:
        adjacency_matrix (array): 2D array where adjacency_matrix[i][j] = 1
                                 if qubits i and j should be connected in mixer
        mixer_type (str): Type of mixer - 'xy', 'x', or 'z'
    
    Returns:
        qml.Hamiltonian: Custom mixer based on adjacency
    """
    coeffs = []
    ops = []
    n_qubits = len(adjacency_matrix)
    
    if mixer_type == 'xy':
        for i in range(n_qubits):
            for j in range(i + 1, n_qubits):
                if adjacency_matrix[i][j]:
                    # XX term
                    coeffs.append(0.5)
                    ops.append(qml.PauliX(wires=i) @ qml.PauliX(wires=j))
                    
                    # YY term
                    coeffs.append(0.5)
                    ops.append(qml.PauliY(wires=i) @ qml.PauliY(wires=j))
    
    elif mixer_type == 'x':
        for i in range(n_qubits):
            for j in range(i + 1, n_qubits):
                if adjacency_matrix[i][j]:
                    coeffs.append(1.0)
                    ops.append(qml.PauliX(wires=i) @ qml.PauliX(wires=j))
    
    elif mixer_type == 'z':
        for i in range(n_qubits):
            for j in range(i + 1, n_qubits):
                if adjacency_matrix[i][j]:
                    coeffs.append(1.0)
                    ops.append(qml.PauliZ(wires=i) @ qml.PauliZ(wires=j))
    
    return qml.Hamiltonian(coeffs, ops)


# Convenience functions for common use cases
def get_mixer(mixer_type, **kwargs):
    """
    Factory function to get mixer by type.
    
    Args:
        mixer_type (str): Type of mixer ('standard', 'xy', 'constrained_xy_tsp', 
                         'ring_tsp', 'parity', 'grover', 'custom')
        **kwargs: Additional arguments specific to mixer type
    
    Returns:
        qml.Hamiltonian: Requested mixer
    """
    if mixer_type == 'standard':
        return standard_mixer(kwargs['n_qubits'])
    
    elif mixer_type == 'xy':
        return xy_mixer(kwargs['qubit_pairs'], kwargs.get('weight', 0.5))
    
    elif mixer_type == 'constrained_xy_tsp':
        return constrained_xy_mixer_tsp(kwargs['n_cities'], kwargs['var_to_index'])
    
    elif mixer_type == 'ring_tsp':
        return ring_mixer_tsp(kwargs['n_cities'], kwargs['var_to_index'])
    
    elif mixer_type == 'parity':
        return parity_mixer(kwargs['n_qubits'], kwargs['parity_groups'])
    
    elif mixer_type == 'grover':
        return grover_mixer(kwargs['n_qubits'], kwargs.get('marked_states'))
    
    elif mixer_type == 'custom':
        return custom_mixer_from_adjacency(
            kwargs['adjacency_matrix'], 
            kwargs.get('mixer_type', 'xy')
        )
    
    else:
        raise ValueError(f"Unknown mixer type: {mixer_type}")
