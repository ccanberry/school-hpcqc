# utils/plotting.py
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

def plot_cost_evolution(cost_history, plot_dir, filename_prefix, run_info, problem_specific_info=""):
    """
    Create a cost vs. epoch plot with best cost highlighting.
    
    Args:
        cost_history: List of cost values per epoch
        plot_dir: Directory to save the plot
        filename_prefix: Prefix for the plot filename  
        run_info: Dictionary with run information (run_id, num_runs, depth, mixer, optimizer, init_method)
        problem_specific_info: Additional problem-specific info for title/filename
    
    Returns:
        Path to the saved plot file
    """
    plt.figure(figsize=(10, 6))
    plt.plot(cost_history, marker='o', alpha=0.7, label='Cost per epoch')
    
    # Mark the best cost
    best_cost = min(cost_history)
    best_epoch = cost_history.index(best_cost)
    plt.axhline(y=best_cost, color='r', linestyle='--', alpha=0.7, label=f'Best cost: {best_cost:.3f}')
    plt.plot(best_epoch, best_cost, 'ro', markersize=8, label=f'Best at epoch {best_epoch+1}')
    
    plt.xlabel('Epoch')
    plt.ylabel('Cost')
    
    # Build title
    title = (f"{filename_prefix.title()} Run {run_info['run_id']}/{run_info['num_runs']} – "
             f"p={run_info['depth']}, mixer={run_info['mixer']}, "
             f"init={run_info['init_method']}, opt={run_info['optimizer']}")
    if problem_specific_info:
        title += f", {problem_specific_info}"
    title += f"\nBest: {best_cost:.3f} (epoch {best_epoch+1}), Final: {cost_history[-1]:.3f}"
    
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Build filename
    filename = f"{filename_prefix}_p{run_info['depth']}_{run_info['mixer']}_{run_info['optimizer']}_{run_info['init_method']}"
    if problem_specific_info:
        # Clean problem_specific_info for filename
        clean_info = problem_specific_info.replace('=', '').replace(',', '').replace(' ', '')
        filename += f"_{clean_info}"
    filename += f"_run{run_info['run_id']}.png"
    
    plot_file = plot_dir / filename
    plt.savefig(plot_file, dpi=150, bbox_inches='tight')
    plt.close()
    
    return plot_file

def plot_quantum_state_comparison(quantum_states, var_index, plot_dir, filename_prefix, run_info, problem_specific_info=""):
    """
    Create a quantum state comparison plot showing initial vs final state probabilities.
    
    Args:
        quantum_states: List of quantum state probability arrays
        var_index: Variable index for determining number of qubits
        plot_dir: Directory to save the plot
        filename_prefix: Prefix for the plot filename
        run_info: Dictionary with run information (run_id, depth, mixer, optimizer, init_method)
        problem_specific_info: Additional problem-specific info for title/filename
    
    Returns:
        Path to the saved plot file if states available, None otherwise
    """
    if len(quantum_states) < 2:
        return None
        
    plt.figure(figsize=(16, 8))  # Wider figure to accommodate potentially up to 20 bitstrings
    
    # Generate bitstring labels
    n_qubits = len(var_index)
    all_bitstring_labels = [format(i, f'0{n_qubits}b') for i in range(2**n_qubits)]
    
    # Get initial and final states
    initial_state = np.array(quantum_states[0])
    final_state = np.array(quantum_states[-1])
    
    # Get top 10 bitstrings from both initial and final states
    initial_top_indices = np.argsort(initial_state)[-10:][::-1]  # Top 10 descending
    final_top_indices = np.argsort(final_state)[-10:][::-1]      # Top 10 descending
    
    # Combine and get unique indices (merge top 10 from both states)
    combined_indices = list(final_top_indices)  # Start with final state top 10
    
    # Add initial state top indices if not already included
    for idx in initial_top_indices:
        if idx not in combined_indices:
            combined_indices.append(idx)
    
    # Extract the relevant data (will have up to 20 bitstrings, potentially fewer if there's overlap)
    selected_bitstrings = [all_bitstring_labels[i] for i in combined_indices]
    selected_initial_probs = [initial_state[i] for i in combined_indices]
    selected_final_probs = [final_state[i] for i in combined_indices]
    
    # Create bar positions
    x_pos = np.arange(len(selected_bitstrings))
    width = 0.6  # Width for final state bars
    narrow_width = width / 2  # Half width for initial state bars
    
    # Plot bars - initial state narrower, final state full width
    bars1 = plt.bar(x_pos, selected_initial_probs, narrow_width, label='Initial State', color='red', alpha=0.5)
    bars2 = plt.bar(x_pos, selected_final_probs, width, label='Final State', color='blue', alpha=0.7)

    plt.xlabel('Top Bitstrings')
    plt.ylabel('Probability')
    
    # Build title
    title = f'{filename_prefix.title()} Quantum State Evolution (Top States) - Run {run_info["run_id"]}\n'
    title += f'p={run_info["depth"]}, mixer={run_info["mixer"]}, opt={run_info["optimizer"]}'
    if problem_specific_info:
        title += f', {problem_specific_info}'
    title += f', init={run_info["init_method"]}'
    
    plt.title(title)
    plt.legend()
    
    # Show selected bitstring labels
    plt.xticks(x_pos, selected_bitstrings, rotation=45, ha='right', fontsize=9)
    
    # Add probability values on top of bars for better readability
    for i, (bar1, bar2) in enumerate(zip(bars1, bars2)):
        height1 = bar1.get_height()
        height2 = bar2.get_height()
        if height1 > 0.01:  # Only show if probability > 1%
            plt.text(bar1.get_x() + bar1.get_width()/2., height1 + 0.005,
                    f'{height1:.3f}', ha='center', va='bottom', fontsize=7, color='red')
        if height2 > 0.01:  # Only show if probability > 1%
            plt.text(bar2.get_x() + bar2.get_width()/2., height2 + 0.005,
                    f'{height2:.3f}', ha='center', va='bottom', fontsize=7, color='blue')
    
    plt.tight_layout()
    
    # Build filename
    filename = f"{filename_prefix}_states_p{run_info['depth']}_{run_info['mixer']}_{run_info['optimizer']}_{run_info['init_method']}"
    if problem_specific_info:
        # Clean problem_specific_info for filename
        clean_info = problem_specific_info.replace('=', '').replace(',', '').replace(' ', '')
        filename += f"_{clean_info}"
    filename += f"_run{run_info['run_id']}.png"
    
    state_plot_file = plot_dir / filename
    plt.savefig(state_plot_file, dpi=150, bbox_inches='tight')
    plt.close()
    
    return state_plot_file
