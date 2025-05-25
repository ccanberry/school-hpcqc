#!/usr/bin/env python3
"""
Utility functions for analyzing QAOA cost histories and optimization performance.
"""

import numpy as np
import matplotlib.pyplot as plt
import json
from pathlib import Path

def analyze_cost_history(cost_history, title="QAOA Cost Analysis", save_path=None):
    """
    Analyze and visualize a QAOA cost history.
    
    Args:
        cost_history: List of costs per epoch
        title: Title for the plot
        save_path: Optional path to save the analysis plot
    
    Returns:
        dict: Analysis metrics
    """
    cost_array = np.array(cost_history)
    
    # Calculate metrics
    best_cost = np.min(cost_array)
    final_cost = cost_array[-1]
    best_epoch = np.argmin(cost_array) + 1  # 1-indexed
    
    # Check for early convergence
    convergence_threshold = best_cost * 1.01  # 1% tolerance
    convergence_epoch = None
    for i, cost in enumerate(cost_array):
        if cost <= convergence_threshold:
            convergence_epoch = i + 1
            break
    
    # Check for overfitting (cost getting worse after reaching best)
    epochs_after_best = len(cost_array) - (best_epoch - 1) - 1
    cost_degradation = final_cost - best_cost if final_cost > best_cost else 0
    
    # Calculate improvement rate
    if len(cost_array) > 1:
        initial_cost = cost_array[0]
        total_improvement = initial_cost - best_cost
        improvement_rate = total_improvement / len(cost_array)
    else:
        initial_cost = cost_array[0]
        total_improvement = 0
        improvement_rate = 0
    
    # Detect oscillations (high variance in later epochs)
    if len(cost_array) > 10:
        late_variance = np.var(cost_array[-10:])
        early_variance = np.var(cost_array[:10]) if len(cost_array) >= 20 else np.var(cost_array[:len(cost_array)//2])
        oscillation_ratio = late_variance / early_variance if early_variance > 0 else 0
    else:
        late_variance = np.var(cost_array)
        oscillation_ratio = 0
    
    metrics = {
        'initial_cost': float(initial_cost),
        'best_cost': float(best_cost),
        'final_cost': float(final_cost),
        'best_epoch': int(best_epoch),
        'convergence_epoch': convergence_epoch,
        'total_improvement': float(total_improvement),
        'improvement_rate': float(improvement_rate),
        'cost_degradation': float(cost_degradation),
        'epochs_after_best': int(epochs_after_best),
        'oscillation_ratio': float(oscillation_ratio),
        'converged_early': convergence_epoch is not None and convergence_epoch < len(cost_array) * 0.8
    }
    
    # Create visualization
    plt.figure(figsize=(12, 8))
    
    # Main cost plot
    plt.subplot(2, 2, 1)
    epochs = range(1, len(cost_array) + 1)
    plt.plot(epochs, cost_array, 'b-', alpha=0.7, linewidth=2)
    plt.axhline(y=best_cost, color='r', linestyle='--', alpha=0.7, label=f'Best: {best_cost:.4f}')
    plt.plot(best_epoch, best_cost, 'ro', markersize=8, label=f'Best at epoch {best_epoch}')
    plt.xlabel('Epoch')
    plt.ylabel('Cost')
    plt.title(f'{title}\nBest: {best_cost:.4f}, Final: {final_cost:.4f}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Improvement rate
    plt.subplot(2, 2, 2)
    if len(cost_array) > 1:
        improvements = np.diff(cost_array)
        plt.plot(range(2, len(cost_array) + 1), improvements, 'g-', alpha=0.7)
        plt.axhline(y=0, color='k', linestyle='-', alpha=0.5)
        plt.xlabel('Epoch')
        plt.ylabel('Cost Change')
        plt.title('Cost Change per Epoch')
        plt.grid(True, alpha=0.3)
    
    # Moving average
    plt.subplot(2, 2, 3)
    if len(cost_array) >= 5:
        window = min(10, len(cost_array) // 4)
        moving_avg = np.convolve(cost_array, np.ones(window)/window, mode='valid')
        plt.plot(epochs, cost_array, 'b-', alpha=0.3, label='Original')
        plt.plot(range(window, len(cost_array) + 1), moving_avg, 'r-', linewidth=2, label=f'Moving avg (window={window})')
        plt.xlabel('Epoch')
        plt.ylabel('Cost')
        plt.title('Cost with Moving Average')
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    # Summary text
    plt.subplot(2, 2, 4)
    plt.axis('off')
    summary_text = f"""
Analysis Summary:
━━━━━━━━━━━━━━━━━━━━━━━━━
Initial Cost: {metrics['initial_cost']:.4f}
Best Cost: {metrics['best_cost']:.4f}
Final Cost: {metrics['final_cost']:.4f}
Best Found at Epoch: {metrics['best_epoch']}
Total Improvement: {metrics['total_improvement']:.4f}
Improvement Rate: {metrics['improvement_rate']:.6f}/epoch

Potential Issues:
{'✓ Early convergence detected' if metrics['converged_early'] else '✗ No early convergence'}
{'⚠ Cost degradation after best' if metrics['cost_degradation'] > 0 else '✓ No cost degradation'}
{'⚠ High oscillations' if metrics['oscillation_ratio'] > 2.0 else '✓ Stable optimization'}

Recommendations:
{get_recommendations(metrics)}
    """
    plt.text(0.05, 0.95, summary_text, transform=plt.gca().transAxes, 
             verticalalignment='top', fontfamily='monospace', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Analysis saved to: {save_path}")
    else:
        plt.show()
    
    return metrics

def get_recommendations(metrics):
    """Generate optimization recommendations based on metrics."""
    recommendations = []
    
    if metrics['converged_early']:
        recommendations.append("• Consider reducing learning rate")
        recommendations.append("• Try more epochs")
    
    if metrics['cost_degradation'] > metrics['total_improvement'] * 0.1:
        recommendations.append("• Reduce learning rate to avoid overfitting")
        recommendations.append("• Implement early stopping")
    
    if metrics['oscillation_ratio'] > 2.0:
        recommendations.append("• Use a more stable optimizer (Adam vs SGD)")
        recommendations.append("• Reduce learning rate")
    
    if metrics['improvement_rate'] < 1e-6:
        recommendations.append("• Increase learning rate")
        recommendations.append("• Try different optimizer")
    
    if not recommendations:
        recommendations.append("• Optimization looks good!")
        recommendations.append("• Consider trying higher depth (p)")
    
    return '\n'.join(recommendations[:3])  # Limit to 3 recommendations

def analyze_benchmark_results(results_file):
    """
    Analyze results from a complete benchmark run.
    
    Args:
        results_file: Path to JSON file with benchmark results
    """
    with open(results_file) as f:
        results = json.load(f)
    
    print(f"Analyzing {len(results)} runs from {results_file}")
    
    # Group by configuration
    configs = {}
    for result in results:
        key = f"{result['optimizer']}_{result['init']}_p{result['depth']}"
        if key not in configs:
            configs[key] = []
        configs[key].append(result)
    
    # Analyze each configuration
    for config_name, runs in configs.items():
        print(f"\n📊 Configuration: {config_name}")
        
        best_costs = [r['best_cost'] for r in runs if 'best_cost' in r]
        final_costs = [r['final_energy'] for r in runs]
        
        if best_costs:
            print(f"   Best costs: {np.mean(best_costs):.4f} ± {np.std(best_costs):.4f}")
            print(f"   Final costs: {np.mean(final_costs):.4f} ± {np.std(final_costs):.4f}")
            avg_degradation = np.mean([r['final_epoch_cost'] - r['best_cost'] for r in runs if 'best_cost' in r])
            print(f"   Avg cost degradation: {avg_degradation:.4f}")
        else:
            print(f"   Final costs: {np.mean(final_costs):.4f} ± {np.std(final_costs):.4f}")

if __name__ == "__main__":
    # Example usage
    print("QAOA Cost Analysis Utilities")
    print("This module provides tools for analyzing QAOA optimization performance.")
    
    # Generate example cost history for demonstration
    np.random.seed(42)
    example_history = []
    cost = 10.0
    for i in range(100):
        cost += np.random.normal(-0.05, 0.02)  # Slight downward trend with noise
        if i > 60:  # Add some overfitting after epoch 60
            cost += np.random.normal(0.01, 0.02)
        example_history.append(cost)
    
    print("\nAnalyzing example cost history...")
    metrics = analyze_cost_history(example_history, "Example QAOA Run")
    print("Metrics:", metrics)
