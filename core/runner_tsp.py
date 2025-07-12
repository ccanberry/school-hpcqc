# core/runner_tsp.py
import json
import itertools
import time
from pathlib import Path
import matplotlib.pyplot as plt
import pennylane as qml
import numpy as np

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))
from utils.utils import load_config, ensure_dir
from utils.plotting import plot_cost_evolution, plot_quantum_state_comparison

def run_tsp_from_config(config_path: str):
    # Import TSP-specific modules
    from benchmarks.tsp.tsp import (
        create_random_tsp_graph,
        build_qubo,
        qubo_to_ising_hamiltonian,
        constrained_xy_mixer,
        standard_mixer,
        ring_mixer,
        onehot_to_tour,
        tour_to_onehot,
        find_greedy_tsp_solution,
        evaluate_tsp_tour_cost,
    )
    from core.qaoa import run_qaoa

    # Load and validate config
    cfg = load_config(config_path)

    # Prepare output directories
    log_dir  = ensure_dir(cfg['output']['log_dir'])
    plot_dir = ensure_dir(cfg['output']['plot_dir'])

    # Extract parameters from config
    n_cities   = cfg['problem']['num_cities']
    seed       = cfg['problem'].get('seed')
    penalties  = cfg['problem']['penalty_weight']
    if not isinstance(penalties, list):
        penalties = [penalties]

    depths     = cfg['qaoa']['depths']
    mixers     = cfg['qaoa']['mixers']
    inits      = cfg['qaoa']['initial_params']
    optimizers = cfg['optimizers']
    epochs     = cfg.get('experiment', {}).get('epochs', cfg.get('epochs', 100))
    grad_methods  = cfg['gradient_method']
    num_runs   = cfg['experiment'].get('num_runs', 1)
    
    # Parameter initialization configuration
    param_init_methods = cfg['qaoa'].get('param_initialization', ['random'])
    param_init_values = cfg['qaoa'].get('param_values', None)
    
    # Device configuration
    device_name = cfg.get('device', 'auto')  # auto, lightning.gpu, lightning.qubit, default.qubit

    # Create the graph
    print("TSP PROBLEM SETUP")
    _, G = create_random_tsp_graph(n_cities, seed=seed)
    
    print(f"Graph: {n_cities} cities, {len(G.edges())} edges")
    #print(f"Edges: {list(G.edges(data=True))}")
    
    # Generate optimal solution using greedy method
    num_trials = cfg['qaoa'].get('greedy_num_trials', 1)
    print(f"\nGenerating optimal solution using greedy method:")
    optimal_tour = find_greedy_tsp_solution(G, n_cities)
    optimal_cost = evaluate_tsp_tour_cost(G, optimal_tour)
    optimal_bitstring = tour_to_onehot(optimal_tour, n_cities)
    print(f"Greedy solution cost: {optimal_cost:.3f}, trials: {num_trials}")
    print(f"Optimal solution:")
    print(f"  Tour cost: {optimal_cost:.4f}")
    print(f"  Tour: {optimal_tour}")
    print(f"  Bitstring: {optimal_bitstring}")
    
    print("\nSTARTING QAOA OPTIMIZATION")

    def compute_convergence(history):
        final   = history[-1]
        thresh  = final * 1.01
        for i, c in enumerate(history):
            if c <= thresh:
                return i
        return len(history) - 1

    all_results = []
    experiment_counter = 1

    # Sweep over all parameter combinations
    for depth, mixer, init_method, opt, penalty, grad_method, param_init_method in itertools.product(
        depths, mixers, inits, optimizers, penalties, grad_methods, param_init_methods
    ):
        # Create experiment-specific results list
        experiment_results = []
        
        # Create experiment identifier
        experiment_id = f"exp{experiment_counter:03d}_d{depth}_m{mixer}_i{init_method}_o{opt['name']}_p{penalty}_g{grad_method}_pi{param_init_method}"
        
        for run_id in range(num_runs):
            print(f"Experiment {experiment_counter} - Run {run_id+1}/{num_runs}: p={depth}, mixer={mixer}, optimizer={opt['name']}, penalty={penalty}, init={init_method}, grad={grad_method}, device={device_name}, param_init={param_init_method}")
            
            # Build problem instance
            Q, _, var_index = build_qubo(G, penalty)
            cost_H = qubo_to_ising_hamiltonian(Q, var_index, penalty_weight=penalty, n_cities=n_cities)

            # Select mixer Hamiltonian
            if mixer.lower() == "standard":
                mixer_H = standard_mixer(len(var_index))
            elif mixer.lower() == "constrained_xy":
                mixer_H = constrained_xy_mixer(n_cities, var_index)
            elif mixer.lower() == "ring":
                mixer_H = ring_mixer(n_cities, var_index)
            else:
                raise ValueError(f"Unknown mixer: {mixer}")

            # Use warm start only if init_method is "warm_start"
            warm = None
            if init_method.lower() == "warm_start":
                warm = [int(b) for b in optimal_bitstring]

            # Execute QAOA (all printing happens inside run_qaoa)
            t0 = time.perf_counter()
            params, energy, cost_hist, epoch_times, best_bitstring, quantum_states = run_qaoa(
                cost_H,
                mixer_H,
                var_index,
                p=depth,
                lr=opt['learning_rate'],
                epochs=epochs,
                optimizer_name=opt['name'],
                init_method=init_method,
                gradient_method=grad_method,
                use_jax=cfg['acceleration']['use_jax'],
                use_optax=cfg['acceleration']['use_optax'],
                warm_start=warm,
                solution_parser=lambda bitstring: onehot_to_tour(bitstring, n_cities),
                device_name=device_name,
                param_init_method=param_init_method,
                param_init_values=param_init_values
            )
            runtime = time.perf_counter() - t0
            
            # Convert the best bitstring to TSP tour
            best_tour = onehot_to_tour(best_bitstring, n_cities)
            
            # Calculate the actual TSP cost for this solution
            if best_tour and len(best_tour) > 0:
                tour_cost = evaluate_tsp_tour_cost(G, best_tour)
            else:
                tour_cost = float('inf')  # Invalid tour
            
            # Plot cost evolution
            run_info = {
                'run_id': run_id + 1,
                'num_runs': num_runs,
                'depth': depth,
                'mixer': mixer,
                'optimizer': opt['name'],
                'init_method': init_method
            }
            plot_file = plot_cost_evolution(cost_hist, plot_dir, "tsp", run_info, f"A={penalty}")

            # Create quantum state comparison plot
            state_plot_file = plot_quantum_state_comparison(
                quantum_states, var_index, plot_dir, "tsp", run_info, f"penalty={penalty}"
            )

            # Compute convergence point
            conv_epoch = compute_convergence(cost_hist)
            
            # Calculate best cost metrics
            best_cost = min(cost_hist)
            best_epoch = cost_hist.index(best_cost) + 1  # 1-indexed
            final_cost = cost_hist[-1]

            # Record metrics
            experiment_results.append({
                'experiment_id': experiment_id,
                'run_id': run_id + 1,
                'problem': 'tsp',
                'n_cities': n_cities,
                'depth': depth,
                'mixer': mixer,
                'init': init_method,
                'optimizer': opt['name'],
                'learning_rate': opt['learning_rate'],
                'gradient_method': grad_method,
                'param_init_method': param_init_method,
                'device': device_name,
                'use_jax': cfg['acceleration']['use_jax'],
                'use_optax': cfg['acceleration']['use_optax'],
                'penalty': penalty,
                'epochs': epochs,
                'param_init_values': param_init_values,
                'optimal_cost': optimal_cost,
                'optimal_tour': optimal_tour,
                'final_energy': round(float(energy), 3),  # Convert to Python float for JSON serialization
                'final_epoch_cost': round(float(final_cost), 3),  # Convert to Python float
                'best_cost': round(float(best_cost), 3),  # Convert to Python float
                'best_epoch': best_epoch,  # Epoch where best cost was found
                'runtime_s': round(runtime, 3),
                'convergence_epoch': conv_epoch,
                'cost_history': [round(float(x), 3) for x in cost_hist],  # Convert JAX arrays to Python floats
                'epoch_times': [round(float(x), 3) for x in epoch_times],  # Convert JAX arrays to Python floats
                'best_params': [[round(float(gamma), 3) for gamma in params[0]], 
                               [round(float(beta), 3) for beta in params[1]]],  # QAOA parameters as [gammas, betas]
                'best_bitstring': best_bitstring,  # Best bitstring from quantum state
                'best_tour': best_tour if best_tour else [],  # TSP tour
                'tour_cost': round(float(tour_cost), 3),  # Actual TSP tour cost
                'quantum_states': quantum_states,  # Quantum state probabilities at intervals
                'plot': str(plot_file)
            })

            print(f"Run {run_id+1} completed in {runtime:.3f}s - Best cost: {energy:.3f} (Final: {final_cost:.3f})")
            print(f"Best solution: Tour cost = {tour_cost:.3f}, Tour = {best_tour}")

        # Save experiment-specific results to individual JSON file
        experiment_file = log_dir / f"{experiment_id}.json"
        experiment_file.write_text(json.dumps(experiment_results, indent=2))
        print(f"Saved experiment {experiment_counter} results to {experiment_file}")
        
        # Add to overall results for summary
        all_results.extend(experiment_results)
        experiment_counter += 1

    # Save summary results to JSON
    summary_file = log_dir / "tsp_summary.json"
    summary_data = {
        'total_experiments': experiment_counter - 1,
        'total_runs': len(all_results),
        'problem_size': n_cities,
        'greedy_optimal_cost': optimal_cost
    }
    summary_file.write_text(json.dumps(summary_data, indent=2))
    
    # Print summary
    print("\nTSP BENCHMARK SUMMARY")
    print(f"Problem size: {n_cities} cities")
    print(f"Total experiments: {experiment_counter - 1}")
    print(f"Total runs: {len(all_results)}")
    print(f"Individual experiment files saved to: {log_dir}")
    best_qaoa_cost = min(r['final_energy'] for r in all_results)
    best_tour_cost = min(r['tour_cost'] for r in all_results if r['tour_cost'] != float('inf'))
    print(f"Best QAOA cost: {best_qaoa_cost:.3f}")
    print(f"Best tour cost: {best_tour_cost:.3f}")
    print(f"Greedy cost: {optimal_cost:.3f}")
    if optimal_cost > 0:
        gap = abs(best_tour_cost - optimal_cost) / optimal_cost * 100
        print(f"Approximation gap: {gap:.3f}%")
    print(f"Average runtime: {sum(r['runtime_s'] for r in all_results)/len(all_results):.3f}s")