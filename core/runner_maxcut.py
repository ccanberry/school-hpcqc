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

def run_maxcut_from_config(config_path: str):
    # Import MaxCut-specific modules
    from benchmarks.maxcut.maxcut import (
        create_random_maxcut_graph,
        build_maxcut_qubo,
        qubo_to_ising_hamiltonian,
        standard_mixer,
        bitstring_to_partition,
        find_greedy_maxcut_solution,
        evaluate_maxcut_value,
    )
    from core.qaoa import run_qaoa

    # Load and validate config
    cfg = load_config(config_path)
    
    # Prepare output directories
    log_dir  = ensure_dir(cfg['output']['log_dir'])
    plot_dir = ensure_dir(cfg['output']['plot_dir'])

    # Extract parameters from config
    n_nodes    = cfg['problem']['num_nodes']
    edge_prob  = cfg['problem'].get('edge_probability', 0.5)
    min_weight = cfg['problem'].get('min_weight', 1)
    max_weight = cfg['problem'].get('max_weight', 10)
    seed       = cfg['problem'].get('seed')
    depths     = cfg['qaoa']['depths']
    mixers     = cfg['qaoa']['mixers']
    inits      = cfg['qaoa']['initial_params']
    optimizers = cfg['optimizers']
    epochs     = cfg.get('experiment', {}).get('epochs', cfg.get('epochs', 100))
    grad_methods  = cfg['gradient_method']
    num_runs   = cfg['experiment'].get('num_runs', 1)
    param_init_methods = cfg['qaoa'].get('param_initialization', ['random'])
    param_init_values = cfg['qaoa'].get('param_values', None)

    
    # Device configuration
    device_name = cfg.get('device', 'auto')  # auto, lightning.gpu, lightning.qubit, default.qubit

    # Create the graph
    print("MAXCUT PROBLEM SETUP")
    _, G = create_random_maxcut_graph(
        n_nodes, 
        edge_prob=edge_prob, 
        seed=seed,
        min_weight=min_weight,
        max_weight=max_weight
    )
    
    node_list = list(G.nodes())
    print(f"Graph: {n_nodes} nodes, {len(G.edges())} edges")
    
    # Generate optimal solution using greedy method
    num_trials = cfg['qaoa'].get('greedy_num_trials', 10)
    optimal_bitstring, optimal_cost = find_greedy_maxcut_solution(G, num_trials)
    optimal_partition = bitstring_to_partition(optimal_bitstring, node_list)
    print(f"Greedy solution cost: {optimal_cost:.3f}, trials: {num_trials}")
    
    print("\nSTARTING QAOA OPTIMIZATION")

    def compute_convergence(history):
        final = history[-1]
        thresh = final * 1.01
        for i, c in enumerate(history):
            if c <= thresh:
                return i
        return len(history) - 1

    all_results = []
    experiment_counter = 1

    # Sweep over all parameter combinations
    for depth, mixer, init_method, opt, grad_method, param_init_method in itertools.product(
        depths, mixers, inits, optimizers, grad_methods, param_init_methods
    ):
        # Create experiment-specific results list
        experiment_results = []
        
        # Create experiment identifier
        experiment_id = f"exp{experiment_counter:03d}_d{depth}_m{mixer}_i{init_method}_o{opt['name']}_g{grad_method}_p{param_init_method}"
        
        for run_id in range(num_runs):
            print(f"Experiment {experiment_counter} - Run {run_id+1}/{num_runs}: p={depth}, mixer={mixer}, optimizer={opt['name']}, init={init_method}, grad={grad_method}, device={device_name}, param_init={param_init_method}")
            
            # Build MaxCut problem instance
            Q, _, var_index, constant_offset = build_maxcut_qubo(G)
            cost_H = qubo_to_ising_hamiltonian(Q, var_index, constant_offset)
            
            # Select mixer Hamiltonian
            if mixer.lower() == "standard":
                mixer_H = standard_mixer(len(var_index))
            else:
                raise ValueError(f"MaxCut only supports 'standard' mixer, got: {mixer}")

            # Use warm start only if init_method is "warm_start"
            warm = None
            if init_method.lower() == "warm_start":
                warm = [int(b) for b in optimal_bitstring]

            # Execute QAOA (all printing happens inside run_qaoa)
            t0 = time.perf_counter()
            best_params, energy, cost_hist, epoch_times, best_bitstring, quantum_states = run_qaoa(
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
                solution_parser=lambda bitstring: bitstring_to_partition(bitstring, node_list),
                device_name=device_name,
                param_init_method=param_init_method,
                param_init_values=param_init_values
            )
            runtime = time.perf_counter() - t0

            # Convert the best bitstring to MaxCut partition
            best_partition = bitstring_to_partition(best_bitstring, node_list)
            
            # Calculate the actual MaxCut value for this solution
            cut_value = evaluate_maxcut_value(G, best_partition)

            # Plot cost evolution
            run_info = {
                'run_id': run_id + 1,
                'num_runs': num_runs,
                'depth': depth,
                'mixer': mixer,
                'optimizer': opt['name'],
                'init_method': init_method
            }
            plot_file = plot_cost_evolution(cost_hist, plot_dir, "maxcut", run_info)

            # Create quantum state comparison plot
            state_plot_file = plot_quantum_state_comparison(
                quantum_states, var_index, plot_dir, "maxcut", run_info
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
                'problem': 'maxcut',
                'n_nodes': n_nodes,
                'edge_probability': edge_prob,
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
                'epochs': epochs,
                'param_init_values': param_init_values,
                'optimal_cost': optimal_cost,
                'optimal_bitstring': optimal_bitstring,
                'optimal_partition': optimal_partition,                
                'final_energy': round(float(energy), 3),  # Convert to Python float for JSON serialization
                'final_epoch_cost': round(float(final_cost), 3),  # Convert to Python float
                'best_cost': round(float(best_cost), 3),  # Convert to Python float
                'best_epoch': best_epoch,  # Epoch where best cost was found
                'runtime_s': round(runtime, 3),
                'convergence_epoch': conv_epoch,
                'cost_history': [round(float(x), 3) for x in cost_hist],  # Convert JAX arrays to Python floats
                'epoch_times': [round(float(x), 3) for x in epoch_times],  # Convert JAX arrays to Python floats
                'best_params': [[round(float(gamma), 3) for gamma in best_params[0]], 
                               [round(float(beta), 3) for beta in best_params[1]]],  # QAOA parameters as [gammas, betas]
                'best_bitstring': best_bitstring,  # Best bitstring from quantum state
                'best_partition': [list(best_partition[0]), list(best_partition[1])],  # MaxCut partition
                'cut_value': round(float(cut_value), 3),  # Actual MaxCut value
                'quantum_states': quantum_states,  # Quantum state probabilities at intervals
                'plot': str(plot_file)
            })

            print(f"Run {run_id+1} completed in {runtime:.3f}s - Best cost: {energy:.3f} (Final: {final_cost:.3f})")
            print(f"Best solution: Cut value = {cut_value:.3f}, Partition = {best_partition}")

        # Save experiment-specific results to individual JSON file
        experiment_file = log_dir / f"{experiment_id}.json"
        experiment_file.write_text(json.dumps(experiment_results, indent=2))
        print(f"Saved experiment {experiment_counter} results to {experiment_file}")
        
        # Add to overall results for summary
        all_results.extend(experiment_results)
        experiment_counter += 1

    # Save summary results to JSON
    summary_file = log_dir / "maxcut_summary.json"
    summary_data = {
            'total_experiments': experiment_counter - 1,
            'total_runs': len(all_results),
            'problem_size': n_nodes,
            'greedy_optimal_cost': optimal_cost
    }
    summary_file.write_text(json.dumps(summary_data, indent=2))
    
    # Print summary
    print("\nMAXCUT BENCHMARK SUMMARY")
    print(f"Problem size: {n_nodes} nodes")
    print(f"Total experiments: {experiment_counter - 1}")
    print(f"Total runs: {len(all_results)}")
    print(f"Individual experiment files saved to: {log_dir}")
    best_qaoa_cost = min(r['final_energy'] for r in all_results)
    best_cut_value = max(r['cut_value'] for r in all_results)
    print(f"Best QAOA cost: {best_qaoa_cost:.3f}")
    print(f"Best cut value: {best_cut_value:.3f}")
    print(f"Greedy cost: {optimal_cost:.3f}")
    if optimal_cost > 0:
        gap = abs(best_qaoa_cost - optimal_cost) / optimal_cost * 100
        print(f"Approximation gap: {gap:.3f}%")
    print(f"Average runtime: {sum(r['runtime_s'] for r in all_results)/len(all_results):.3f}s")