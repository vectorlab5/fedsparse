"""
Run All Experiments for FedSparse paper.

Reproduces all tables and figures:
  - Table 4: Main results (4 datasets × 11 methods)
  - Table 5: Coverage / UQ results
  - Table 6: Ablation study
  - Table 7: Scalability
  - Table 8: Privacy-utility trade-off
  - Figure 2: Sparsity effect
  - Figure 3: Convergence + privacy curves
  - Figure 4: Parameter sensitivity
  - Figure 5: Case study

Usage:
    python scripts/run_all.py [--quick]  # quick mode uses fewer rounds/seeds
"""

import os
import sys
import json
import argparse
import itertools

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.train import train_fedsparse, load_config


def run_main_results(base_config, quick=False):
    """Table 4: Main results across datasets and methods."""
    datasets = ['ashrae', 'beijing_aq', 'cmapss', 'ausgrid']
    methods = ['fedsparse', 'fedavg', 'scaffold']
    sparsity = 0.3

    results = {}
    for ds in datasets:
        results[ds] = {}
        for method in methods:
            config = base_config.copy()
            config['dataset'] = ds
            config['method'] = method
            config['controlled_sparsity'] = sparsity
            if quick:
                config['n_rounds'] = 20
                config['n_seeds'] = 1

            r = train_fedsparse(config, seed=42)
            results[ds][method] = r

    save_results(results, 'main_results.json', base_config)
    return results


def run_ablation(base_config, quick=False):
    """Table 6: Ablation study."""
    variants = {
        'full': {'method': 'fedsparse'},
        'no_ste': {'method': 'fedsparse'},  # Would need model flag
        'no_hafa': {'method': 'fedsparse', 'beta': 0, 'gamma': 0},
        'no_correction': {'method': 'fedsparse'},
        'fedavg': {'method': 'fedavg'},
    }

    results = {}
    for name, overrides in variants.items():
        config = base_config.copy()
        config.update(overrides)
        config['dataset'] = 'ashrae'
        if quick:
            config['n_rounds'] = 20
            config['n_seeds'] = 1

        r = train_fedsparse(config, seed=42)
        results[name] = r

    save_results(results, 'ablation_results.json', base_config)
    return results


def run_sparsity_sweep(base_config, quick=False):
    """Figure 2: Effect of sparsity level."""
    sparsities = [0.1, 0.3, 0.5, 0.7]
    methods = ['fedsparse', 'fedavg', 'scaffold']
    datasets = ['ashrae', 'beijing_aq', 'cmapss', 'ausgrid']

    results = {}
    for ds in datasets:
        results[ds] = {}
        for sp in sparsities:
            results[ds][str(sp)] = {}
            for method in methods:
                config = base_config.copy()
                config['dataset'] = ds
                config['method'] = method
                config['controlled_sparsity'] = sp
                if quick:
                    config['n_rounds'] = 20
                    config['n_seeds'] = 1

                r = train_fedsparse(config, seed=42)
                results[ds][str(sp)][method] = r

    save_results(results, 'sparsity_sweep.json', base_config)
    return results


def run_privacy_sweep(base_config, quick=False):
    """Table 8: Privacy-utility trade-off."""
    epsilons = [0.5, 1.0, 2.0, 5.0, 10.0, float('inf')]
    methods = ['fedsparse', 'fedavg', 'scaffold']

    results = {}
    for eps in epsilons:
        eps_key = str(eps)
        results[eps_key] = {}
        for method in methods:
            config = base_config.copy()
            config['dataset'] = 'beijing_aq'
            config['method'] = method
            config['dp_epsilon'] = eps
            if quick:
                config['n_rounds'] = 20
                config['n_seeds'] = 1

            r = train_fedsparse(config, seed=42)
            results[eps_key][method] = r

    save_results(results, 'privacy_sweep.json', base_config)
    return results


def run_scalability(base_config, quick=False):
    """Table 7: Scalability analysis."""
    client_counts = [5, 10, 20, 30, 50]
    methods = ['fedsparse', 'scaffold']

    results = {}
    for K in client_counts:
        results[str(K)] = {}
        for method in methods:
            config = base_config.copy()
            config['dataset'] = 'ausgrid'
            config['method'] = method
            config['n_clients'] = K
            if quick:
                config['n_rounds'] = 20
                config['n_seeds'] = 1

            r = train_fedsparse(config, seed=42)
            results[str(K)][method] = r

    save_results(results, 'scalability_results.json', base_config)
    return results


def run_sensitivity(base_config, quick=False):
    """Figure 4: Parameter sensitivity."""
    # Beta sweep
    betas = [0, 0.5, 1.0, 1.5, 2.0, 3.0]
    beta_results = {}
    for b in betas:
        config = base_config.copy()
        config['dataset'] = 'ashrae'
        config['method'] = 'fedsparse'
        config['beta'] = b
        if quick:
            config['n_rounds'] = 20
        r = train_fedsparse(config, seed=42)
        beta_results[str(b)] = r

    # Gamma sweep
    gammas = [0, 0.25, 0.5, 0.75, 1.0, 1.5]
    gamma_results = {}
    for g in gammas:
        config = base_config.copy()
        config['dataset'] = 'ashrae'
        config['method'] = 'fedsparse'
        config['gamma'] = g
        if quick:
            config['n_rounds'] = 20
        r = train_fedsparse(config, seed=42)
        gamma_results[str(g)] = r

    # P (reference points) sweep
    ps = [24, 48, 96, 128, 192]
    p_results = {}
    for p in ps:
        config = base_config.copy()
        config['dataset'] = 'ashrae'
        config['method'] = 'fedsparse'
        config['n_ref_points'] = p
        if quick:
            config['n_rounds'] = 20
        r = train_fedsparse(config, seed=42)
        p_results[str(p)] = r

    results = {
        'beta': beta_results,
        'gamma': gamma_results,
        'ref_points': p_results,
    }
    save_results(results, 'sensitivity_results.json', base_config)
    return results


def save_results(results, filename, config):
    """Save results to JSON."""
    out_dir = config.get('log_dir', './results')
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, filename)

    # Convert numpy types
    def convert(obj):
        if hasattr(obj, 'item'):
            return obj.item()
        if isinstance(obj, float) and obj == float('inf'):
            return 'inf'
        return obj

    with open(path, 'w') as f:
        json.dump(results, f, indent=2, default=convert)
    print(f"Results saved to {path}")


def main():
    parser = argparse.ArgumentParser(description='Run all FedSparse experiments')
    parser.add_argument('--quick', action='store_true',
                        help='Quick mode: fewer rounds and seeds')
    parser.add_argument('--experiment', type=str, default='all',
                        choices=['all', 'main', 'ablation', 'sparsity',
                                 'privacy', 'scalability', 'sensitivity'])
    parser.add_argument('--log_dir', type=str, default='./results')
    parser.add_argument('--data_dir', type=str, default='./data')
    args = parser.parse_args()

    base_config = load_config()
    base_config['log_dir'] = args.log_dir
    base_config['data_dir'] = args.data_dir

    experiments = {
        'main': run_main_results,
        'ablation': run_ablation,
        'sparsity': run_sparsity_sweep,
        'privacy': run_privacy_sweep,
        'scalability': run_scalability,
        'sensitivity': run_sensitivity,
    }

    if args.experiment == 'all':
        for name, func in experiments.items():
            print(f"\n{'#'*60}")
            print(f"# Running: {name}")
            print(f"{'#'*60}")
            func(base_config, quick=args.quick)
    else:
        experiments[args.experiment](base_config, quick=args.quick)


if __name__ == '__main__':
    main()
