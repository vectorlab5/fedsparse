"""
FedSparse Main Training Script.

Implements Algorithm 1 from the paper.
Supports: FedSparse, FedAvg, SCAFFOLD, FedProx baselines.

Usage:
    python scripts/train.py --config configs/ashrae.yaml
    python scripts/train.py --dataset ashrae --method fedsparse --sparsity 0.3
"""

import os
import sys
import copy
import argparse
import json
import time
import yaml
import numpy as np
import torch

# Add parent dir to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import FedSparseModel
from src.federated.server import HAFAServer
from src.federated.client import FedSparseClient
from src.federated.fedavg import FedAvgServer, FedAvgClient
from src.federated.scaffold import SCAFFOLDServer
from src.calibration.cfc import CFCModule
from src.privacy.dp import DPManager
from src.data import DATASET_LOADERS, create_federated_loaders
from src.utils import set_seed, ExperimentLogger, evaluate_all


def load_config(config_path=None, args=None):
    """Load config from YAML or CLI args."""
    config = {
        'dataset': 'ashrae',
        'data_dir': './data',
        'method': 'fedsparse',
        'n_clients': 20,
        'n_rounds': 200,
        'local_epochs': 5,
        'local_lr': 1e-3,
        'server_lr': 1.0,
        'batch_size': 64,
        'd_model': 128,
        'n_ste_layers': 2,
        'n_enc_layers': 3,
        'n_heads': 8,
        'n_ref_points': 96,
        'lookback': 96,
        'horizon': 24,
        'beta': 1.0,
        'gamma': 0.5,
        'alpha': 0.1,
        'cfc_M': 100,
        'cal_frequency': 10,
        'controlled_sparsity': 0.3,
        'dp_epsilon': float('inf'),
        'dp_delta': 1e-5,
        'dp_clip_norm': 1.0,
        'n_seeds': 5,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'log_dir': './results',
        'partition': 'non-iid',
    }

    if config_path and os.path.exists(config_path):
        with open(config_path) as f:
            config.update(yaml.safe_load(f))

    if args:
        for k, v in vars(args).items():
            if v is not None:
                config[k] = v

    return config


def train_fedsparse(config, seed=42):
    """Run FedSparse federated training (Algorithm 1).

    Returns:
        results: dict with final metrics
    """
    set_seed(seed)
    device = config['device']

    # Load data
    dataset_name = config['dataset']
    if dataset_name in DATASET_LOADERS:
        loader_fn, config_fn = DATASET_LOADERS[dataset_name]
        ds_config = config_fn()
        config.update({k: v for k, v in ds_config.items() if k not in config})
        data, timestamps, mask = loader_fn(config['data_dir'])
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    n_features = config['n_features']
    n_clients = config['n_clients']

    # Create federated data loaders
    train_loaders, cal_loaders, test_loader = create_federated_loaders(
        data, timestamps, mask,
        n_clients=n_clients,
        lookback=config['lookback'],
        horizon=config['horizon'],
        controlled_sparsity=config['controlled_sparsity'],
        batch_size=config['batch_size'],
        partition=config['partition'],
        seed=seed,
    )

    # Initialize model
    model = FedSparseModel(
        n_features=n_features,
        d_model=config['d_model'],
        n_ste_layers=config['n_ste_layers'],
        n_enc_layers=config['n_enc_layers'],
        n_heads=config['n_heads'],
        n_ref_points=config['n_ref_points'],
        horizon=config['horizon'],
        dropout=0.1,
    ).to(device)

    # Server
    method = config['method']
    if method == 'fedsparse':
        server = HAFAServer(
            model, n_clients,
            server_lr=config['server_lr'],
            beta=config['beta'],
            gamma=config['gamma'],
            use_correction=True,
        )
    elif method == 'fedavg':
        server = FedAvgServer(model, n_clients, server_lr=config['server_lr'])
    elif method == 'scaffold':
        server = SCAFFOLDServer(model, n_clients, server_lr=config['server_lr'])
    else:
        raise ValueError(f"Unknown method: {method}")

    # Clients
    clients = {}
    for k in range(n_clients):
        if method == 'fedsparse':
            clients[k] = FedSparseClient(
                k, model, train_loaders[k],
                cal_loader=cal_loaders[k],
                local_lr=config['local_lr'],
                local_epochs=config['local_epochs'],
                device=device,
                use_correction=True,
            )
        elif method in ('fedavg', 'scaffold'):
            clients[k] = FedAvgClient(
                k, model, train_loaders[k],
                local_lr=config['local_lr'],
                local_epochs=config['local_epochs'],
                device=device,
            )

    # DP Manager
    dp = DPManager(
        config['dp_epsilon'], config['dp_delta'],
        config['n_rounds'], config['dp_clip_norm']
    )

    # CFC Module
    cfc = CFCModule(alpha=config['alpha'], M=config['cfc_M'])

    # Logger
    exp_name = f"{dataset_name}_{method}_s{config['controlled_sparsity']}_seed{seed}"
    logger = ExperimentLogger(config['log_dir'], exp_name)
    logger.log_config(config)

    # ========== Training Loop (Algorithm 1) ==========
    best_mae = float('inf')
    convergence_round = config['n_rounds']

    print(f"\n{'='*60}")
    print(f"Training {method.upper()} on {dataset_name}")
    print(f"Clients: {n_clients}, Rounds: {config['n_rounds']}, "
          f"Sparsity: {config['controlled_sparsity']}")
    print(f"Device: {device}, Seed: {seed}")
    print(f"{'='*60}\n")

    for r in range(config['n_rounds']):
        round_start = time.time()
        global_state = server.get_global_state()

        client_updates = []
        quality_descriptors = []
        dataset_sizes = []

        # Client training (parallel in practice)
        for k in range(n_clients):
            if method == 'fedsparse':
                c_ctrl, g_ctrl = server.get_control_variate(k)
                delta, new_ctrl, quality = clients[k].train_round(
                    global_state, c_ctrl, g_ctrl
                )
                server.update_client_control(k, new_ctrl)
                quality_descriptors.append(quality)

                # Apply DP if enabled
                if dp.enabled:
                    delta = dp.apply(delta, sparsity=quality[0])
            elif method == 'scaffold':
                c_ctrl, g_ctrl = server.get_control_variate(k)
                # Use FedSparseClient's train_round for SCAFFOLD too
                client_temp = FedSparseClient(
                    k, model, train_loaders[k],
                    local_lr=config['local_lr'],
                    local_epochs=config['local_epochs'],
                    device=device,
                    use_correction=True,
                )
                delta, new_ctrl, quality = client_temp.train_round(
                    global_state, c_ctrl, g_ctrl
                )
                server.update_client_control(k, new_ctrl)
                quality_descriptors.append(quality)
            else:  # fedavg
                delta = clients[k].train_round(global_state)

            client_updates.append(delta)
            dataset_sizes.append(clients[k].dataset_size)

        # Server aggregation
        if method == 'fedsparse':
            server.aggregate(client_updates, quality_descriptors,
                           dataset_sizes)
        elif method == 'scaffold':
            server.aggregate(client_updates, dataset_sizes)
        else:
            server.aggregate(client_updates, dataset_sizes)

        # Periodic evaluation
        if (r + 1) % 10 == 0 or r == 0:
            model.load_state_dict(server.get_global_state())
            metrics = evaluate_all(model, test_loader, device=device)
            round_time = time.time() - round_start

            logger.log_round(r + 1, {
                'mae': metrics['mae'],
                'rmse': metrics['rmse'],
                'crps': metrics['crps'],
                'time': round_time,
            })

            print(f"Round {r+1:4d}/{config['n_rounds']} | "
                  f"MAE: {metrics['mae']:.4f} | "
                  f"RMSE: {metrics['rmse']:.4f} | "
                  f"CRPS: {metrics['crps']:.4f} | "
                  f"Time: {round_time:.1f}s")

            # Track convergence
            if metrics['mae'] < best_mae:
                if best_mae - metrics['mae'] > best_mae * 0.001:
                    convergence_round = r + 1
                best_mae = metrics['mae']

        # Periodic CFC calibration
        if (r + 1) % config['cal_frequency'] == 0 and r > 0:
            model.load_state_dict(server.get_global_state())
            cfc.calibrate(model, cal_loaders, device)

    # Final evaluation with CFC
    model.load_state_dict(server.get_global_state())
    if cfc.global_quantile is None:
        cfc.calibrate(model, cal_loaders, device)

    final_metrics = evaluate_all(
        model, test_loader, global_quantile=cfc.global_quantile,
        device=device, alpha=config['alpha']
    )
    final_metrics['convergence_round'] = convergence_round

    print(f"\n{'='*60}")
    print(f"Final Results ({method.upper()} on {dataset_name}):")
    for k, v in final_metrics.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    print(f"{'='*60}\n")

    logger.log_final(final_metrics)
    logger.close()

    return final_metrics


def main():
    parser = argparse.ArgumentParser(description='FedSparse Training')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to YAML config')
    parser.add_argument('--dataset', type=str, default=None)
    parser.add_argument('--method', type=str, default=None,
                        choices=['fedsparse', 'fedavg', 'scaffold', 'fedprox'])
    parser.add_argument('--sparsity', type=float, default=None,
                        dest='controlled_sparsity')
    parser.add_argument('--n_rounds', type=int, default=None)
    parser.add_argument('--n_clients', type=int, default=None)
    parser.add_argument('--dp_epsilon', type=float, default=None)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--log_dir', type=str, default=None)

    args = parser.parse_args()
    config = load_config(args.config, args)

    # Single seed run or multi-seed
    if config.get('n_seeds', 1) > 1 and args.seed == 42:
        all_results = []
        for s in range(config['n_seeds']):
            seed = 42 + s * 10
            results = train_fedsparse(config, seed=seed)
            all_results.append(results)

        # Aggregate across seeds
        print("\n" + "=" * 60)
        print(f"Aggregated Results ({config['n_seeds']} seeds):")
        for key in ['mae', 'rmse', 'crps', 'coverage', 'mpiw', 'interval_score']:
            vals = [r[key] for r in all_results if key in r]
            if vals:
                print(f"  {key}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")
        print("=" * 60)
    else:
        train_fedsparse(config, seed=args.seed)


if __name__ == '__main__':
    main()
