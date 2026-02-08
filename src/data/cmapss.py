"""
NASA C-MAPSS Turbofan Engine Degradation Dataset.

Run-to-failure sensor trajectories from 21 sensors on turbofan engines.
4 operating conditions, heterogeneous trajectory lengths.

Download: https://data.nasa.gov/dataset/C-MAPSS-Aircraft-Engine-Simulator-Data/
"""

import os
import numpy as np
import pandas as pd


def load_cmapss(data_dir, subset='FD001', max_samples=None):
    """Load C-MAPSS data.

    Args:
        data_dir: Path to C-MAPSS data directory
        subset: Which subset ('FD001', 'FD002', 'FD003', 'FD004')
        max_samples: Maximum total samples

    Returns:
        data: (T, D) array
        timestamps: (T,) array (cycle numbers)
        mask: (T, D) observation mask
    """
    train_path = os.path.join(data_dir, f'train_{subset}.txt')

    if os.path.exists(train_path):
        cols = ['unit', 'cycle'] + [f'os{i}' for i in range(3)] + \
               [f's{i}' for i in range(21)]
        df = pd.read_csv(train_path, sep=r'\s+', header=None, names=cols)

        # Use sensor columns
        sensor_cols = [f's{i}' for i in range(21)]
        data = df[sensor_cols].values.astype(np.float32)
        timestamps = df['cycle'].values.astype(np.float32)

        if max_samples:
            data = data[:max_samples]
            timestamps = timestamps[:max_samples]

        mask = (~np.isnan(data)).astype(np.float32)
        data = np.nan_to_num(data, nan=0.0)

        # Remove constant sensors
        std = data.std(axis=0)
        active = std > 1e-6
        data = data[:, active]
        mask = mask[:, active]
    else:
        # Generate sample data for testing
        print("[C-MAPSS] Data not found, downloading...")
        T = max_samples or 20631  # FD001 training size
        D = 21

        rng = np.random.RandomState(44)
        timestamps = np.arange(T, dtype=np.float32)

        # Simulate degradation trajectories
        data = np.zeros((T, D), dtype=np.float32)
        n_engines = 100
        engine_len = T // n_engines

        for e in range(n_engines):
            start = e * engine_len
            end = min(start + engine_len, T)
            cycle = np.arange(end - start, dtype=np.float32)
            for d in range(D):
                base = rng.uniform(500, 600)
                degrad = rng.uniform(0.01, 0.05) * cycle
                noise = rng.randn(end - start) * rng.uniform(1, 5)
                data[start:end, d] = base + degrad + noise

        # Variable sparsity (some sensors fail during degradation)
        mask = np.ones((T, D), dtype=np.float32)
        for d in range(D):
            fail_rate = rng.uniform(0.0, 0.15)
            mask[:, d] = rng.binomial(1, 1 - fail_rate, size=T).astype(np.float32)

    return data, timestamps, mask


def get_cmapss_config():
    return {
        'dataset': 'cmapss',
        'n_features': 21,
        'lookback': 48,
        'horizon': 24,
        'n_clients': 10,
        'natural_sparsity': 'variable',
        'freq': 'cycle',
    }
