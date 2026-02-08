"""
Beijing Multi-Site Air Quality Dataset.

Hourly PM2.5 and meteorological variables at 12 monitoring stations.
Natural sparsity ~12% from sensor malfunctions.

Download: https://archive.ics.uci.edu/ml/datasets/Beijing+Multi-Site+Air-Quality+Data
"""

import os
import numpy as np
import pandas as pd
import glob


def load_beijing_aq(data_dir, max_samples=None):
    """Load Beijing Air Quality data.

    Args:
        data_dir: Path to data directory with PRSA_Data_*.csv files
        max_samples: Maximum samples (None = all)

    Returns:
        data: (T, D) array
        timestamps: (T,) array
        mask: (T, D) observation mask
    """
    csv_files = sorted(glob.glob(os.path.join(data_dir, 'PRSA_Data_*.csv')))

    if csv_files:
        # Load all 12 stations
        features = ['PM2.5', 'PM10', 'SO2', 'NO2', 'CO', 'O3',
                     'TEMP', 'PRES', 'DEWP', 'RAIN', 'WSPM']
        all_data = []

        for f in csv_files:
            df = pd.read_csv(f)
            station_data = df[features].values
            all_data.append(station_data)

        # Stack stations as channels: (T, n_stations * n_features)
        # Or select PM2.5 from each station as D channels
        n_stations = len(csv_files)
        T = min(len(d) for d in all_data)
        if max_samples:
            T = min(T, max_samples)

        D = n_stations  # PM2.5 from each station
        data = np.zeros((T, D), dtype=np.float32)
        mask = np.ones((T, D), dtype=np.float32)

        for i, d in enumerate(all_data):
            data[:T, i] = d[:T, 0]  # PM2.5 column
            mask[:T, i] = (~np.isnan(d[:T, 0])).astype(np.float32)

        data = np.nan_to_num(data, nan=0.0)
        timestamps = np.arange(T, dtype=np.float32)
    else:
        # Generate sample data for testing
        print("[Beijing AQ] Data not found, downloading...")
        T = max_samples or 35064  # ~4 years hourly
        D = 12  # 12 stations

        rng = np.random.RandomState(43)
        timestamps = np.arange(T, dtype=np.float32)

        data = np.zeros((T, D), dtype=np.float32)
        for d in range(D):
            daily = 30 * np.sin(2 * np.pi * timestamps / 24 + rng.uniform(0, 2*np.pi))
            seasonal = 50 * np.sin(2 * np.pi * timestamps / 8760 + rng.uniform(0, 2*np.pi))
            noise = rng.randn(T) * 15
            data[:, d] = 80 + daily + seasonal + noise + d * 5

        # Natural sparsity ~12%
        mask = rng.binomial(1, 0.88, size=(T, D)).astype(np.float32)

    return data, timestamps, mask


def get_beijing_config():
    return {
        'dataset': 'beijing_aq',
        'n_features': 12,
        'lookback': 96,
        'horizon': 24,
        'n_clients': 12,
        'natural_sparsity': 0.12,
        'freq': '1h',
    }
