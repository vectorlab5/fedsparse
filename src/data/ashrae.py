"""
ASHRAE Great Energy Predictor Dataset.

Hourly energy consumption from commercial buildings.
Natural sparsity ~18% from meter failures and maintenance gaps.

Download: https://www.kaggle.com/c/ashrae-energy-prediction
"""

import os
import numpy as np
import pandas as pd


def load_ashrae(data_dir, n_buildings=100, max_samples=None):
    """Load ASHRAE building energy data.

    Args:
        data_dir: Path to ASHRAE data directory
        n_buildings: Number of buildings to include
        max_samples: Maximum samples per building (None = all)

    Returns:
        data: (T, D) array (D = n_buildings as channels)
        timestamps: (T,) array of hours since start
        mask: (T, D) observation mask
    """
    train_path = os.path.join(data_dir, 'train.csv')

    if os.path.exists(train_path):
        df = pd.read_csv(train_path)
        df['timestamp'] = pd.to_datetime(df['timestamp'])

        # Select top-N buildings by data availability
        bld_counts = df.groupby('building_id').size().nlargest(n_buildings)
        selected = bld_counts.index.tolist()

        # Pivot to wide format
        df_sel = df[df['building_id'].isin(selected)]
        pivot = df_sel.pivot_table(
            index='timestamp', columns='building_id',
            values='meter_reading', aggfunc='mean'
        )

        if max_samples:
            pivot = pivot.iloc[:max_samples]

        data = pivot.values.astype(np.float32)
        mask = (~np.isnan(data)).astype(np.float32)
        data = np.nan_to_num(data, nan=0.0)

        # Convert timestamps to hours since start
        ts = (pivot.index - pivot.index[0]).total_seconds().values / 3600
        timestamps = ts.astype(np.float32)
    else:
        # Generate synthetic data matching ASHRAE characteristics
        print("[ASHRAE] Data not found, generating synthetic proxy...")
        T = max_samples or 17520  # 2 years hourly
        D = min(n_buildings, 4)  # Use 4 virtual sensors

        rng = np.random.RandomState(42)
        timestamps = np.arange(T, dtype=np.float32)

        # Simulate building energy with daily/weekly patterns
        data = np.zeros((T, D), dtype=np.float32)
        for d in range(D):
            daily = 50 * np.sin(2 * np.pi * timestamps / 24 + rng.uniform(0, 2*np.pi))
            weekly = 20 * np.sin(2 * np.pi * timestamps / 168 + rng.uniform(0, 2*np.pi))
            trend = 0.01 * timestamps
            noise = rng.randn(T) * 10
            data[:, d] = 200 + daily + weekly + trend + noise + d * 30

        # Natural sparsity ~18%
        mask = rng.binomial(1, 0.82, size=(T, D)).astype(np.float32)

    return data, timestamps, mask


def get_ashrae_config():
    """Default config for ASHRAE experiments."""
    return {
        'dataset': 'ashrae',
        'n_features': 4,
        'lookback': 96,
        'horizon': 24,
        'n_clients': 20,
        'natural_sparsity': 0.18,
        'freq': '1h',
    }
