"""
Base Sparse Time Series Dataset.

Handles:
  - Loading and normalizing time series data
  - Creating sparse observation patterns (natural + controlled masking)
  - Constructing (context, target) pairs for forecasting
  - Partitioning into federated clients
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class SparseTimeSeriesDataset(Dataset):
    """Dataset for sparse, irregularly sampled time series.

    Each sample contains:
      - timestamps: (N_k,) observation times within lookback window
      - values: (N_k, D) sensor readings
      - mask: (N_k, D) binary observation mask
      - targets: (H, D) future values to predict
    """

    def __init__(
        self,
        data,
        timestamps,
        mask=None,
        lookback=96,
        horizon=24,
        controlled_sparsity=0.0,
        seed=42,
    ):
        """
        Args:
            data: (T, D) numpy array of sensor readings
            timestamps: (T,) numpy array of timestamps
            mask: (T, D) numpy array of observation mask (None = all observed)
            lookback: Lookback window length L
            horizon: Forecast horizon H
            controlled_sparsity: Additional random masking rate [0, 1]
            seed: Random seed for controlled masking
        """
        self.lookback = lookback
        self.horizon = horizon
        self.n_features = data.shape[1]

        # Normalize data
        self.mean = np.nanmean(data, axis=0)
        self.std = np.nanstd(data, axis=0)
        self.std[self.std < 1e-6] = 1.0
        data_norm = (data - self.mean) / self.std

        if mask is None:
            mask = np.ones_like(data)

        # Apply controlled sparsity
        rng = np.random.RandomState(seed)
        if controlled_sparsity > 0:
            ctrl_mask = rng.binomial(1, 1 - controlled_sparsity, size=data.shape)
            mask = mask * ctrl_mask

        # Replace NaN with 0 (mask handles it)
        data_norm = np.nan_to_num(data_norm, nan=0.0)

        self.data = data_norm.astype(np.float32)
        self.timestamps = timestamps.astype(np.float32)
        self.mask = mask.astype(np.float32)

        # Create valid sample indices
        self.indices = []
        T = len(data)
        for i in range(lookback, T - horizon):
            self.indices.append(i)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        t = self.indices[idx]
        lb = t - self.lookback

        # Use from_numpy to avoid dtype inference issues
        return {
            'timestamps': torch.from_numpy(self.timestamps[lb:t].astype(np.float32)),
            'values': torch.from_numpy(self.data[lb:t].astype(np.float32)),
            'mask': torch.from_numpy(self.mask[lb:t].astype(np.float32)),
            'targets': torch.from_numpy(self.data[t:t + self.horizon].astype(np.float32)),
        }

    @property
    def sparsity(self):
        """Mean sparsity level (fraction missing)."""
        return 1.0 - self.mask.mean()

    @property
    def temporal_coverage(self):
        """Temporal coverage ratio."""
        obs_mask = self.mask.sum(axis=1) > 0  # any channel observed
        n_bins = 100
        bins = np.linspace(0, len(self.timestamps) - 1, n_bins + 1).astype(int)
        covered = 0
        for i in range(n_bins):
            if obs_mask[bins[i]:bins[i+1]].any():
                covered += 1
        return covered / n_bins


def partition_data(data, timestamps, mask, n_clients, partition='iid',
                   seed=42):
    """Partition time series data into federated clients.

    Args:
        data: (T, D) full dataset
        timestamps: (T,) timestamps
        mask: (T, D) observation mask
        n_clients: Number of clients K
        partition: 'iid' or 'non-iid'
        seed: Random seed

    Returns:
        list of (data_k, timestamps_k, mask_k) tuples
    """
    rng = np.random.RandomState(seed)
    T = len(data)

    if partition == 'iid':
        # Random temporal partition
        chunk_size = T // n_clients
        indices = rng.permutation(T)
        clients = []
        for k in range(n_clients):
            start = k * chunk_size
            end = start + chunk_size if k < n_clients - 1 else T
            idx = np.sort(indices[start:end])
            clients.append((data[idx], timestamps[idx], mask[idx]))
    else:
        # Non-IID: temporal segments with overlap
        segment_size = T // n_clients
        overlap = segment_size // 4
        clients = []
        for k in range(n_clients):
            start = max(0, k * segment_size - overlap)
            end = min(T, (k + 1) * segment_size + overlap)
            clients.append((data[start:end], timestamps[start:end],
                           mask[start:end]))

    return clients


def create_federated_loaders(
    data, timestamps, mask, n_clients,
    lookback=96, horizon=24, controlled_sparsity=0.3,
    batch_size=64, partition='non-iid',
    train_ratio=0.7, cal_ratio=0.1, seed=42,
):
    """Create train/cal/test data loaders for all clients.

    Args:
        data: (T, D) full dataset
        timestamps: (T,) timestamps
        mask: (T, D) observation mask
        n_clients: Number of clients
        lookback: Lookback window
        horizon: Forecast horizon
        controlled_sparsity: Additional masking rate
        batch_size: Batch size
        partition: 'iid' or 'non-iid'
        train_ratio: Fraction for training
        cal_ratio: Fraction for calibration
        seed: Random seed

    Returns:
        train_loaders: dict {client_id: DataLoader}
        cal_loaders: dict {client_id: DataLoader}
        test_loader: Single test DataLoader (shared)
    """
    client_data = partition_data(data, timestamps, mask, n_clients,
                                  partition, seed)

    train_loaders = {}
    cal_loaders = {}

    for k, (d_k, t_k, m_k) in enumerate(client_data):
        T = len(d_k)
        train_end = int(T * train_ratio)
        cal_end = int(T * (train_ratio + cal_ratio))

        # Add varying controlled sparsity per client (heterogeneous)
        rng = np.random.RandomState(seed + k)
        client_sparsity = controlled_sparsity * (0.5 + rng.random())
        client_sparsity = min(client_sparsity, 0.8)

        train_ds = SparseTimeSeriesDataset(
            d_k[:train_end], t_k[:train_end], m_k[:train_end],
            lookback=lookback, horizon=horizon,
            controlled_sparsity=client_sparsity, seed=seed + k,
        )
        cal_ds = SparseTimeSeriesDataset(
            d_k[train_end:cal_end], t_k[train_end:cal_end],
            m_k[train_end:cal_end],
            lookback=lookback, horizon=horizon,
            controlled_sparsity=client_sparsity, seed=seed + k + 1000,
        )

        train_loaders[k] = DataLoader(train_ds, batch_size=batch_size,
                                       shuffle=True, drop_last=True)
        cal_loaders[k] = DataLoader(cal_ds, batch_size=batch_size,
                                     shuffle=False)

    # Test set from last 20% of full data
    test_start = int(len(data) * (train_ratio + cal_ratio))
    test_ds = SparseTimeSeriesDataset(
        data[test_start:], timestamps[test_start:], mask[test_start:],
        lookback=lookback, horizon=horizon,
        controlled_sparsity=controlled_sparsity, seed=seed + 9999,
    )
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_loaders, cal_loaders, test_loader
