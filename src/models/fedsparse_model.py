"""
FedSparse Model — combines STE + Forecaster.
"""

import torch
import torch.nn as nn
from .ste import STE
from .forecaster import Forecaster


class FedSparseModel(nn.Module):
    """Complete FedSparse model: STE encoder + Transformer forecaster.

    Args:
        n_features: Number of sensor channels D
        d_model: Embedding dimension
        n_ste_layers: Number of STE cross-attention layers
        n_enc_layers: Number of Transformer encoder layers
        n_heads: Number of attention heads
        n_ref_points: Number of reference timestamps P
        horizon: Forecast horizon H
        tau_min, tau_max: Frequency base range for positional encoding
        dropout: Dropout rate
    """

    def __init__(
        self,
        n_features,
        d_model=128,
        n_ste_layers=2,
        n_enc_layers=3,
        n_heads=8,
        n_ref_points=96,
        horizon=24,
        tau_min=1.0,
        tau_max=1000.0,
        dropout=0.1,
    ):
        super().__init__()
        self.ste = STE(
            n_features=n_features,
            d_model=d_model,
            n_layers=n_ste_layers,
            n_heads=n_heads,
            n_ref_points=n_ref_points,
            tau_min=tau_min,
            tau_max=tau_max,
            dropout=dropout,
        )
        self.forecaster = Forecaster(
            d_model=d_model,
            n_layers=n_enc_layers,
            n_heads=n_heads,
            n_ref_points=n_ref_points,
            horizon=horizon,
            n_features=n_features,
            dropout=dropout,
        )

    def forward(self, timestamps, values, mask, ref_timestamps=None):
        """
        Args:
            timestamps: (batch, N_k) — observation times
            values:     (batch, N_k, D) — sensor readings
            mask:       (batch, N_k, D) — observation mask
            ref_timestamps: (batch, P) — optional reference grid
        Returns:
            point: (batch, H, D) — point forecasts
            lower: (batch, H, D) — lower quantile
            upper: (batch, H, D) — upper quantile
        """
        z = self.ste(timestamps, values, mask, ref_timestamps)
        point, lower, upper = self.forecaster(z)
        return point, lower, upper

    def get_ste_output(self, timestamps, values, mask, ref_timestamps=None):
        """Return just the STE encoding (for analysis / visualization)."""
        return self.ste(timestamps, values, mask, ref_timestamps)
