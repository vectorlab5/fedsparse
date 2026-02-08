"""
Forecasting Model: Transformer Encoder + Quantile Forecasting Head.

Takes STE output Z_k and produces:
  - Point forecasts: ŷ ∈ R^{H × D}
  - Quantile estimates: ŷ^(α/2), ŷ^(1-α/2) for prediction intervals
"""

import torch
import torch.nn as nn
import math


class TransformerEncoderLayer(nn.Module):
    """Standard transformer encoder layer with pre-norm."""

    def __init__(self, d_model, n_heads, d_ff=None, dropout=0.1):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.self_attn = nn.MultiheadAttention(d_model, n_heads,
                                                dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Pre-norm self-attention
        x2 = self.norm1(x)
        x = x + self.dropout(self.self_attn(x2, x2, x2)[0])
        # Pre-norm FFN
        x2 = self.norm2(x)
        x = x + self.ffn(x2)
        return x


class ForecastingHead(nn.Module):
    """Forecasting head producing point + quantile predictions.

    Outputs 3 × H × D values:
      - Point forecast (mean)
      - Lower quantile (α/2)
      - Upper quantile (1 - α/2)
    """

    def __init__(self, d_model, n_ref_points, horizon, n_features):
        super().__init__()
        self.horizon = horizon
        self.n_features = n_features

        # Flatten then project
        self.flatten_proj = nn.Linear(n_ref_points * d_model, d_model * 2)
        self.point_head = nn.Linear(d_model * 2, horizon * n_features)
        self.lower_head = nn.Linear(d_model * 2, horizon * n_features)
        self.upper_head = nn.Linear(d_model * 2, horizon * n_features)

    def forward(self, z):
        """
        Args:
            z: (batch, P, d_model) — encoded representation
        Returns:
            point: (batch, H, D)
            lower: (batch, H, D)
            upper: (batch, H, D)
        """
        B = z.shape[0]
        h = z.reshape(B, -1)  # (B, P * d_model)
        h = torch.relu(self.flatten_proj(h))

        point = self.point_head(h).view(B, self.horizon, self.n_features)
        lower = self.lower_head(h).view(B, self.horizon, self.n_features)
        upper = self.upper_head(h).view(B, self.horizon, self.n_features)

        # Ensure lower <= point <= upper via softplus offsets
        lower = point - F.softplus(point - lower)
        upper = point + F.softplus(upper - point)

        return point, lower, upper


# Need F import for softplus
import torch.nn.functional as F


class Forecaster(nn.Module):
    """Transformer encoder + forecasting head.

    Takes STE-encoded Z_k and produces forecasts with quantiles.
    """

    def __init__(
        self,
        d_model=128,
        n_layers=3,
        n_heads=8,
        n_ref_points=96,
        horizon=24,
        n_features=4,
        dropout=0.1,
    ):
        super().__init__()

        # Transformer encoder
        self.encoder = nn.ModuleList([
            TransformerEncoderLayer(d_model, n_heads, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.encoder_norm = nn.LayerNorm(d_model)

        # Forecasting head
        self.head = ForecastingHead(d_model, n_ref_points, horizon, n_features)

    def forward(self, z):
        """
        Args:
            z: (batch, P, d_model)
        Returns:
            point, lower, upper: each (batch, H, D)
        """
        for layer in self.encoder:
            z = layer(z)
        z = self.encoder_norm(z)
        return self.head(z)
