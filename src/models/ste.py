"""
Sparse-Temporal Encoding (STE) Module
Implements Equations 4-9 from the paper.

Components:
  - TimestampPE: Learnable continuous positional encoding (Eq. 4)
  - MaskedValueEmbed: Mask-aware value embedding (Eq. 5)
  - MissingnessAwareCrossAttention: Cross-attention with missingness bias (Eq. 6-8)
  - STE: Full sparse-temporal encoder producing Z_k (Eq. 9)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class TimestampPE(nn.Module):
    """Learnable timestamp-conditioned positional encoding (Eq. 4).

    PE(t, 2j)   = sin(t / tau_j)
    PE(t, 2j+1) = cos(t / tau_j)

    where tau_j = tau_min * (tau_max / tau_min)^(j / (d/2 - 1))
    are learnable frequency bases.
    """

    def __init__(self, d_model, tau_min=1.0, tau_max=1000.0):
        super().__init__()
        self.d_model = d_model
        half_d = d_model // 2
        # Initialize on log scale spanning [tau_min, tau_max]
        log_freqs = torch.linspace(
            math.log(tau_min), math.log(tau_max), half_d
        )
        self.log_freqs = nn.Parameter(log_freqs)  # learnable

    def forward(self, timestamps):
        """
        Args:
            timestamps: (batch, seq_len) or (batch, seq_len, 1) — real-valued times
        Returns:
            pe: (batch, seq_len, d_model)
        """
        if timestamps.dim() == 3:
            timestamps = timestamps.squeeze(-1)
        # (batch, seq_len, 1) / (1, 1, half_d) -> (batch, seq_len, half_d)
        freqs = torch.exp(self.log_freqs).unsqueeze(0).unsqueeze(0)
        t = timestamps.unsqueeze(-1)  # (B, L, 1)
        angles = t / freqs             # (B, L, half_d)
        pe = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        return pe  # (B, L, d_model)


class MaskedValueEmbed(nn.Module):
    """Masked value embedding (Eq. 5).

    v_{k,i} = W_x (m_{k,i} ⊙ x_{k,i}) + W_m m_{k,i} + b_v

    Distinguishes genuinely zero readings from missing entries.
    """

    def __init__(self, n_features, d_model):
        super().__init__()
        self.value_proj = nn.Linear(n_features, d_model, bias=False)
        self.mask_proj = nn.Linear(n_features, d_model, bias=False)
        self.bias = nn.Parameter(torch.zeros(d_model))

    def forward(self, values, mask):
        """
        Args:
            values: (batch, seq_len, D) — raw sensor values
            mask:   (batch, seq_len, D) — binary mask (1=observed, 0=missing)
        Returns:
            v: (batch, seq_len, d_model)
        """
        masked_values = mask * values  # zero out missing
        v = self.value_proj(masked_values) + self.mask_proj(mask) + self.bias
        return v


class MissingnessAwareCrossAttention(nn.Module):
    """Cross-attention with missingness bias (Eq. 6-8).

    Queries from P reference timestamps, keys/values from N_k observations.
    Missingness bias B^(l) = -inf for fully missing, learned scalar otherwise.
    """

    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

        # Learned missingness bias scalar
        self.miss_bias_scale = nn.Parameter(torch.tensor(1.0))

        # Layer norm + residual
        self.norm = nn.LayerNorm(d_model)

    def forward(self, queries, keys_values, obs_counts):
        """
        Args:
            queries:     (batch, P, d_model) — reference position embeddings
            keys_values: (batch, N_k, d_model) — observed token embeddings
            obs_counts:  (batch, N_k) — number of observed channels per timestamp
                         (sum of mask along feature dim)
        Returns:
            output: (batch, P, d_model)
        """
        B, P, _ = queries.shape
        _, N, _ = keys_values.shape

        Q = self.W_Q(queries).view(B, P, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_K(keys_values).view(B, N, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_V(keys_values).view(B, N, self.n_heads, self.d_k).transpose(1, 2)

        # Attention scores: (B, heads, P, N)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        # Missingness bias: -inf where all channels missing, learned scalar otherwise
        # obs_counts: (B, N) -> bias: (B, 1, 1, N)
        miss_mask = (obs_counts == 0).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, N)
        bias = self.miss_bias_scale * obs_counts.float().unsqueeze(1).unsqueeze(2)
        bias = bias.masked_fill(miss_mask, float('-inf'))
        scores = scores + bias

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, V)  # (B, heads, P, d_k)
        out = out.transpose(1, 2).contiguous().view(B, P, self.d_model)
        out = self.out_proj(out)

        # Residual connection (queries act as residual when P matches)
        out = self.norm(queries + out)
        return out


class STELayer(nn.Module):
    """Single STE layer: cross-attention + FFN."""

    def __init__(self, d_model, n_heads, d_ff=None, dropout=0.1):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.cross_attn = MissingnessAwareCrossAttention(d_model, n_heads, dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, queries, keys_values, obs_counts):
        out = self.cross_attn(queries, keys_values, obs_counts)
        out = self.norm(out + self.ffn(out))
        return out


class STE(nn.Module):
    """Full Sparse-Temporal Encoding module.

    Transforms sparse, irregularly sampled observations into a fixed-length
    sequence of P latent vectors Z_k ∈ R^{P × d_model}.

    Args:
        n_features: Number of sensor channels D
        d_model: Embedding dimension
        n_layers: Number of STE cross-attention layers (L_STE)
        n_heads: Number of attention heads
        n_ref_points: Number of reference timestamps P
        tau_min, tau_max: Range for learnable frequency bases
        dropout: Dropout rate
    """

    def __init__(
        self,
        n_features,
        d_model=128,
        n_layers=2,
        n_heads=8,
        n_ref_points=96,
        tau_min=1.0,
        tau_max=1000.0,
        dropout=0.1,
    ):
        super().__init__()
        self.n_ref_points = n_ref_points
        self.d_model = d_model

        # Components
        self.timestamp_pe = TimestampPE(d_model, tau_min, tau_max)
        self.value_embed = MaskedValueEmbed(n_features, d_model)

        # Reference timestamps (learnable or fixed)
        self.ref_pe = TimestampPE(d_model, tau_min, tau_max)

        # STE layers
        self.layers = nn.ModuleList([
            STELayer(d_model, n_heads, dropout=dropout)
            for _ in range(n_layers)
        ])

    def forward(self, timestamps, values, mask, ref_timestamps=None):
        """
        Args:
            timestamps: (batch, N_k) — observation timestamps
            values:     (batch, N_k, D) — sensor readings
            mask:       (batch, N_k, D) — binary observation mask
            ref_timestamps: (batch, P) — reference timestamps (optional,
                           defaults to uniform grid over lookback window)
        Returns:
            Z: (batch, P, d_model) — encoded representation
        """
        B, N, D = values.shape

        # Generate reference timestamps if not provided
        if ref_timestamps is None:
            t_min = timestamps.min(dim=1, keepdim=True).values
            t_max = timestamps.max(dim=1, keepdim=True).values
            ref_timestamps = torch.linspace(0, 1, self.n_ref_points,
                                            device=values.device)
            ref_timestamps = ref_timestamps.unsqueeze(0).expand(B, -1)
            ref_timestamps = t_min + ref_timestamps * (t_max - t_min)

        # Input tokens: h^(0)_{k,i} = v_{k,i} + PE(t_{k,i}) (Eq. 6)
        v = self.value_embed(values, mask)         # (B, N, d_model)
        pe = self.timestamp_pe(timestamps)         # (B, N, d_model)
        h = v + pe                                 # (B, N, d_model)

        # Reference queries
        q = self.ref_pe(ref_timestamps)            # (B, P, d_model)

        # Observation counts for missingness bias
        obs_counts = mask.sum(dim=-1)              # (B, N)

        # Stack STE layers (Eq. 7-8)
        for layer in self.layers:
            q = layer(q, h, obs_counts)

        return q  # Z_k: (B, P, d_model)
