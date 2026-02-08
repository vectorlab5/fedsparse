"""
Differential Privacy Module (Eq. 19-20, Proposition 1).

Implements:
  - Gradient clipping + Gaussian noise (Eq. 19)
  - Sparsity-aware noise reduction (Proposition 1)
  - Moments accountant for privacy budgeting
"""

import torch
import numpy as np
from collections import OrderedDict


def clip_and_noise(delta, clip_norm, noise_scale, sparsity=0.0):
    """Apply DP mechanism to model update (Eq. 19 + Proposition 1).

    Δ̃θ_k = clip(Δθ_k, C) + N(0, σ_DP^2 (1-s_k)^2 C^2 I)

    Args:
        delta: OrderedDict of parameter updates
        clip_norm: Clipping bound C
        noise_scale: σ_DP noise multiplier
        sparsity: Client sparsity level s_k (reduces noise per Prop. 1)

    Returns:
        noised_delta: Clipped and noised parameter updates
    """
    # Compute total update norm
    total_norm = 0.0
    for name, d in delta.items():
        total_norm += d.float().norm(2).item() ** 2
    total_norm = np.sqrt(total_norm)

    # Clip
    clip_factor = min(1.0, clip_norm / max(total_norm, 1e-10))

    # Sparsity-aware noise: σ^2 (1-s_k)^2 C^2 (Proposition 1)
    effective_sensitivity = clip_norm * (1.0 - sparsity)
    noise_std = noise_scale * effective_sensitivity

    noised_delta = OrderedDict()
    for name, d in delta.items():
        clipped = d.float() * clip_factor
        noise = torch.randn_like(clipped) * noise_std
        noised_delta[name] = clipped + noise

    return noised_delta


def compute_noise_scale(epsilon, delta, n_rounds, n_samples,
                        batch_size, clip_norm):
    """Compute noise multiplier σ_DP for target (ε, δ)-DP.

    Uses the moments accountant formula (simplified).

    Args:
        epsilon: Privacy budget ε
        delta: Privacy parameter δ
        n_rounds: Number of communication rounds R
        n_samples: Number of training samples
        batch_size: Batch size
        clip_norm: Gradient clip norm C

    Returns:
        noise_scale: σ_DP value
    """
    # Sampling rate
    q = batch_size / n_samples

    # Simplified moments accountant (tight for large n_rounds)
    # σ ≈ q √(2R ln(1/δ)) / ε
    sigma = q * np.sqrt(2 * n_rounds * np.log(1.0 / delta)) / epsilon

    # Ensure minimum noise
    return max(sigma, 0.01)


def privacy_cost_per_round(noise_scale, n_samples, batch_size, delta):
    """Compute per-round privacy cost (ε per round).

    Uses Gaussian mechanism privacy analysis.

    Args:
        noise_scale: σ_DP
        n_samples: Size of local dataset
        batch_size: Batch size
        delta: Privacy parameter δ

    Returns:
        epsilon_per_round: Privacy cost for one round
    """
    q = batch_size / n_samples
    # Rényi DP to (ε,δ)-DP conversion (simplified)
    alpha_opt = 1 + np.sqrt(2 * np.log(1 / delta)) / (q * noise_scale)
    rdp = q ** 2 * alpha_opt / (2 * noise_scale ** 2)
    eps = rdp + np.log(1 / delta) / (alpha_opt - 1)
    return eps


def total_privacy_budget(eps_per_round, n_rounds, delta):
    """Compute total privacy budget via advanced composition.

    Uses the strong composition theorem:
    ε_total ≤ √(2R ln(1/δ')) ε_round + R ε_round(e^ε_round - 1)

    Args:
        eps_per_round: Per-round ε
        n_rounds: Number of rounds
        delta: Base δ

    Returns:
        total_epsilon: Overall privacy budget
    """
    delta_prime = delta / 2
    term1 = np.sqrt(2 * n_rounds * np.log(1 / delta_prime)) * eps_per_round
    term2 = n_rounds * eps_per_round * (np.exp(eps_per_round) - 1)
    return term1 + term2


class DPManager:
    """Manages differential privacy for federated training.

    Tracks privacy budget across rounds and applies sparsity-aware
    noise injection.
    """

    def __init__(self, epsilon, delta, n_rounds, clip_norm=1.0):
        self.target_epsilon = epsilon
        self.delta = delta
        self.n_rounds = n_rounds
        self.clip_norm = clip_norm
        self.rounds_used = 0

        # Pre-compute noise scale for target budget
        # Simple calibration: σ = √(2R ln(1/δ)) / ε
        self.base_noise_scale = np.sqrt(
            2 * n_rounds * np.log(1.0 / delta)
        ) / epsilon

    def apply(self, delta_params, sparsity=0.0):
        """Apply DP noise to client update.

        Args:
            delta_params: OrderedDict of parameter updates
            sparsity: Client sparsity level (for Proposition 1)

        Returns:
            noised_params: DP-protected update
        """
        self.rounds_used += 1
        return clip_and_noise(
            delta_params,
            self.clip_norm,
            self.base_noise_scale,
            sparsity=sparsity,
        )

    @property
    def remaining_budget(self):
        """Estimated remaining privacy budget."""
        if self.rounds_used == 0:
            return self.target_epsilon
        fraction = 1.0 - self.rounds_used / self.n_rounds
        return max(0, self.target_epsilon * fraction)

    @property
    def enabled(self):
        return self.target_epsilon < float('inf')
