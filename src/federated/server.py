"""
HAFA Server — Heterogeneity-Aware Federated Aggregation (Eq. 10-15).

Implements:
  - Quality modifier φ(s, ρ) = (1-s)^β · ρ^γ  (Eq. 11)
  - Adaptive aggregation weights w_k (Eq. 10)
  - Sparsity-aware gradient correction via control variates (Eq. 12-14)
  - Server update θ^(r+1) = θ^(r) + η_g Σ w_k Δθ_k (Eq. 14)
"""

import copy
import torch
import numpy as np
from collections import OrderedDict


def quality_modifier(sparsity, coverage, beta=1.0, gamma=0.5):
    """Compute φ(s, ρ) = (1 - s)^β · ρ^γ (Eq. 11).

    Args:
        sparsity: Mean sparsity level s_k ∈ [0, 1]
        coverage: Temporal coverage ratio ρ_k ∈ [0, 1]
        beta: Sparsity sensitivity exponent
        gamma: Coverage sensitivity exponent

    Returns:
        Quality modifier value
    """
    return ((1.0 - sparsity) ** beta) * (coverage ** gamma)


class HAFAServer:
    """Federated server with HAFA aggregation.

    Manages global model, computes client weights from quality descriptors,
    applies gradient correction, and handles periodic CFC calibration.
    """

    def __init__(
        self,
        global_model,
        n_clients,
        server_lr=1.0,
        beta=1.0,
        gamma=0.5,
        use_correction=True,
    ):
        self.global_model = global_model
        self.n_clients = n_clients
        self.server_lr = server_lr
        self.beta = beta
        self.gamma = gamma
        self.use_correction = use_correction

        # Control variates for SCAFFOLD-style correction
        self.global_control = {
            name: torch.zeros_like(param)
            for name, param in global_model.named_parameters()
        }
        self.client_controls = {
            k: {name: torch.zeros_like(param)
                for name, param in global_model.named_parameters()}
            for k in range(n_clients)
        }

        self.round = 0

    def compute_weights(self, quality_descriptors, dataset_sizes):
        """Compute HAFA aggregation weights (Eq. 10-11).

        Args:
            quality_descriptors: list of (s_k, ρ_k, σ_k^2) tuples
            dataset_sizes: list of |D_k| values

        Returns:
            weights: numpy array of client weights summing to 1
        """
        raw_weights = []
        for (s_k, rho_k, _), d_k in zip(quality_descriptors, dataset_sizes):
            phi = quality_modifier(s_k, rho_k, self.beta, self.gamma)
            raw_weights.append(d_k * phi)
        total = sum(raw_weights)
        if total == 0:
            return np.ones(len(raw_weights)) / len(raw_weights)
        return np.array(raw_weights) / total

    def aggregate(self, client_updates, quality_descriptors, dataset_sizes,
                  client_ids=None):
        """Aggregate client updates using HAFA (Eq. 14).

        Args:
            client_updates: list of state_dict deltas (Δθ_k)
            quality_descriptors: list of (s_k, ρ_k, σ_k^2)
            dataset_sizes: list of dataset sizes
            client_ids: list of client indices (for control variate lookup)

        Returns:
            Updated global model state_dict
        """
        if client_ids is None:
            client_ids = list(range(len(client_updates)))

        weights = self.compute_weights(quality_descriptors, dataset_sizes)

        # Weighted aggregation of updates
        global_state = self.global_model.state_dict()
        aggregated_delta = OrderedDict()

        for name in global_state.keys():
            aggregated_delta[name] = torch.zeros_like(global_state[name],
                                                       dtype=torch.float32)
            for i, (update, w) in enumerate(zip(client_updates, weights)):
                if name in update:
                    aggregated_delta[name] += w * update[name].float()

        # Server update: θ^(r+1) = θ^(r) + η_g * Σ w_k Δθ_k
        new_state = OrderedDict()
        for name in global_state.keys():
            new_state[name] = (
                global_state[name].float()
                + self.server_lr * aggregated_delta[name]
            ).to(global_state[name].dtype)

        self.global_model.load_state_dict(new_state)

        # Update global control variate
        if self.use_correction:
            for name in self.global_control:
                self.global_control[name] = torch.zeros_like(
                    self.global_control[name]
                )
                for i, (cid, w) in enumerate(zip(client_ids, weights)):
                    self.global_control[name] += (
                        w * self.client_controls[cid][name]
                    )

        self.round += 1
        return new_state

    def get_global_state(self):
        """Return current global model state dict."""
        return copy.deepcopy(self.global_model.state_dict())

    def get_control_variate(self, client_id):
        """Return (client_control, global_control) for a client."""
        return (
            copy.deepcopy(self.client_controls[client_id]),
            copy.deepcopy(self.global_control),
        )

    def update_client_control(self, client_id, new_control):
        """Update stored control variate for a client (Eq. 13)."""
        self.client_controls[client_id] = copy.deepcopy(new_control)
