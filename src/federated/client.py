"""
FedSparse Client — Local training with SCAFFOLD correction.

Implements:
  - Local training for E epochs with gradient correction (Eq. 12)
  - Control variate update (Eq. 13)
  - Quality descriptor computation (s_k, ρ_k, σ_k^2)
  - Optional DP noise injection (Eq. 19)
"""

import copy
import torch
import torch.nn as nn
import numpy as np
from collections import OrderedDict


class FedSparseClient:
    """Client-side training for FedSparse.

    Each client holds local data, trains the model for E epochs per round,
    computes quality descriptors, and applies gradient correction.
    """

    def __init__(
        self,
        client_id,
        model,
        train_loader,
        cal_loader=None,
        local_lr=1e-3,
        local_epochs=5,
        device='cpu',
        use_correction=True,
    ):
        self.client_id = client_id
        self.model = copy.deepcopy(model)
        self.train_loader = train_loader
        self.cal_loader = cal_loader
        self.local_lr = local_lr
        self.local_epochs = local_epochs
        self.device = device
        self.use_correction = use_correction

        self.model.to(device)

    def compute_quality_descriptor(self):
        """Compute quality descriptor q_k = (s_k, ρ_k, σ_k^2).

        s_k: mean sparsity (fraction of missing values)
        ρ_k: temporal coverage (fraction of time range covered)
        σ_k^2: gradient variance estimate
        """
        total_missing = 0
        total_elements = 0
        all_timestamps = []

        for batch in self.train_loader:
            mask = batch['mask'].to(self.device)
            timestamps = batch['timestamps'].to(self.device)

            total_missing += (1 - mask).sum().item()
            total_elements += mask.numel()
            all_timestamps.append(timestamps.reshape(-1))

        # Sparsity
        s_k = total_missing / max(total_elements, 1)

        # Temporal coverage
        all_t = torch.cat(all_timestamps)
        if len(all_t) > 1:
            t_range = all_t.max() - all_t.min()
            # Bin the time range and check coverage
            n_bins = 100
            bins = torch.linspace(all_t.min(), all_t.max(), n_bins + 1,
                                   device=self.device)
            hist = torch.histc(all_t.float(), bins=n_bins,
                               min=all_t.min().item(),
                               max=all_t.max().item())
            rho_k = (hist > 0).float().mean().item()
        else:
            rho_k = 0.0

        # Gradient variance (estimated from first epoch)
        sigma_k_sq = self._estimate_grad_variance()

        return (s_k, rho_k, sigma_k_sq)

    def _estimate_grad_variance(self, n_batches=10):
        """Estimate gradient variance from a few batches."""
        self.model.train()
        grad_norms = []

        for i, batch in enumerate(self.train_loader):
            if i >= n_batches:
                break
            self.model.zero_grad()
            loss = self._compute_loss(batch)
            loss.backward()

            total_norm = 0
            for p in self.model.parameters():
                if p.grad is not None:
                    total_norm += p.grad.data.norm(2).item() ** 2
            grad_norms.append(total_norm)

        if len(grad_norms) < 2:
            return 0.0
        return float(np.var(grad_norms))

    def _compute_loss(self, batch):
        """Compute combined point + quantile loss."""
        timestamps = batch['timestamps'].to(self.device)
        values = batch['values'].to(self.device)
        mask = batch['mask'].to(self.device)
        targets = batch['targets'].to(self.device)

        point, lower, upper = self.model(timestamps, values, mask)

        # MSE loss for point forecast
        mse_loss = nn.functional.mse_loss(point, targets)

        # Quantile loss (pinball loss)
        alpha = 0.1  # 90% coverage target
        lower_loss = quantile_loss(lower, targets, alpha / 2)
        upper_loss = quantile_loss(upper, targets, 1 - alpha / 2)

        return mse_loss + 0.5 * (lower_loss + upper_loss)

    def train_round(self, global_state, client_control=None,
                    global_control=None):
        """Train locally for E epochs and return update delta.

        Args:
            global_state: Global model state_dict
            client_control: c_k control variate (for SCAFFOLD correction)
            global_control: c global control variate

        Returns:
            delta: State dict of parameter changes Δθ_k
            new_control: Updated client control variate
            quality: Quality descriptor (s_k, ρ_k, σ_k^2)
        """
        # Load global parameters
        self.model.load_state_dict(global_state)
        initial_state = copy.deepcopy(global_state)

        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.local_lr
        )

        self.model.train()
        for epoch in range(self.local_epochs):
            for batch in self.train_loader:
                optimizer.zero_grad()
                loss = self._compute_loss(batch)
                loss.backward()

                # Apply SCAFFOLD correction (Eq. 12)
                if self.use_correction and client_control and global_control:
                    for name, param in self.model.named_parameters():
                        if param.grad is not None and name in client_control:
                            param.grad.data += (
                                client_control[name].to(self.device)
                                - global_control[name].to(self.device)
                            )

                optimizer.step()

        # Compute delta: Δθ_k = θ_k - θ^(r)
        final_state = self.model.state_dict()
        delta = OrderedDict()
        for name in final_state:
            delta[name] = final_state[name].float() - initial_state[name].float()

        # Update control variate (Eq. 13)
        new_control = {}
        if self.use_correction and client_control:
            for name in initial_state:
                c_k = client_control.get(name, torch.zeros_like(initial_state[name]))
                c_g = global_control.get(name, torch.zeros_like(initial_state[name]))
                new_control[name] = (
                    c_k
                    + (initial_state[name].float() - final_state[name].float())
                    / (self.local_epochs * self.local_lr)
                    - (c_g - c_k)
                )
        else:
            new_control = {name: torch.zeros_like(p)
                          for name, p in self.model.named_parameters()}

        # Quality descriptor
        quality = self.compute_quality_descriptor()

        return delta, new_control, quality

    @property
    def dataset_size(self):
        return len(self.train_loader.dataset)


def quantile_loss(pred, target, quantile):
    """Pinball (quantile) loss.

    Args:
        pred: Predicted quantile values
        target: Ground truth
        quantile: Target quantile level (e.g., 0.05 for 5th percentile)
    """
    errors = target - pred
    return torch.mean(
        torch.max(quantile * errors, (quantile - 1) * errors)
    )
