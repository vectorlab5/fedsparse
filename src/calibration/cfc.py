"""
Conformal Federated Calibration (CFC) — Eq. 16-21.

Produces distribution-free prediction intervals with coverage guarantees
without requiring clients to share raw calibration data.

Steps:
  1. Clients compute local nonconformity scores (Eq. 16)
  2. Clients send M quantile summaries (Eq. 17)
  3. Server aggregates into global quantile q̂_{1-α} (Eq. 18)
  4. Intervals constructed via Eq. 19

Includes Adaptive Conformal Inference (ACI) for temporal dependence (Eq. 21).
"""

import torch
import numpy as np
from scipy import interpolate


def compute_nonconformity_scores(model, cal_loader, device='cpu'):
    """Compute nonconformity scores S_{k,j} for calibration data (Eq. 16).

    S_{k,j} = max_{d,h} |y - ŷ| / (û - l̂)

    Args:
        model: Trained FedSparse model
        cal_loader: Calibration data loader
        device: Computation device

    Returns:
        scores: numpy array of nonconformity scores
    """
    model.eval()
    scores = []

    with torch.no_grad():
        for batch in cal_loader:
            timestamps = batch['timestamps'].to(device)
            values = batch['values'].to(device)
            mask = batch['mask'].to(device)
            targets = batch['targets'].to(device)

            point, lower, upper = model(timestamps, values, mask)

            # Width of initial quantile estimates
            width = upper - lower
            width = torch.clamp(width, min=1e-6)  # avoid division by zero

            # Normalized absolute residual
            residuals = torch.abs(targets - point) / width

            # Max over (d, h) dimensions
            batch_scores = residuals.reshape(residuals.shape[0], -1).max(dim=1).values
            scores.append(batch_scores.cpu().numpy())

    return np.concatenate(scores)


def compute_local_quantiles(scores, M=100):
    """Compute M equally spaced empirical quantiles (Eq. 17).

    Q_k^(m) = Quantile(scores, m/M) for m = 1, ..., M

    Args:
        scores: Array of nonconformity scores
        M: Number of quantile bins

    Returns:
        quantiles: Array of M quantile values
    """
    percentiles = np.linspace(0, 100, M + 1)[1:]  # exclude 0
    return np.percentile(scores, percentiles)


def aggregate_quantiles(client_quantiles, client_sizes, alpha=0.1):
    """Federated quantile aggregation (Eq. 18).

    Finds q̂_{1-α} by solving:
        Σ_k (n_k / n) F̂_k(q) ≥ ⌈(1-α)(n+1)⌉ / n

    Args:
        client_quantiles: list of (quantiles_array, n_k) per client
        client_sizes: list of calibration set sizes n_k
        alpha: Miscoverage level

    Returns:
        global_quantile: The calibrated threshold q̂_{1-α}
    """
    n_total = sum(client_sizes)
    target = np.ceil((1 - alpha) * (n_total + 1)) / n_total

    # Build weighted mixture CDF from quantile summaries
    # Use linear interpolation for each client's empirical CDF
    M = len(client_quantiles[0])
    percentiles = np.linspace(0, 1, M + 1)[1:]

    def mixture_cdf(q):
        """Weighted average of client CDFs evaluated at q."""
        total = 0.0
        for quantiles, n_k in zip(client_quantiles, client_sizes):
            # Interpolate client CDF
            f = interpolate.interp1d(
                quantiles, percentiles,
                bounds_error=False,
                fill_value=(0.0, 1.0)
            )
            total += (n_k / n_total) * float(f(q))
        return total

    # Binary search for the global quantile
    all_q = np.concatenate(client_quantiles)
    q_min, q_max = all_q.min(), all_q.max()

    for _ in range(100):  # binary search iterations
        q_mid = (q_min + q_max) / 2
        if mixture_cdf(q_mid) >= target:
            q_max = q_mid
        else:
            q_min = q_mid

    return q_max


def construct_intervals(point, lower, upper, global_quantile):
    """Construct calibrated prediction intervals (Eq. 19).

    [l̂ - q̂·ŵ,  û + q̂·ŵ]  where ŵ = û - l̂

    Args:
        point: (batch, H, D) point forecasts
        lower: (batch, H, D) initial lower quantile
        upper: (batch, H, D) initial upper quantile
        global_quantile: Calibrated threshold q̂_{1-α}

    Returns:
        cal_lower, cal_upper: Calibrated prediction intervals
    """
    width = upper - lower
    cal_lower = lower - global_quantile * width
    cal_upper = upper + global_quantile * width
    return cal_lower, cal_upper


class AdaptiveConformalInference:
    """Adaptive Conformal Inference for temporal dependence (Eq. 21).

    α_{t+1} = α_t + γ(α - err_t)

    Updates miscoverage level online to maintain long-run coverage
    despite distribution shift.
    """

    def __init__(self, alpha=0.1, gamma=0.01):
        self.target_alpha = alpha
        self.gamma = gamma
        self.current_alpha = alpha

    def update(self, covered):
        """Update adaptive alpha based on whether prediction was covered.

        Args:
            covered: bool, whether the true value fell in the interval
        """
        err_t = 0.0 if covered else 1.0
        self.current_alpha = self.current_alpha + self.gamma * (
            self.target_alpha - err_t
        )
        self.current_alpha = np.clip(self.current_alpha, 0.001, 0.5)

    def reset(self):
        self.current_alpha = self.target_alpha


class CFCModule:
    """Complete CFC pipeline: local scores → quantile aggregation → intervals.

    Orchestrates the three-step conformal calibration in federated setting.
    """

    def __init__(self, alpha=0.1, M=100, gamma_aci=0.01):
        self.alpha = alpha
        self.M = M
        self.global_quantile = None
        self.aci = AdaptiveConformalInference(alpha, gamma_aci)

    def calibrate(self, model, client_cal_loaders, device='cpu'):
        """Run full CFC calibration across clients.

        Args:
            model: Trained global model
            client_cal_loaders: dict {client_id: cal_loader}
            device: Computation device

        Returns:
            global_quantile: Calibrated threshold
        """
        client_quantiles = []
        client_sizes = []

        for cid, loader in client_cal_loaders.items():
            scores = compute_nonconformity_scores(model, loader, device)
            quantiles = compute_local_quantiles(scores, self.M)
            client_quantiles.append(quantiles)
            client_sizes.append(len(scores))

        self.global_quantile = aggregate_quantiles(
            client_quantiles, client_sizes, self.alpha
        )
        return self.global_quantile

    def predict(self, model, batch, device='cpu'):
        """Produce calibrated predictions for a batch.

        Returns:
            point, cal_lower, cal_upper
        """
        model.eval()
        with torch.no_grad():
            timestamps = batch['timestamps'].to(device)
            values = batch['values'].to(device)
            mask = batch['mask'].to(device)

            point, lower, upper = model(timestamps, values, mask)

            if self.global_quantile is not None:
                cal_lower, cal_upper = construct_intervals(
                    point, lower, upper, self.global_quantile
                )
            else:
                cal_lower, cal_upper = lower, upper

        return point, cal_lower, cal_upper
