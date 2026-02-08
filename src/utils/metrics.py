"""
Evaluation Metrics for FedSparse.

Point forecasting: MAE, RMSE
Probabilistic forecasting: CRPS
Uncertainty quantification: Coverage Rate, MPIW, Interval Score
"""

import numpy as np
import torch


def mae(pred, target):
    """Mean Absolute Error."""
    if isinstance(pred, torch.Tensor):
        return torch.abs(pred - target).mean().item()
    return np.mean(np.abs(pred - target))


def rmse(pred, target):
    """Root Mean Squared Error."""
    if isinstance(pred, torch.Tensor):
        return torch.sqrt(torch.mean((pred - target) ** 2)).item()
    return np.sqrt(np.mean((pred - target) ** 2))


def crps_gaussian(pred_mean, pred_std, target):
    """Continuous Ranked Probability Score (Gaussian approximation).

    CRPS = σ [z Φ(z) + φ(z) - 1/√π]
    where z = (y - μ) / σ

    Args:
        pred_mean: Predicted mean
        pred_std: Predicted standard deviation
        target: Ground truth

    Returns:
        Mean CRPS
    """
    from scipy.stats import norm

    if isinstance(pred_mean, torch.Tensor):
        pred_mean = pred_mean.cpu().numpy()
        pred_std = pred_std.cpu().numpy()
        target = target.cpu().numpy()

    pred_std = np.maximum(pred_std, 1e-6)
    z = (target - pred_mean) / pred_std
    crps = pred_std * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
    return np.mean(crps)


def crps_from_quantiles(lower, upper, target, alpha=0.1):
    """Approximate CRPS from quantile predictions.

    Uses the relationship between CRPS and quantile loss.
    """
    if isinstance(lower, torch.Tensor):
        lower = lower.cpu().numpy()
        upper = upper.cpu().numpy()
        target = target.cpu().numpy()

    # Quantile losses at α/2 and 1-α/2
    ql_lower = np.mean(np.maximum((alpha/2) * (target - lower),
                                   (1 - alpha/2) * (lower - target)))
    ql_upper = np.mean(np.maximum((1 - alpha/2) * (target - upper),
                                   (alpha/2) * (upper - target)))

    # Approximate CRPS as average of quantile losses
    # (this is a simplified approximation)
    point = (lower + upper) / 2
    mae_val = np.mean(np.abs(target - point))
    return mae_val * 0.5 + (ql_lower + ql_upper)


def coverage_rate(lower, upper, target):
    """Empirical coverage rate.

    CR = fraction of targets that fall within [lower, upper]

    Args:
        lower: (N, H, D) lower bounds
        upper: (N, H, D) upper bounds
        target: (N, H, D) ground truth

    Returns:
        Coverage rate in [0, 1]
    """
    if isinstance(lower, torch.Tensor):
        lower = lower.cpu().numpy()
        upper = upper.cpu().numpy()
        target = target.cpu().numpy()

    covered = (target >= lower) & (target <= upper)
    return np.mean(covered)


def mpiw(lower, upper):
    """Mean Prediction Interval Width.

    MPIW = mean(upper - lower)
    """
    if isinstance(lower, torch.Tensor):
        lower = lower.cpu().numpy()
        upper = upper.cpu().numpy()

    return np.mean(upper - lower)


def interval_score(lower, upper, target, alpha=0.1):
    """Interval Score (Winkler Score).

    IS = (u - l) + (2/α)(l - y) 1[y < l] + (2/α)(y - u) 1[y > u]

    Penalizes both width and miscoverage.
    """
    if isinstance(lower, torch.Tensor):
        lower = lower.cpu().numpy()
        upper = upper.cpu().numpy()
        target = target.cpu().numpy()

    width = upper - lower
    penalty_lower = (2.0 / alpha) * np.maximum(lower - target, 0)
    penalty_upper = (2.0 / alpha) * np.maximum(target - upper, 0)
    return np.mean(width + penalty_lower + penalty_upper)


def evaluate_all(model, test_loader, global_quantile=None, device='cpu',
                 alpha=0.1):
    """Run full evaluation and return all metrics.

    Args:
        model: Trained model
        test_loader: Test data loader
        global_quantile: CFC calibrated quantile (None = use raw quantiles)
        device: Computation device
        alpha: Coverage level

    Returns:
        dict with keys: mae, rmse, crps, coverage, mpiw, interval_score
    """
    from ..calibration.cfc import construct_intervals

    model.eval()
    all_preds, all_targets = [], []
    all_lowers, all_uppers = [], []

    with torch.no_grad():
        for batch in test_loader:
            timestamps = batch['timestamps'].to(device)
            values = batch['values'].to(device)
            mask = batch['mask'].to(device)
            targets = batch['targets'].to(device)

            point, lower, upper = model(timestamps, values, mask)

            if global_quantile is not None:
                lower, upper = construct_intervals(
                    point, lower, upper, global_quantile
                )

            all_preds.append(point.cpu().numpy())
            all_targets.append(targets.cpu().numpy())
            all_lowers.append(lower.cpu().numpy())
            all_uppers.append(upper.cpu().numpy())

    preds = np.concatenate(all_preds)
    targets = np.concatenate(all_targets)
    lowers = np.concatenate(all_lowers)
    uppers = np.concatenate(all_uppers)

    return {
        'mae': mae(preds, targets),
        'rmse': rmse(preds, targets),
        'crps': crps_from_quantiles(lowers, uppers, targets, alpha),
        'coverage': coverage_rate(lowers, uppers, targets),
        'mpiw': mpiw(lowers, uppers),
        'interval_score': interval_score(lowers, uppers, targets, alpha),
    }
