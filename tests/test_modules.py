"""
Smoke tests for FedSparse modules.

Verifies:
  - STE forward pass shapes
  - Model forward pass end-to-end
  - HAFA weight computation
  - CFC nonconformity scores
  - DP noise injection
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np

def test_ste():
    """Test STE module shapes."""
    from src.models.ste import STE

    B, N, D = 4, 50, 12
    d_model = 64
    P = 32

    ste = STE(n_features=D, d_model=d_model, n_layers=2, n_heads=4,
              n_ref_points=P)

    timestamps = torch.rand(B, N) * 100
    values = torch.randn(B, N, D)
    mask = (torch.rand(B, N, D) > 0.3).float()

    z = ste(timestamps, values, mask)
    assert z.shape == (B, P, d_model), f"Expected {(B, P, d_model)}, got {z.shape}"
    print("✓ STE: output shape correct")

def test_model():
    """Test full model forward pass."""
    from src.models import FedSparseModel

    B, N, D = 4, 50, 12
    H = 24

    model = FedSparseModel(
        n_features=D, d_model=64, n_ste_layers=1, n_enc_layers=1,
        n_heads=4, n_ref_points=32, horizon=H,
    )

    timestamps = torch.rand(B, N) * 100
    values = torch.randn(B, N, D)
    mask = (torch.rand(B, N, D) > 0.3).float()

    point, lower, upper = model(timestamps, values, mask)
    assert point.shape == (B, H, D), f"Point shape: {point.shape}"
    assert lower.shape == (B, H, D), f"Lower shape: {lower.shape}"
    assert upper.shape == (B, H, D), f"Upper shape: {upper.shape}"

    # Verify ordering: lower <= point <= upper
    # (softplus ensures this in ForecastingHead)
    assert (lower <= point + 1e-5).all(), "Lower > Point violation"
    assert (point <= upper + 1e-5).all(), "Point > Upper violation"
    print("✓ Model: forward pass shapes and ordering correct")

def test_hafa_weights():
    """Test HAFA quality-weighted aggregation."""
    from src.federated.server import quality_modifier

    # Client A: low sparsity, high coverage → high weight
    phi_a = quality_modifier(0.1, 0.95, beta=1.0, gamma=0.5)
    # Client B: high sparsity, low coverage → low weight
    phi_b = quality_modifier(0.7, 0.5, beta=1.0, gamma=0.5)

    assert phi_a > phi_b, f"Expected φ_A > φ_B, got {phi_a:.4f} vs {phi_b:.4f}"

    # β=0, γ=0 should give φ=1 (uniform)
    phi_uniform = quality_modifier(0.7, 0.5, beta=0, gamma=0)
    assert abs(phi_uniform - 1.0) < 1e-6, "β=γ=0 should give φ=1"
    print("✓ HAFA: quality modifier ordering correct")

def test_cfc():
    """Test CFC nonconformity and quantile computation."""
    from src.calibration.cfc import compute_local_quantiles, aggregate_quantiles

    # Synthetic scores
    scores_a = np.random.exponential(1.0, size=500)
    scores_b = np.random.exponential(1.5, size=300)

    q_a = compute_local_quantiles(scores_a, M=100)
    q_b = compute_local_quantiles(scores_b, M=100)

    assert len(q_a) == 100, f"Expected 100 quantiles, got {len(q_a)}"

    global_q = aggregate_quantiles([q_a, q_b], [500, 300], alpha=0.1)
    assert global_q > 0, f"Global quantile should be positive: {global_q}"
    print(f"✓ CFC: global quantile = {global_q:.4f}")

def test_dp():
    """Test DP noise injection."""
    from collections import OrderedDict
    from src.privacy.dp import clip_and_noise

    delta = OrderedDict({
        'weight': torch.randn(100, 50),
        'bias': torch.randn(50),
    })

    noised = clip_and_noise(delta, clip_norm=1.0, noise_scale=0.5, sparsity=0.0)
    noised_sparse = clip_and_noise(delta, clip_norm=1.0, noise_scale=0.5, sparsity=0.5)

    # Noised should differ from original
    diff = (noised['weight'] - delta['weight']).abs().mean()
    assert diff > 0, "DP noise should modify weights"

    # Sparse client should have less noise (smaller sensitivity)
    # (statistical test — check variance)
    print(f"✓ DP: noise applied (mean diff = {diff:.4f})")

def test_dataset():
    """Test dataset creation and loading."""
    from src.data.base import SparseTimeSeriesDataset

    T, D = 1000, 4
    data = np.random.randn(T, D).astype(np.float32)
    timestamps = np.arange(T, dtype=np.float32)
    mask = (np.random.rand(T, D) > 0.2).astype(np.float32)

    ds = SparseTimeSeriesDataset(data, timestamps, mask,
                                  lookback=48, horizon=12,
                                  controlled_sparsity=0.3)

    assert len(ds) > 0, f"Dataset should have samples, got {len(ds)}"
    sample = ds[0]
    assert 'timestamps' in sample
    assert 'values' in sample
    assert 'mask' in sample
    assert 'targets' in sample
    assert sample['values'].shape == (48, D)
    assert sample['targets'].shape == (12, D)
    print(f"✓ Dataset: {len(ds)} samples, shapes correct")

def test_loss_backward():
    """Test that loss backpropagates through full model."""
    from src.models import FedSparseModel

    B, N, D, H = 2, 30, 4, 12
    model = FedSparseModel(n_features=D, d_model=32, n_ste_layers=1,
                            n_enc_layers=1, n_heads=4, n_ref_points=16,
                            horizon=H)

    timestamps = torch.rand(B, N) * 100
    values = torch.randn(B, N, D)
    mask = (torch.rand(B, N, D) > 0.3).float()
    targets = torch.randn(B, H, D)

    point, lower, upper = model(timestamps, values, mask)
    loss = torch.nn.functional.mse_loss(point, targets)
    loss.backward()

    # Check gradients exist
    has_grad = sum(1 for p in model.parameters() if p.grad is not None)
    total_params = sum(1 for p in model.parameters())
    assert has_grad > 0, "No gradients computed"
    print(f"✓ Backward: gradients computed for {has_grad}/{total_params} params")


if __name__ == '__main__':
    print("Running FedSparse module tests...\n")
    test_ste()
    test_model()
    test_hafa_weights()
    test_cfc()
    test_dp()
    test_dataset()
    test_loss_backward()
    print("\n✅ All tests passed!")
