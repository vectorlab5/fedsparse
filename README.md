# FedSparse

Federated learning framework for sparse and irregular time series forecasting, with optional calibration and privacy mechanisms.

## Project Structure

```
code/
├── configs/           # YAML experiment configs
│   ├── default.yaml
│   ├── ashrae.yaml
│   ├── beijing_aq.yaml
│   ├── cmapss.yaml
│   └── ausgrid.yaml
├── src/
│   ├── models/        # Neural network modules
│   │   ├── ste.py     # Sparse-Temporal Encoding
│   │   ├── forecaster.py  # Transformer encoder + forecasting head
│   │   └── fedsparse_model.py  # Combined model
│   ├── data/          # Dataset loaders & preprocessing
│   │   ├── base.py    # Base sparse TS dataset
│   │   ├── ashrae.py
│   │   ├── beijing_aq.py
│   │   ├── cmapss.py
│   │   └── ausgrid.py
│   ├── federated/     # FL algorithms
│   │   ├── server.py  # Server aggregation (HAFA)
│   │   ├── client.py  # Client training loop
│   │   ├── fedavg.py  # FedAvg baseline
│   │   └── scaffold.py # SCAFFOLD baseline
│   ├── calibration/   # Conformal prediction
│   │   └── cfc.py     # Conformal Federated Calibration
│   ├── privacy/       # Differential privacy
│   │   └── dp.py      # Gaussian mechanism + simple privacy accounting
│   └── utils/
│       ├── metrics.py # MAE, RMSE, CRPS, coverage, MPIW, IS
│       ├── logging.py # TensorBoard + CSV logging
│       └── seed.py    # Reproducibility
├── scripts/
│   ├── train.py       # Main federated training script
│   ├── evaluate.py    # Evaluation & result generation
│   └── run_all.py     # Run all experiments
├── tests/
│   └── test_modules.py
├── requirements.txt
└── README.md
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run single experiment
python scripts/train.py --config configs/ashrae.yaml

# Run all experiments
python scripts/run_all.py

# Evaluate and generate tables
python scripts/evaluate.py --results_dir results/
```

## Mathematical Mapping

| Symbol | Code Variable | Module |
|---|---|---|
| PE(t, 2j) | `TimestampPE.forward()` | `ste.py` |
| τ_j | `self.log_freqs` (learnable) | `ste.py` |
| W_x, W_m | `self.value_proj`, `self.mask_proj` | `ste.py` |
| B^(ℓ) | `self.miss_bias` | `ste.py` |
| Z_k | `ste_output` | `ste.py` |
| φ(s, ρ) | `quality_modifier()` | `server.py` |
| w_k | `client_weights` | `server.py` |
| c_k | `control_variates` | `server.py` |
| S_{k,j} | `nonconformity_scores` | `cfc.py` |
| q̂_{1-α} | `global_quantile` | `cfc.py` |
| σ_DP | `dp_noise_scale` | `dp.py` |
