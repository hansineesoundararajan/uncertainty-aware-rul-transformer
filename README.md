# UDT-CAL: Uncertainty-Aware RUL Prediction for Turbofan Engines

This project presents a calibrated uncertainty-aware deep learning framework for Remaining Useful Life (RUL) prediction using the NASA C-MAPSS turbofan engine dataset.

The model combines CNN-based feature extraction with a multi-head Transformer encoder and integrates uncertainty calibration techniques for reliable predictive maintenance.

## Overview

The framework:
- Predicts RUL from multivariate sensor time-series data
- Uses Squeeze-and-Excitation (SE) attention for sensor-wise feature weighting
- Mitigates sigma collapse using variance-floor regularization and log-variance clamping
- Produces calibrated 95% prediction intervals using MC Dropout and temperature scaling
- Demonstrates the impact of calibration data leakage and introduces a leakage-free calibration strategy

## Repository Structure

```text
.
├── IOT_implementation.ipynb   # Main training and evaluation notebook
├── requirements.txt
└── README.md
```

## Dataset

- Dataset: NASA C-MAPSS
- Subsets: FD001, FD002, FD003, FD004
- Features: 21 sensors (7 constant sensors removed, resulting in 14 features)
- Preprocessing:
  - Z-score normalization
  - Sliding window length: 30
  - RUL cap: 125 cycles

Download the dataset from the NASA Prognostics Repository:
https://www.nasa.gov/content/prognostics-center-of-excellence-data-set-repository

Place all dataset `.txt` files inside a `data/` directory before execution.

## Model Components

- CNN Feature Extractor
- Multi-head Transformer Encoder
- Squeeze-and-Excitation Sensor Attention
- Health Indicator Auxiliary Head
- MC Dropout Ensemble
- Temperature Scaling for Calibration

## Training Techniques

- Asymmetric Gaussian Negative Log-Likelihood Loss
- Variance-floor Regularization
- Log-variance Clamping
- Leakage-free Calibration Strategy

## Results

| Subset | RMSE | NASA Score | PICP (%) | MPIW |
|--------|------|-------------|-----------|------|
| FD001 | 14.28 | 281 | 95.0 | 48.4 |
| FD002 | 29.06 | 14090 | 81.5 | 58.7 |
| FD003 | 14.64 | 436 | 94.0 | 46.8 |
| FD004 | 28.26 | 7478 | 69.4 | 43.8 |

Critical-zone RMSE (RUL ≤ 30 cycles):
- FD001: 2.99
- FD002: 3.83
- FD003: 2.83
- FD004: 5.96

## Technologies Used

- Python
- PyTorch
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Jupyter Notebook
