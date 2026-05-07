# Inductive Bias Analysis of Deep Learning Architectures for Seismic Phase Picking

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange)](https://pytorch.org/)
[![SeisBench](https://img.shields.io/badge/SeisBench-latest-green)](https://github.com/seisbench/seisbench)
[![Platform](https://img.shields.io/badge/Platform-Kaggle%20%7C%20Colab-lightgrey)](https://www.kaggle.com/)

A systematic empirical study comparing the inductive biases of six deep learning architectures for automated seismic P- and S-wave arrival picking. The codebase covers end-to-end training, scaling law analysis, 5-fold cross-validation, and rigorous statistical testing (Wilcoxon signed-rank + bootstrap confidence intervals).

> Originally developed as a Google Colab notebook and adapted for Kaggle GPU environments.

---

## Table of Contents

- [Background](#background)
- [Architectures Compared](#architectures-compared)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Dependencies](#dependencies)
- [Quick Start](#quick-start)
- [Experiment Design](#experiment-design)
  - [Scaling Law Analysis](#scaling-law-analysis)
  - [K-Fold Cross-Validation](#k-fold-cross-validation)
  - [Ablation Study](#ablation-study)
- [Key Classes and Functions](#key-classes-and-functions)
- [Outputs](#outputs)
- [Statistical Testing](#statistical-testing)
- [Configuration](#configuration)
- [Citation](#citation)

---

## Background

Seismic phase picking — detecting the precise arrival times of P- and S-waves from three-component (3C) seismograms — is a critical step in earthquake monitoring and location. Different neural architectures impose different inductive biases: CNNs assume local feature extraction, LSTMs assume sequential temporal dependencies, and Transformers assume global self-attention. This study asks: **which inductive bias is most suitable for seismic phase picking, and how does this interact with the amount of available training data?**

---

## Architectures Compared

| Model | Class | Description |
|---|---|---|
| **LSTM** | `SeismicLSTM` (early) | Unidirectional 2-layer LSTM; pure sequential inductive bias |
| **BiLSTM** | `SeismicLSTM` (bidirectional) | Bidirectional version; reads waveform in both temporal directions |
| **Transformer** | `SeismicTransformer` | 6-layer encoder with sinusoidal positional encoding; global attention |
| **CNN-LSTM** | `SeismicCNNLSTM` | CNN encoder (local feature extraction) + BiLSTM temporal modeling |
| **PhaseNet** | `sbm.PhaseNet` | Pre-implemented baseline from SeisBench (U-Net style) |
| **EQTransformer** | `sbm.EQTransformer` | Pre-implemented baseline from SeisBench (attention + LSTM) |

**Ablation variants** (same API, structural modification only):

| Variant | Class | What is removed |
|---|---|---|
| **CNN-only** | `SeismicCNN` | LSTM removed; CNN encoder output fed directly to detection heads |
| **LSTM-only (ablation)** | `SeismicLSTM` (late definition) | CNN encoder replaced by a pointwise Conv1d projection (kernel=1); isolates temporal recurrence without local feature extraction |

All models share a unified output format: `{"P": Tensor(B,T), "S": Tensor(B,T), "N": Tensor(B,T)}`, making them interchangeable in training and evaluation pipelines.

---

## Dataset

**STEAD** (STanford EArthquake Dataset), Chunk 2

- **HDF5 waveforms**: `/kaggle/input/datasets/alextitu/stead-chunk-2/chunk2.hdf5`
- **Metadata CSV**: `/kaggle/input/datasets/alextitu/stead-chunk-2/chunk2.csv`
- **Waveform format**: 3-component seismograms (E, N, Z), 6000 samples at 100 Hz (60 s)
- **Labels**: Gaussian or triangular probability curves centered at the annotated P/S arrival samples

The script performs EDA on the dataset (histograms, correlation heatmaps, category distributions, and a waveform+spectrogram+PSD plot) before training.

---

## Project Structure

```
inductive_bias_test_final.py
│
├── EDA & Visualization
│   ├── Histogram of numeric features
│   ├── Correlation heatmap
│   ├── Categorical distributions
│   └── Waveform / spectrogram / PSD plot
│
├── Model Classes
│   ├── SeismicLSTM          (unidirectional)
│   ├── SeismicLSTM          (bidirectional)
│   ├── SeismicTransformer   + PositionalEncoding
│   ├── SeismicCNNLSTM
│   ├── SeismicCNN           (ablation: no LSTM)
│   └── SeismicLSTM          (ablation: no CNN encoder)
│
├── Dataset
│   └── SeismicDataset       (RAM preload, tensor cache, windowing, Gaussian/triangular labels)
│
├── Training Infrastructure
│   ├── MetricCollector      (per-batch precision / recall / F1 / residual tracking)
│   ├── EarlyStopping
│   ├── train_model          (Adam + ReduceLROnPlateau + gradient clipping)
│   ├── predict_arrivals
│   └── visualize_predictions
│
├── Experiment 1: Scaling Laws
│   ├── run_scaling_experiment
│   ├── fit_power_law        (L(D) = a·D^{-b} + c)
│   ├── find_knee_point
│   └── analyze_scaling_laws
│
└── Experiment 2: K-Fold + Statistics
    ├── 5-fold cross-validation per model
    ├── _wilcoxon_from_residuals
    └── _bootstrap_from_residuals
```

---

## Dependencies

```bash
pip install seisbench
pip install xdas
```

Standard scientific stack also required:

```bash
pip install torch numpy pandas matplotlib seaborn scipy scikit-learn h5py tqdm
```

---

## Quick Start

### 1. Set Up the Dataset on Kaggle

Add the STEAD Chunk 2 dataset to your Kaggle notebook:

```
https://www.kaggle.com/datasets/alextitu/stead-chunk-2
```

It will be available at `/kaggle/input/datasets/alextitu/stead-chunk-2/`.

### 2. Install Dependencies

```python
!pip install seisbench xdas
```

### 3. Run the Notebook/Script

Execute cells sequentially. The script will:

1. Load and visualize the STEAD dataset.
2. Build all model instances.
3. Run the **scaling law experiment** across 6 dataset fractions.
4. Run **5-fold cross-validation** for each model.
5. Apply **Wilcoxon signed-rank tests** and **bootstrap CI** on pooled residuals.
6. Save all figures and results to disk.

---

## Experiment Design

### Scaling Law Analysis

Trains every model on progressively larger subsets of the dataset to estimate how performance scales with data size.

**Dataset fractions tested**: `[0.002, 0.005, 0.01, 0.02, 0.05, 0.1]`

A **power-law** curve is then fitted to each model's (dataset size, validation loss) pairs:

```
L(D) = a · D^(-b) + c
```

where:
- `a` — scaling coefficient
- `b` — exponent (decay rate with more data; higher = benefits more from data)
- `c` — irreducible loss (theoretical lower bound)

A **knee point** is identified as the dataset size where marginal loss reduction falls below 1% of the total loss range. This represents the optimal training size for each architecture.

**Outputs**: `scaling_laws.png`, `scaling_laws_results.json`

### K-Fold Cross-Validation

5-fold stratified cross-validation on a 3,000-sample subset of STEAD, run independently for each model.

| Parameter | Value |
|---|---|
| Folds (`N_SPLITS`) | 5 |
| Samples | 3,000 (randomly drawn) |
| Batch size | 32 |
| Epochs (max) | 50 |
| Learning rate | 1e-3 |
| Optimizer | Adam |
| Scheduler | ReduceLROnPlateau (patience=5, factor=0.5) |
| Early stopping | patience=10, min_delta=1e-4 |
| Loss | Binary Cross-Entropy |
| Tolerance for F1 | ±50 samples (0.5 s at 100 Hz) |

Within each fold, 10% of the train+val set is reserved for validation. The best checkpoint per fold (lowest val loss) is loaded for test inference.

**Evaluated models** (each run as a separate loop): LSTM, BiLSTM, Transformer, CNN-LSTM, PhaseNet, EQTransformer, CNN (ablation), LSTM ablation.

### Ablation Study

Two controlled ablations of `SeismicCNNLSTM` are included to isolate the contribution of each component:

- **CNN-only** (`SeismicCNN`): CNN encoder (Conv1d + BN + ReLU) feeds directly into detection heads, bypassing the LSTM. Tests whether local spectral feature extraction alone suffices.
- **LSTM-only** (`SeismicLSTM` ablation): CNN encoder is replaced by a pointwise projection (Conv1d, kernel=1), preserving input dimensionality without any convolutional local receptive field. Tests whether temporal recurrence alone suffices.

Both ablations use the **identical API and detection heads** as `SeismicCNNLSTM`, ensuring fair comparison.

---

## Key Classes and Functions

### `SeismicDataset`

A high-performance PyTorch `Dataset` with two-level caching:

```python
dataset = SeismicDataset(
    h5_file          = h5py.File("chunk2.hdf5", "r"),
    signal_list      = signal_names,
    label_type       = "gaussian",     # "gaussian" | "triangular"
    sigma            = 30,             # Gaussian width (samples)
    in_samples       = 6000,           # output sequence length
    window_strategy  = "start",        # "start" | "center_p" | "random"
    preload_ram      = False,
    precache_tensors = True,
)
```

Input/output shapes: `x → (3, T)`, `y → {"P": (T,), "S": (T,), "N": (T,)}`.

### `MetricCollector`

Tracks per-batch metrics during training and inference:

- Arrival residuals (seconds), precision, recall, F1 per phase
- MSE, MAE, STD of residuals
- Inference timing
- Arrival time lists for post-hoc statistical testing

### `train_model`

```python
train_losses, val_losses = train_model(
    model, train_loader, val_loader,
    metrics_collector,
    num_epochs     = 50,
    lr             = 1e-3,
    device         = device,
    es_patience    = 10,
    save_best_path = "best_model.pt",
)
```

Includes gradient clipping (`max_norm=1.0`) and automatic best-checkpoint saving.

### `run_scaling_experiment`

```python
results = run_scaling_experiment(
    model_configs     = {"LSTM": lstm_model, "CNN-LSTM": clstm_model, ...},
    full_dataset      = dataset,
    dataset_fractions = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1],
    num_epochs        = 10,
    device            = device,
)
```

Returns a dict of `{"model_name": {"sizes": [...], "val_losses": [...]}}`.

---

## Outputs

| File | Description |
|---|---|
| `scaling_laws.png` | Power-law fit curves + knee point scatter plot |
| `scaling_laws_results.json` | Raw scaling experiment data + fitted parameters |
| `{model}_fold{n}.pt` | Best model checkpoint per fold |
| `{model}_fold{n}_example.png` | Waveform + P/S probability prediction plot for 3 test examples |
| `histogram.png` | Feature distribution histograms |
| `co_rel.png` | Correlation heatmap |
| `waveform_spectrogram_plot.png` | Waveform, spectrogram, and PSD of a sample trace |

---

## Statistical Testing

After pooling residuals across all 5 folds, two statistical tests are applied per model and per phase (P, S):

### Wilcoxon Signed-Rank Test

Tests whether the median residual (predicted − true arrival, in seconds) is significantly different from zero. A significant result (`p < 0.05`) indicates **systematic bias** in the picker.

```python
_wilcoxon_from_residuals(p_residuals, s_residuals, model_name="LSTM")
```

### Bootstrap Confidence Interval

Estimates the 95% CI of the median residual via 10,000 bootstrap resamples. If the CI contains zero, there is no evidence of systematic bias.

```python
_bootstrap_from_residuals(p_residuals, s_residuals, model_name="LSTM")
```

---

## Configuration

Key hyperparameters are defined at the top of the experiment sections:

```python
N_SPLITS   = 5      # number of cross-validation folds
BATCH_SIZE = 32
NUM_EPOCHS = 50
LR         = 1e-3
SEED       = 42
```

Model-specific hyperparameters (shared across architectures for fair comparison):

```python
cfg = dict(
    input_size    = 3,
    cnn_channels  = (32, 64, 128),
    kernel_size   = 7,
    hidden_size   = 64,
    num_layers    = 2,
    dropout       = 0.2,
    bidirectional = True,
    in_samples    = 6000,
)
```

---

## Citation

If you use this code in your research, please cite the relevant datasets and frameworks:

- **STEAD**: Mousavi, S. M., et al. (2019). *STanford EArthquake Dataset (STEAD): A global data set of seismic signals for AI.* IEEE Access.
- **SeisBench**: Woollam, J., et al. (2022). *SeisBench — A toolbox for machine learning in seismology.* Seismological Research Letters.
- **PhaseNet**: Zhu, W., & Beroza, G. C. (2019). *PhaseNet: A deep-neural-network-based seismic arrival-time picking method.* Geophysical Journal International.
- **EQTransformer**: Mousavi, S. M., et al. (2020). *Earthquake transformer — an attentive deep-learning model for simultaneous earthquake detection and phase picking.* Nature Communications.