# DECODE Comparison Framework

[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Framework: DECODE](https://img.shields.io/badge/XAI-DECODE-green.svg)](https://github.com/zemaria2000/decode)

A modular, reproducible research and benchmarking framework for **DECODE** (Decision Tree Explanations via Compact Optimization and Domain Exploration) and competitive tree-based surrogate explainability methods across diverse tabular datasets.

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Framework Architecture](#framework-architecture)
- [Repository Structure](#repository-structure)
- [Installation & Environment Setup](#installation--environment-setup)
- [Pipeline Workflow](#pipeline-workflow)
  - [1. Data Pre-processing](#1-data-pre-processing)
  - [2. Black-Box Optimization](#2-black-box-optimization)
  - [3. Autoencoder Optimization & Training](#3-autoencoder-optimization--training)
  - [4. Expanded Dataset Generation (ESS & Sobol)](#4-expanded-dataset-generation-ess--sobol)
  - [5. DECODE Optimization](#5-decode-optimization)
  - [6. Evaluation & Comparative Testing](#6-evaluation--comparative-testing)
- [Standalone Experiments](#standalone-experiments)
  - [Splitting Criteria Analysis](#splitting-criteria-analysis)
  - [Framework Processing Times & Scalability](#framework-processing-times--scalability)
- [Configuration (`configs.yaml`)](#configuration-configsyaml)
- [Analysis Notebooks](#analysis-notebooks)
- [Evaluation Metrics](#evaluation-metrics)

---

## Overview

Interpreting black-box machine learning models via global white-box tree surrogates often suffers from two fundamental limitations:
1. Standard decision tree induction algorithms (e.g., CART) rely solely on empirical data points, leaving large regions of the input space under-constrained (out-of-distribution vulnerability).
2. Hard-label tree splitting ignores rich prediction confidence scores (soft probabilities) emitted by black-box teachers.

The **DECODE** framework addresses these challenges by:
- Generating dense, boundary-focused exploratory samples using **Empty Space Search (ESS)**.
- Compressing high-dimensional mixed-type datasets using **custom Mixed-Data Autoencoders**.
- Training Numba-accelerated classification trees using **soft-label and hybrid splitting criteria** (Soft Gini, Soft Log-Loss, Brier, Mutual Information, JS/KL divergence).

This repository provides an automated experimental harness that evaluates DECODE against existing global and local tree surrogate methods across a curated suite of PMLB and synthetic tabular benchmarks.

---

## Key Features

- **Surrogate Methods Tested**:
  - `DECODE` / `DECODE-OPT` / `DECODE-UNL` (adaptive, soft/hybrid criteria, depth-pruned variants)
  - `DT` (Standard Decision Tree on original or expanded data)
  - `PRELIM` (KDE, Uniform, SMOTE, GMM sample generation strategies)
  - `TREPAN` (Tree Extraction from Trained Neural Networks / Black-Boxes)
  - `BAT` (Born-Again Trees)
  - `ALPA` (Active Learning-based Partitioning Algorithm)
- **Black-Box Models Supported**:
  - Random Forest (`rf`), Multi-Layer Perceptron (`mlp`), Support Vector Machine (`svm`), $k$-Nearest Neighbors (`knn`), Logistic Regression (`logreg`), Gaussian Naive Bayes (`gaussian`).
- **Mixed-Data Autoencoders**:
  - Neural architecture handling numerical features (MSE loss) and categorical features (one-hot encoding with Categorical Cross-Entropy) simultaneously, optimized via Optuna using Gower distance reconstruction loss.
- **Multi-Zone XAI Evaluation**:
  - Real test set performance & fidelity (Accuracy, F1, MCC, Cohen's $\kappa$, Correctness, Jaccard similarity).
  - Uniform domain fidelity on quasi-random Sobol sequence samples.
  - Decision boundary neighbourhood fidelity ($k$-NN margin testing).
  - Concentric distance-zone fidelity (measuring robustness against domain shift).
  - Tree complexity profiling (node count, leaf count, max depth, average decision rule length).

---

## Framework Architecture

```mermaid
flowchart TD
    A["Raw Dataset (PMLB / Synthetic)"] --> B["01_pre_process.py<br/>(Clean, Encode, Scaler Fit)"]
    B --> C["02_baseline_opt.py<br/>(Fit Black-Box Models: RF, MLP, SVM, ...)"]
    B --> D{"Features > 5?"}
    D -- Yes --> E["03_ae_opt.py<br/>(Train Mixed Autoencoder to 5D Latent)"]
    D -- No --> F["Direct Feature Space"]
    E --> G["04_expanded_set_gen.py<br/>(ESS Sampling & Sobol Sequences)"]
    F --> G
    C --> H["05_decode_opt.py<br/>(Tune DECODE Hyperparameters on ess_opt)"]
    G --> H
    G --> I["02_overall_testing.py<br/>(Fit & Evaluate All Surrogates on ess_fit)"]
    C --> I
    H --> I
    I --> J["Results & Analysis Notebooks<br/>(Fidelity, Boundary, Complexity, Timing)"]
```

---

## Repository Structure

```
├── configs.yaml                 # Central configuration for paths, hyperparams, and sizes
├── run_scripts.sh               # Master execution bash script for pipeline runs
├── pyproject.toml               # Package build configuration for decode_comparison
├── requirements.txt             # Python package dependencies
├── data/                        # Datasets, preprocessed partitions, info metadata
│   ├── final_datasets.yaml      # Final active datasets list
│   └── require_encoding.yaml    # Datasets requiring autoencoder dimensionality reduction
├── src/decode_comparison/       # Core framework library
│   ├── mixed_ae.py              # Mixed-data continuous/categorical autoencoder
│   ├── ess.py                   # Empty Space Search (ESS) & Sobol sampling interfaces
│   ├── eval.py                  # Fidelity, zone, boundary, and complexity evaluation metrics
│   ├── utils.py                 # Data loading, black-box loaders, batch predict, loggers
│   ├── opt/                     # Optuna hyperparameter optimization modules
│   │   ├── baseline_opt.py      # Black-box model optimization
│   │   ├── ae_opt_mixed.py      # Mixed autoencoder optimization
│   │   └── decode_opt.py        # DECODE tree hyperparameter optimization
│   └── tree_surrogates/         # Adapters for surrogate model fitting
│       ├── fit_surrogates.py    # Unified surrogate interface & complexity extraction
│       ├── bat.py               # Born-Again Tree implementation
│       └── alpa.py              # ALPA surrogate implementation
├── scripts/
│   ├── run_framework/           # End-to-end framework execution steps (01 to 05)
│   └── evaluate_framework/      # Post-training evaluation and testing scripts
├── others/                      # Focused benchmarking and research experiment scripts
│   ├── prnn_synth_criteria_analysis.py # Soft vs. hard criteria analysis & 2D decision boundary plots
│   ├── process_times_test.py    # Runtime benchmark across 4 scenarios & expanded sizes (1k-100k)
│   └── process_times.md         # Benchmark specifications
└── notebooks/                   # Jupyter analysis & visualization notebooks (01 to 07)
```

---

## Installation & Environment Setup

### 1. Prerequisites
- Linux OS (recommended: Ubuntu 22.04+ or equivalent)
- Conda / Mamba environment manager
- Python 3.13 (or 3.11/3.12 compatible with TensorFlow 2.20 / Keras 3)

### 2. Create and Activate Environment
```bash
conda create -n decode_tests python=3.13 -y
conda activate decode_tests
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
pip install -e .
```

### 4. Install Surrogate Dependencies from Git
```bash
python -m pip install git+https://github.com/zemaria2000/decode.git
python -m pip install git+https://github.com/Arzik1987/prelim.git
python -m pip install git+https://github.com/AImenes/TREPAN.git
```

---

## Pipeline Workflow

The experimental pipeline can be run sequentially for a set of datasets and random seeds using [`run_scripts.sh`](run_scripts.sh) or individual Python scripts:

### 1. Data Pre-processing
Downloads tabular datasets from PMLB, encodes categorical/target variables, handles missing records, and saves standard-scaled splits and metadata:
```bash
python scripts/run_framework/01_pre_process.py -s 29 -d iris prnn_synth cloud haberman
```

### 2. Black-Box Optimization
Optimizes hyperparameter configurations for black-box models (`rf`, `mlp`, `svm`, `knn`, `logreg`, `gaussian`) and saves fitted models:
```bash
python scripts/run_framework/02_baseline_opt.py -s 29 -d iris -m rf mlp
```

### 3. Autoencoder Optimization & Training
For datasets with $>5$ features, trains a Mixed Autoencoder to compress input dimensions down to a 5-dimensional latent space:
```bash
python scripts/run_framework/03_ae_opt.py -s 29 -d cloud titanic
```

### 4. Expanded Dataset Generation (ESS & Sobol)
Generates the synthetic explanation datasets (`ess_opt` for tuning, `ess_fit` for surrogate training, and `sobol_test` for uniform domain testing):
```bash
python scripts/run_framework/04_expanded_set_gen.py -s 29 -d iris cloud
```

### 5. DECODE Optimization
Tunes DECODE parameters (max depth, splitting criteria, impurity decrease threshold, adaptivity) on `ess_opt` labelled by the target black-box model:
```bash
python scripts/run_framework/05_decode_opt.py -s 29 -d iris -m rf
```

### 6. Evaluation & Comparative Testing
Fits all surrogate models (`DECODE`, `DT`, `TREPAN`, `PRELIM`, `BAT`, `ALPA`) and computes fidelity, XAI metrics, and tree complexity:
```bash
python scripts/evaluate_framework/02_overall_testing.py -s 29 -d iris -m rf -su all
```

---

## Standalone Experiments

### Splitting Criteria Analysis
Compare hard-label, soft-label, and hybrid criteria on decision boundary fidelity and tree complexity:
```bash
python others/prnn_synth_criteria_analysis.py -m rf -s 29 --depths 3 5 7 --plot-depth 5
```
*Outputs decision boundary surface visualizations and Pareto trade-off plots to `figures/others_criteria_analysis/`.*

### Framework Processing Times & Scalability
Benchmark end-to-end execution times across 4 scenarios (`num_4d`, `mixed_4d`, `num_20d`, `mixed_20d`) and expanded sample sizes (`1k`, `5k`, `25k`, `100k`):
```bash
# Run full benchmark
python others/process_times_test.py

# Multi-seed run with aggregation
python others/process_times_test.py --seeds 29 43 61 79 97
```
*Outputs raw timings, summary statistics, and scaling plots to `results/others_process_times/` and `figures/others_process_times/`.*

---

## Configuration (`configs.yaml`)

Key options controlled in [`configs.yaml`](configs.yaml):

```yaml
folders:
  data: 'data'
  models: 'models'
  optimisations: 'optimisations'
  results: 'results'
  figures: 'figures'
  logs: 'logs'

general:
  feature_threshold: 5        # Features threshold before activating autoencoder reduction
  back_sample_split: 0.01     # Default background sample ratio for ESS sampling

ae:
  hyperparams:
    hidden_layers: [16, 8]
    latent_dim: 5
    activation: 'leaky_relu'
  fitting:
    epochs: 10
    batch_size: 32

decode:
  base_hyperparams:
    max_depth: 20
    adaptive: True
    criterium: 'soft_log_loss'
```

---

## Analysis Notebooks

The `notebooks/` directory contains structured analysis workflows:

| Notebook | Focus |
|---|---|
| `01_ae_reconstruction.ipynb` | Autoencoder latent compression and feature reconstruction error |
| `02_baseline_model_performance.ipynb` | Black-box model test accuracy, precision, recall, and F1 |
| `03_performance_xai_metrics.ipynb` | Surrogate global fidelity, Cohen's $\kappa$, correctness, and Jaccard similarity |
| `04_zone_fidelity_test.ipynb` | Surrogate robustness across concentric distance zones away from empirical data |
| `05_boundary_test.ipynb` | Local fidelity along decision boundaries ($k$-NN margin evaluation) |
| `06_tree_complexity.ipynb` | Interpretability analysis: leaf count, depth, and average rule length |
| `07_timeout_errors_process_times.ipynb` | Surrogate training wall-clock times, timeout frequencies, and scalability |

---

## Evaluation Metrics

- **Global Test Fidelity**:
  $$\text{Fidelity}(f, g) = \frac{1}{N} \sum_{i=1}^N \mathbb{I}\left(f(x_i) = g(x_i)\right)$$
- **Correctness**:
  $$\text{Correctness}(g, y) = \frac{1}{N} \sum_{i=1}^N \mathbb{I}\left(g(x_i) = y_i\right)$$
- **Jaccard Similarity**: Intersection-over-union of predicted class sets between black-box $f$ and surrogate $g$.
- **Decision Boundary Neighbourhood Fidelity**: Local fidelity computed on samples whose $k$-nearest neighbours span multiple black-box classes.
- **Zone Fidelity**: Stratified fidelity across Euclidean distance quantiles relative to training data centroids.
- **Tree Complexity**:
  $$\text{Avg Rule Length} = \frac{1}{|\mathcal{L}|} \sum_{l \in \mathcal{L}} \text{depth}(l)$$
