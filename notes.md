# DECODE Testing & Evaluation Framework — Meeting Notes

## 1. High-Level Repository Structure

- **`configs.yaml`**: Central configuration (folder paths, 5-feature threshold for AE, Optuna trials/patience, default hyperparameters, and synthetic dataset sizes per dimension).
- **`run_scripts.sh`**: Master bash script executing the two main pipelines sequentially across seeds and datasets.
- **`src/decode_comparison/`**: Core Python package containing:
  - `mixed_ae.py`: Mixed-data Autoencoder (MSE for continuous + One-Hot/Cross-Entropy for categorical).
  - `ess.py`: Empty Space Search (ESS) and Sobol quasi-random sampling.
  - `eval.py`: Performance, XAI fidelity, zone, boundary, and reconstruction metrics.
  - `opt/`: Optuna hyperparameter tuning classes (`OptBaseline`, `OptAEMixed`, `OptDECODE`).
  - `tree_surrogates/`: Unified wrapper (`fit_surrogates.py`) and implementations (`bat.py`, `alpa.py`) for surrogate fitting and tree complexity extraction.
- **`scripts/`**: Execution scripts split into setup/auxiliary scripts, `run_framework/`, and `evaluate_framework/`.
- **`others/` & `notebooks/`**: Standalone experiments (splitting criteria analysis, scalability/runtime tests, real use case) and Jupyter notebooks (`01` to `07`) for visualising results.

---

## 2. Auxiliary & Setup Scripts (`scripts/`)

- **`_define_datasets.py`**: Filters the PMLB benchmark suite (`task == classification`, $\le 5$ classes, $\ge 1$ continuous feature, excluding deprecated/GAMETES) + `real_use_case`. Flags datasets with $>5$ features into `data/require_encoding.yaml`.
- **`_clear_folders.py`**: Utility to safely wipe generated folders (`models`, `results`, `optimisations`, `logs`) while protecting core metadata and source files.
- **`_fit_baselines.py` / `_fit_ae.py`**: Standalone helper scripts to re-fit black-box models or autoencoders using already-optimised hyperparameters without re-running Optuna.

---

## 3. Pipeline 1: Training & Preparation (`scripts/run_framework/`)

1. **`01_pre_process.py` — Unified Data Pre-processing**
   - Loads raw dataset (PMLB or `real_use_case`), drops NaNs.
   - Identifies feature types (`C` if integer with $\le 10$ unique values, else `N`).
   - Label-encodes targets and categorical features; performs stratified 80/20 train-test split.
   - Fits `StandardScaler` **only** on continuous features (`trainX`). Saves `data.npz`, `scaler.pkl`, and `info.yaml`.

2. **`02_baseline_opt.py` — Black-Box Model Optimisation & Fitting**
   - Tunes 6 black-box models (`rf`, `mlp`, `svm`, `knn`, `logreg`, `gaussian`) via Optuna (10 trials, maximising validation **MCC** on a 90/10 split of `trainX`).
   - Fits best models on full `trainX_scaled`, saves `.joblib` models, and logs test set performance (`results/baseline_metrics/`).

3. **`03_ae_opt.py` — Mixed Autoencoder Optimisation (High-Dim Datasets)**
   - Runs **only** if features $> 5$ (listed in `require_encoding.yaml`).
   - Compresses input space to a **5D latent space** (`latent_dim = 5`).
   - Optuna tunes hidden layer architecture, activation, dropout, L2 reg, learning rate, and batch size.
   - Objective: Minimises **MSE** (purely numerical) or **Gower distance reconstruction loss** (mixed-type). Saves `autoencoder.keras`.

4. **`04_expanded_set_gen.py` — Synthetic Dataset Generation (ESS & Sobol)**
   - Generates 3 synthetic sets per dataset/seed:
     - `ess_opt`: Smaller ESS set (seed + 1) to tune DECODE hyperparameters.
     - `ess_fit`: Larger ESS set to train the final DECODE surrogate.
     - `sobol_test`: Quasi-random Sobol sequence for uniform out-of-distribution / domain testing.
   - **Dimensionality scaling** (`configs.yaml`):
     - 2D: `ess_fit=1000`, `ess_opt=500`, `sobol=500`
     - 3D: `ess_fit=2000`, `ess_opt=1000`, `sobol=1000`
     - 4D: `ess_fit=4000`, `ess_opt=2000`, `sobol=2000`
     - 5D (or AE latent space): `ess_fit=8000`, `ess_opt=2000`, `sobol=4000`
   - If AE is used, sampling happens directly in the **5D latent space** and is later decoded back to original feature space.

5. **`05_decode_opt.py` — DECODE Hyperparameter Optimisation**
   - Decodes `ess_opt` (if AE was used) and labels it with black-box class predictions and probabilities (`y_prob`).
   - Optuna tunes DECODE on an 80/20 split of `ess_opt` to maximise **Fidelity** (tie-breaking by shallower `actual_depth`):
     - `max_depth` (2–10), `imp_threshold`, `min_samples_split_ratio`, `min_impurity_decrease`.
     - `criterium`: Hard (`gini`, `log_loss`), Soft (`soft_gini`, `soft_log_loss`, `mutual_info`, `js`, `brier`), and Hybrid tuples with `alpha` weighting.

---

## 4. Pipeline 2: Evaluation Framework (`scripts/evaluate_framework/`)

1. **`01_ae_reconstruction.py` — Autoencoder Quality Check**
   - Evaluates AE reconstruction on `testX` (`MAE`, `MSE`, `RMSE`, `R2`).
   - Checks **Classifier Alignment**: compares black-box accuracy and fidelity on original `testX` vs. AE-reconstructed `testX` to verify that latent compression preserves black-box decision boundaries.

2. **`02_overall_testing.py` — Comprehensive Surrogate Benchmarking**
   - **Surrogates Compared**:
     - **DECODE variants** (trained on `ess_fit` + black-box probabilities):
       - `decode`: Fixed comparable depth (`max_depth=7`, hybrid `('log_loss', 'brier')`).
       - `decode_opt`: Uses Optuna-tuned hyperparameters from step `05`, plus post-hoc pruned variants (`decode_opt_pruned_3`, `_5`, `_7`).
       - `decode_unl`: Unconstrained tree (`max_depth=25`, `imp_threshold=1e-8`).
     - **Competitors** (trained on `trainX`, depth-matched to 7 where applicable):
       - `dt` (Standard CART), `trepan`, `bat` (Born-Again Trees), `alpa`, and `prelim` (`kde`, `unif`, `gmm`, `smote`).
   - **Execution Safeguards**: Runs each surrogate fit inside an isolated process with a **600s (10 min) timeout**, tracking timeouts and errors in `counters.json`.
   - **6 Evaluation Suites Stored (`results/comparative_testing/`)**:
     1. **`real_perf_metrics.csv`**: Surrogate vs. true test labels (`accuracy`, `f1`, `precision`, `recall`, `mcc`, `fit_time`).
     2. **`real_xai_metrics.csv`**: Surrogate vs. black-box on real test set (`fidelity`, `correctness`, `kappa`, `jaccard`).
     3. **`sobol_xai_metrics.csv`**: Global domain fidelity on uniform `sobol_test` samples.
     4. **`neighbour_fid_metrics.csv`**: **Decision Boundary Fidelity** — filters `sobol_test` using 10-NN (Euclidean or Gower) for points where $\ge 2$ classes have $\ge 20\%$ neighbour support, measuring fidelity/Kappa/Jaccard near boundaries.
     5. **`zone_fid_metrics.csv`**: **Out-of-Distribution / Zone Fidelity** — partitions `sobol_test` into 5 quantile zones (`zone_0` to `zone_4`) by distance to the 5th-nearest training point, measuring how fidelity degrades away from training data.
     6. **`complexity_metrics.csv`**: Interpretability metrics (`n_internal_nodes`, `n_leaves`, `total_nodes`, `max_depth`, `avg_rule_length`, and total training instances).

---

## 5. Quick Environment Setup Reference

```bash
pip install -r requirements.txt
pip install -e .

# Specific surrogate libraries
python -m pip install git+https://github.com/Arzik1987/prelim.git
python -m pip install git+https://github.com/AImenes/TREPAN.git
python -m pip install git+https://github.com/zemaria2000/decode.git
```
