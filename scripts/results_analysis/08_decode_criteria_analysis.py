"""
    Analysis of impurity criteria selected during DECODE hyperparameter optimisation
    (05_decode_opt.py) across all datasets, random seeds, and black-box models.

    Goal:
        Quantify how often each impurity criterion and criterion family
        (Hard-label vs. Soft-label vs. Mixed Hard+Soft) is selected across the
        expected 5 seeds x 6 black-box models = 30 DECODE optimisations per dataset,
        and test whether soft-label criteria surpass hard-label criteria (both in
        raw dominance and adjusted for search-space cardinality).

    Inputs:
        - optimisations/decode/<dataset>/seed_<seed>/<model>/hyperparams.yaml
        - optimisations/decode/<dataset>/seed_<seed>/<model>/opt_results.csv (optional,
          used for within-study head-to-head Soft vs. Hard trial comparison when present)
        - data/final_datasets.yaml
        - data/all_summary_stats.tsv & data/require_encoding.yaml (optional metadata)

    Outputs:
        - results/post_processing/08_decode_criteria_analysis/*.csv
        - figures/08_decode_criteria_analysis/*.pdf
"""

from __future__ import annotations

import argparse
import ast
import os
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from matplotlib.patches import Patch
from munch import Munch
from scipy.stats import binomtest, chisquare, wilcoxon

from decode_comparison.utils import load_configs

#######################################################
################# BASE CONFIGURATIONS #################
#######################################################

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
configs = load_configs()

SEEDS = [5, 29, 47, 71, 97]
model_names = dict(
    logreg="LogReg",
    gaussian="GaussianNB",
    rf="RF",
    svm="SVM",
    knn="KNN",
    mlp="MLP",
)
model_order = ["logreg", "gaussian", "rf", "svm", "knn", "mlp"]

# Canonical criteria from OptDECODE.generate_hyperparams (src/decode_comparison/opt/decode_opt.py)
HARD_CRITERIA = ["gini", "log_loss"]
SOFT_CRITERIA = ["soft_gini", "soft_log_loss", "mutual_info", "js", "brier"]
MIXED_CRITERIA = ["gini+js", "gini+mutual_info", "gini+brier"]
CANONICAL_CRITERIA = HARD_CRITERIA + SOFT_CRITERIA + MIXED_CRITERIA

CRITERION_LABELS = {
    "gini": "Gini",
    "log_loss": "Log-Loss",
    "soft_gini": "Soft Gini",
    "soft_log_loss": "Soft Log-Loss",
    "mutual_info": "Mutual Info",
    "js": "JS Div.",
    "brier": "Brier",
    "gini+js": "Gini + JS",
    "gini+mutual_info": "Gini + MI",
    "gini+brier": "Gini + Brier",
}

FAMILY_ORDER = ["hard", "soft", "mixed"]
FAMILY_LABELS = {
    "hard": "Hard-label",
    "soft": "Soft-label",
    "mixed": "Mixed (Hard + Soft)",
    "other": "Other",
}
FAMILY_SPACE_SIZE = {
    "hard": len(HARD_CRITERIA),
    "soft": len(SOFT_CRITERIA),
    "mixed": len(MIXED_CRITERIA),
}
TOTAL_SEARCH_SPACE = len(CANONICAL_CRITERIA)  # 10

# Plotting style (matches 01..07 scripts; falls back cleanly if TeX is absent)
sns.set_style("ticks")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["axes.titlesize"] = 16
plt.rcParams["axes.labelsize"] = 13
plt.rcParams["xtick.labelsize"] = 11
plt.rcParams["ytick.labelsize"] = 11
plt.rcParams["legend.fontsize"] = 11
plt.rcParams["font.size"] = 14
plt.rcParams["axes.linewidth"] = 1.0

USE_TEX = shutil.which("latex") is not None
if USE_TEX:
    plt.rcParams["text.usetex"] = True
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = "CMU"
    plt.rcParams["text.latex.preamble"] = r"\usepackage{amsmath}"
else:
    plt.rcParams["text.usetex"] = False
    plt.rcParams["font.family"] = "serif"

palettes = Munch()
palettes.blue_palette = sns.color_palette("Blues", 8)
palettes.red_palette = sns.color_palette("Reds", 8)
palettes.green_palette = sns.color_palette("Greens", 8)
palettes.grey_palette = sns.color_palette("Greys", 8)
palettes.yellow_palette = sns.color_palette("YlOrBr", 8)

FAMILY_COLORS = {
    "hard": palettes.red_palette[5],
    "soft": palettes.blue_palette[6],
    "mixed": palettes.green_palette[5],
    "other": palettes.grey_palette[5],
}

target_fig_path = PROJECT_ROOT / configs.folders.figures / "08_decode_criteria_analysis"
target_results_path = (
    PROJECT_ROOT / configs.folders.results / "post_processing" / "08_decode_criteria_analysis"
)


def _tex_escape(label: str) -> str:
    """Escape special LaTeX characters when Matplotlib TeX rendering is active."""
    if not USE_TEX:
        return str(label)
    return (
        str(label)
        .replace("\\", r"\textbackslash ")
        .replace("&", r"\&")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace(">", r"$>$")
        .replace("<", r"$<$")
    )


#######################################################
############## CRITERION NORMALIZATION ################
#######################################################


def normalize_criterium(raw) -> str:
    """
    Normalize a criterium value from hyperparams.yaml or opt_results.csv into a
    canonical string key:
      - 'gini' -> 'gini'
      - ['gini', 'brier'] or ('gini', 'brier') or \"('gini', 'brier')\" -> 'gini+brier'
    """
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return "unknown"

    val = raw
    if isinstance(val, str):
        stripped = val.strip()
        if (stripped.startswith("(") and stripped.endswith(")")) or (
            stripped.startswith("[") and stripped.endswith("]")
        ):
            try:
                val = ast.literal_eval(stripped)
            except (SyntaxError, ValueError):
                return stripped

    if isinstance(val, (list, tuple)):
        parts = [str(p).strip() for p in val if str(p).strip()]
        return "+".join(parts) if parts else "unknown"

    return str(val).strip()


def classify_criterium_family(criterium_key: str) -> str:
    """Classify a normalized criterium key into 'hard', 'soft', 'mixed', or 'other'."""
    if criterium_key in HARD_CRITERIA:
        return "hard"
    if criterium_key in SOFT_CRITERIA:
        return "soft"
    if criterium_key in MIXED_CRITERIA:
        return "mixed"

    if "+" in criterium_key:
        parts = [p.strip() for p in criterium_key.split("+")]
        has_hard = any(p in HARD_CRITERIA for p in parts)
        has_soft = any(p in SOFT_CRITERIA for p in parts)
        if has_hard and has_soft:
            return "mixed"
        if has_soft and not has_hard:
            return "soft"
        if has_hard and not has_soft:
            return "hard"

    return "other"


def format_criterion_label(criterium_key: str) -> str:
    """Human-readable label for a normalized criterium key."""
    if criterium_key in CRITERION_LABELS:
        return CRITERION_LABELS[criterium_key]
    if "+" in criterium_key:
        parts = [CRITERION_LABELS.get(p, p.replace("_", " ").title()) for p in criterium_key.split("+")]
        return " + ".join(parts)
    return criterium_key.replace("_", " ").title()


#######################################################
#################### DATA LOADING #####################
#######################################################


def load_dataset_list(
    include_datasets: list[str] | None = None,
    exclude_datasets: list[str] | None = None,
) -> list[str]:
    """Load target dataset names from data/final_datasets.yaml with optional filtering."""
    yaml_path = PROJECT_ROOT / configs.folders.data / "final_datasets.yaml"
    with open(yaml_path, "r", encoding="utf-8") as f:
        datasets = list(yaml.safe_load(f))

    if include_datasets:
        include_set = set(include_datasets)
        datasets = [d for d in datasets if d in include_set]
    if exclude_datasets:
        exclude_set = set(exclude_datasets)
        datasets = [d for d in datasets if d not in exclude_set]
    return datasets


def load_dataset_metadata() -> pd.DataFrame:
    """Load optional dataset characteristics from all_summary_stats.tsv & require_encoding.yaml."""
    data_dir = PROJECT_ROOT / configs.folders.data
    stats_path = data_dir / "all_summary_stats.tsv"
    req_enc_path = data_dir / "require_encoding.yaml"

    if not stats_path.exists():
        return pd.DataFrame(columns=["dataset"])

    stats_df = pd.read_csv(stats_path, sep="\t")
    keep_cols = [
        "dataset",
        "n_instances",
        "n_features",
        "n_classes",
        "imbalance",
    ]
    meta_df = stats_df[[c for c in keep_cols if c in stats_df.columns]].copy()

    if req_enc_path.exists():
        with open(req_enc_path, "r", encoding="utf-8") as f:
            req_enc = set(yaml.safe_load(f) or [])
        meta_df["require_encoding"] = meta_df["dataset"].isin(req_enc)
    else:
        meta_df["require_encoding"] = np.nan

    return meta_df


def load_decode_optimisations(
    opt_root: Path,
    datasets: list[str],
    seeds: list[int],
    models: list[str],
    load_trials: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Scan optimisations/decode/<dataset>/seed_<seed>/<model>/hyperparams.yaml
    (and optionally opt_results.csv) for all expected (dataset, seed, model) combinations.

    Returns:
        opt_df: one row per found hyperparams.yaml
        missing_df: one row per missing (dataset, seed, model)
        trial_h2h_df: one row per opt_results.csv with best hard vs. best soft/mixed scores
    """
    records = []
    missing_rows = []
    h2h_rows = []

    for ds in datasets:
        for seed in seeds:
            for model in models:
                model_dir = opt_root / ds / f"seed_{seed}" / model
                hp_path = model_dir / "hyperparams.yaml"
                if not hp_path.exists():
                    missing_rows.append(
                        {
                            "dataset": ds,
                            "seed": seed,
                            "model": model,
                            "expected_path": str(hp_path),
                        }
                    )
                    continue

                try:
                    with open(hp_path, "r", encoding="utf-8") as f:
                        payload = yaml.safe_load(f) or {}
                except Exception as exc:
                    missing_rows.append(
                        {
                            "dataset": ds,
                            "seed": seed,
                            "model": model,
                            "expected_path": f"PARSE_ERROR: {exc}",
                        }
                    )
                    continue

                hp = payload.get("hyperparams", {}) or {}
                crit_key = normalize_criterium(hp.get("criterium"))
                family = classify_criterium_family(crit_key)
                uses_soft = family in ("soft", "mixed")

                records.append(
                    {
                        "dataset": ds,
                        "seed": seed,
                        "model": model,
                        "model_label": model_names.get(model, model),
                        "criterium": crit_key,
                        "criterium_label": format_criterion_label(crit_key),
                        "family": family,
                        "family_label": FAMILY_LABELS.get(family, family),
                        "uses_soft_labels": uses_soft,
                        "binary_group": "Soft / Mixed" if uses_soft else "Hard only",
                        "alpha": hp.get("alpha"),
                        "max_depth": hp.get("max_depth"),
                        "imp_threshold": hp.get("imp_threshold"),
                        "min_samples_split": hp.get("min_samples_split"),
                        "min_impurity_decrease": hp.get("min_impurity_decrease"),
                        "adaptive": hp.get("adaptive"),
                        "final_res": payload.get("final_res"),
                        "opt_metric": payload.get("opt_metric"),
                    }
                )

                # Optional within-study head-to-head trial comparison from opt_results.csv
                trials_path = model_dir / "opt_results.csv"
                if load_trials and trials_path.exists():
                    try:
                        tdf = pd.read_csv(trials_path)
                        if not tdf.empty and {"criterium", "test_score"}.issubset(tdf.columns):
                            tdf = tdf[tdf["test_score"].notna()].copy()
                            if "error" in tdf.columns:
                                tdf = tdf[tdf["error"].isna()]
                            tdf["test_score"] = pd.to_numeric(tdf["test_score"], errors="coerce")
                            tdf = tdf[tdf["test_score"].notna() & (tdf["test_score"] > -1e7)]
                            if not tdf.empty:
                                tdf["crit_norm"] = tdf["criterium"].map(normalize_criterium)
                                tdf["family"] = tdf["crit_norm"].map(classify_criterium_family)

                                best_hard = tdf.loc[tdf["family"] == "hard", "test_score"].max()
                                best_soft = tdf.loc[tdf["family"] == "soft", "test_score"].max()
                                best_mixed = tdf.loc[tdf["family"] == "mixed", "test_score"].max()
                                best_any_soft = tdf.loc[
                                    tdf["family"].isin(["soft", "mixed"]), "test_score"
                                ].max()

                                h2h_rows.append(
                                    {
                                        "dataset": ds,
                                        "seed": seed,
                                        "model": model,
                                        "n_trials_valid": len(tdf),
                                        "n_trials_hard": int((tdf["family"] == "hard").sum()),
                                        "n_trials_soft": int((tdf["family"] == "soft").sum()),
                                        "n_trials_mixed": int((tdf["family"] == "mixed").sum()),
                                        "best_hard_score": best_hard,
                                        "best_soft_score": best_soft,
                                        "best_mixed_score": best_mixed,
                                        "best_any_soft_score": best_any_soft,
                                        "diff_any_soft_minus_hard": (
                                            best_any_soft - best_hard
                                            if pd.notna(best_any_soft) and pd.notna(best_hard)
                                            else np.nan
                                        ),
                                        "diff_soft_only_minus_hard": (
                                            best_soft - best_hard
                                            if pd.notna(best_soft) and pd.notna(best_hard)
                                            else np.nan
                                        ),
                                    }
                                )
                    except Exception:
                        pass

    opt_df = pd.DataFrame(records)
    missing_df = pd.DataFrame(missing_rows)
    trial_h2h_df = pd.DataFrame(h2h_rows)
    return opt_df, missing_df, trial_h2h_df


#######################################################
################ ANALYSIS & STATISTICS ################
#######################################################


def build_summary_tables(
    opt_df: pd.DataFrame,
    datasets: list[str],
    meta_df: pd.DataFrame,
    trial_h2h_df: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Compute overall, per-model, per-seed, per-dataset, and statistical test tables."""
    total_n = len(opt_df)
    expected_per_ds = len(SEEDS) * len(model_order)  # 30

    # Include any non-canonical criteria found dynamically at the end
    extra_criteria = sorted(set(opt_df["criterium"].unique()) - set(CANONICAL_CRITERIA))
    ordered_criteria = CANONICAL_CRITERIA + extra_criteria

    # 1. Overall individual criterion counts
    crit_counts = opt_df["criterium"].value_counts()
    crit_rows = []
    uniform_prior = 1.0 / TOTAL_SEARCH_SPACE
    for crit in ordered_criteria:
        cnt = int(crit_counts.get(crit, 0))
        pct = 100.0 * cnt / total_n if total_n > 0 else 0.0
        fam = classify_criterium_family(crit)
        prior_pct = 100.0 * uniform_prior if crit in CANONICAL_CRITERIA else np.nan
        enrichment = (cnt / total_n) / uniform_prior if (total_n > 0 and crit in CANONICAL_CRITERIA) else np.nan
        subset = opt_df.loc[opt_df["criterium"] == crit]
        crit_rows.append(
            {
                "criterium": crit,
                "criterium_label": format_criterion_label(crit),
                "family": fam,
                "family_label": FAMILY_LABELS.get(fam, fam),
                "uses_soft_labels": fam in ("soft", "mixed"),
                "count": cnt,
                "pct": round(pct, 2),
                "search_space_prior_pct": round(prior_pct, 2) if pd.notna(prior_pct) else np.nan,
                "enrichment_vs_prior": round(enrichment, 3) if pd.notna(enrichment) else np.nan,
                "median_fidelity": round(float(subset["final_res"].median()), 4)
                if not subset["final_res"].dropna().empty
                else np.nan,
                "mean_alpha": round(float(subset["alpha"].dropna().mean()), 4)
                if not subset["alpha"].dropna().empty
                else np.nan,
            }
        )
    overall_criterion_df = pd.DataFrame(crit_rows)

    # 2. Overall family summary (+ combined Soft + Mixed row)
    fam_counts = opt_df["family"].value_counts()
    fam_rows = []
    for fam in FAMILY_ORDER:
        cnt = int(fam_counts.get(fam, 0))
        pct = 100.0 * cnt / total_n if total_n > 0 else 0.0
        k = FAMILY_SPACE_SIZE[fam]
        prior_pct = 100.0 * k / TOTAL_SEARCH_SPACE
        per_crit_avg_count = cnt / k
        per_crit_avg_pct = pct / k
        enrichment = pct / prior_pct if prior_pct > 0 else np.nan
        fam_rows.append(
            {
                "group": fam,
                "group_label": FAMILY_LABELS[fam],
                "n_criteria_in_space": k,
                "count": cnt,
                "pct": round(pct, 2),
                "search_space_prior_pct": round(prior_pct, 2),
                "per_criterion_avg_count": round(per_crit_avg_count, 2),
                "per_criterion_avg_pct": round(per_crit_avg_pct, 2),
                "enrichment_vs_prior": round(enrichment, 3),
            }
        )

    n_other = int(fam_counts.get("other", 0))
    if n_other > 0:
        fam_rows.append(
            {
                "group": "other",
                "group_label": FAMILY_LABELS["other"],
                "n_criteria_in_space": np.nan,
                "count": n_other,
                "pct": round(100.0 * n_other / total_n, 2),
                "search_space_prior_pct": np.nan,
                "per_criterion_avg_count": np.nan,
                "per_criterion_avg_pct": np.nan,
                "enrichment_vs_prior": np.nan,
            }
        )

    n_soft_or_mixed = int(fam_counts.get("soft", 0) + fam_counts.get("mixed", 0))
    k_soft_or_mixed = FAMILY_SPACE_SIZE["soft"] + FAMILY_SPACE_SIZE["mixed"]
    pct_soft_or_mixed = 100.0 * n_soft_or_mixed / total_n if total_n > 0 else 0.0
    prior_soft_or_mixed = 100.0 * k_soft_or_mixed / TOTAL_SEARCH_SPACE
    fam_rows.append(
        {
            "group": "soft_or_mixed",
            "group_label": "Any Soft (Soft + Mixed)",
            "n_criteria_in_space": k_soft_or_mixed,
            "count": n_soft_or_mixed,
            "pct": round(pct_soft_or_mixed, 2),
            "search_space_prior_pct": round(prior_soft_or_mixed, 2),
            "per_criterion_avg_count": round(n_soft_or_mixed / k_soft_or_mixed, 2),
            "per_criterion_avg_pct": round(pct_soft_or_mixed / k_soft_or_mixed, 2),
            "enrichment_vs_prior": round(pct_soft_or_mixed / prior_soft_or_mixed, 3),
        }
    )
    overall_family_df = pd.DataFrame(fam_rows)

    # 3. Statistical hypothesis tests
    n_hard = int(fam_counts.get("hard", 0))
    n_soft = int(fam_counts.get("soft", 0))
    n_mixed = int(fam_counts.get("mixed", 0))
    n_canonical = n_hard + n_soft + n_mixed

    stat_rows = []
    if n_canonical > 0:
        # Test A: Any Soft (Soft + Mixed) > 50% (raw majority over hard)
        bt_raw = binomtest(n_soft_or_mixed, n_canonical, p=0.5, alternative="greater")
        stat_rows.append(
            {
                "test": "Binomial: Any Soft (Soft + Mixed) > 50% parity",
                "observed_k": n_soft_or_mixed,
                "n": n_canonical,
                "observed_rate": round(n_soft_or_mixed / n_canonical, 4),
                "null_rate": 0.5,
                "statistic": np.nan,
                "p_value": float(bt_raw.pvalue),
            }
        )

        # Test B: Any Soft (Soft + Mixed) > 80% search-space prior (cardinality-adjusted)
        p_prior_any_soft = k_soft_or_mixed / TOTAL_SEARCH_SPACE
        bt_prior = binomtest(
            n_soft_or_mixed, n_canonical, p=p_prior_any_soft, alternative="greater"
        )
        stat_rows.append(
            {
                "test": "Binomial: Any Soft (Soft + Mixed) > 80% search-space prior (8/10)",
                "observed_k": n_soft_or_mixed,
                "n": n_canonical,
                "observed_rate": round(n_soft_or_mixed / n_canonical, 4),
                "null_rate": p_prior_any_soft,
                "statistic": np.nan,
                "p_value": float(bt_prior.pvalue),
            }
        )

        # Test C: Pure Soft vs Hard only (excluding mixed) against 50% and against 5/7 prior
        n_soft_vs_hard = n_soft + n_hard
        if n_soft_vs_hard > 0:
            bt_sh_50 = binomtest(n_soft, n_soft_vs_hard, p=0.5, alternative="greater")
            stat_rows.append(
                {
                    "test": "Binomial: Pure Soft vs Hard > 50% parity (excl. Mixed)",
                    "observed_k": n_soft,
                    "n": n_soft_vs_hard,
                    "observed_rate": round(n_soft / n_soft_vs_hard, 4),
                    "null_rate": 0.5,
                    "statistic": np.nan,
                    "p_value": float(bt_sh_50.pvalue),
                }
            )
            p_sh_prior = FAMILY_SPACE_SIZE["soft"] / (
                FAMILY_SPACE_SIZE["soft"] + FAMILY_SPACE_SIZE["hard"]
            )
            bt_sh_prior = binomtest(n_soft, n_soft_vs_hard, p=p_sh_prior, alternative="greater")
            stat_rows.append(
                {
                    "test": "Binomial: Pure Soft vs Hard > 71.4% search-space prior (5/7)",
                    "observed_k": n_soft,
                    "n": n_soft_vs_hard,
                    "observed_rate": round(n_soft / n_soft_vs_hard, 4),
                    "null_rate": round(p_sh_prior, 4),
                    "statistic": np.nan,
                    "p_value": float(bt_sh_prior.pvalue),
                }
            )

        # Test D: Chi-square goodness-of-fit across the 3 families vs (20%, 50%, 30%) prior
        obs_fam = np.array([n_hard, n_soft, n_mixed], dtype=float)
        exp_fam = n_canonical * np.array(
            [FAMILY_SPACE_SIZE[f] / TOTAL_SEARCH_SPACE for f in FAMILY_ORDER], dtype=float
        )
        chi2_fam, p_chi2_fam = chisquare(f_obs=obs_fam, f_exp=exp_fam)
        stat_rows.append(
            {
                "test": "Chi-square GOF: 3 families (Hard/Soft/Mixed) vs (20%/50%/30%) prior",
                "observed_k": n_canonical,
                "n": n_canonical,
                "observed_rate": np.nan,
                "null_rate": np.nan,
                "statistic": round(float(chi2_fam), 4),
                "p_value": float(p_chi2_fam),
            }
        )

        # Test E: Chi-square goodness-of-fit across all 10 individual criteria vs uniform 10%
        obs_10 = np.array([int(crit_counts.get(c, 0)) for c in CANONICAL_CRITERIA], dtype=float)
        exp_10 = np.full(TOTAL_SEARCH_SPACE, n_canonical / TOTAL_SEARCH_SPACE, dtype=float)
        chi2_10, p_chi2_10 = chisquare(f_obs=obs_10, f_exp=exp_10)
        stat_rows.append(
            {
                "test": "Chi-square GOF: 10 individual criteria vs uniform (10% each)",
                "observed_k": n_canonical,
                "n": n_canonical,
                "observed_rate": np.nan,
                "null_rate": 0.1,
                "statistic": round(float(chi2_10), 4),
                "p_value": float(p_chi2_10),
            }
        )

    # 4. Per-model breakdown (family + individual criteria)
    model_rows = []
    for model in model_order:
        sub = opt_df[opt_df["model"] == model]
        n_m = len(sub)
        vc_fam = sub["family"].value_counts()
        vc_crit = sub["criterium"].value_counts()
        m_hard = int(vc_fam.get("hard", 0))
        m_soft = int(vc_fam.get("soft", 0))
        m_mixed = int(vc_fam.get("mixed", 0))
        m_any_soft = m_soft + m_mixed
        row = {
            "model": model,
            "model_label": model_names.get(model, model),
            "total": n_m,
            "hard_count": m_hard,
            "hard_pct": round(100.0 * m_hard / n_m, 2) if n_m else 0.0,
            "soft_count": m_soft,
            "soft_pct": round(100.0 * m_soft / n_m, 2) if n_m else 0.0,
            "mixed_count": m_mixed,
            "mixed_pct": round(100.0 * m_mixed / n_m, 2) if n_m else 0.0,
            "soft_or_mixed_count": m_any_soft,
            "soft_or_mixed_pct": round(100.0 * m_any_soft / n_m, 2) if n_m else 0.0,
        }
        for crit in ordered_criteria:
            c_cnt = int(vc_crit.get(crit, 0))
            row[f"crit_{crit}_count"] = c_cnt
            row[f"crit_{crit}_pct"] = round(100.0 * c_cnt / n_m, 2) if n_m else 0.0
        model_rows.append(row)
    model_breakdown_df = pd.DataFrame(model_rows)

    # 5. Per-seed breakdown
    seed_rows = []
    for seed in SEEDS:
        sub = opt_df[opt_df["seed"] == seed]
        n_s = len(sub)
        vc_fam = sub["family"].value_counts()
        s_hard = int(vc_fam.get("hard", 0))
        s_soft = int(vc_fam.get("soft", 0))
        s_mixed = int(vc_fam.get("mixed", 0))
        s_any_soft = s_soft + s_mixed
        seed_rows.append(
            {
                "seed": seed,
                "total": n_s,
                "hard_count": s_hard,
                "hard_pct": round(100.0 * s_hard / n_s, 2) if n_s else 0.0,
                "soft_count": s_soft,
                "soft_pct": round(100.0 * s_soft / n_s, 2) if n_s else 0.0,
                "mixed_count": s_mixed,
                "mixed_pct": round(100.0 * s_mixed / n_s, 2) if n_s else 0.0,
                "soft_or_mixed_count": s_any_soft,
                "soft_or_mixed_pct": round(100.0 * s_any_soft / n_s, 2) if n_s else 0.0,
            }
        )
    seed_breakdown_df = pd.DataFrame(seed_rows)

    # 6. Per-dataset breakdown (out of expected 30 optimisations per dataset)
    ds_rows = []
    for ds in datasets:
        sub = opt_df[opt_df["dataset"] == ds]
        n_d = len(sub)
        vc_fam = sub["family"].value_counts()
        vc_crit = sub["criterium"].value_counts()
        d_hard = int(vc_fam.get("hard", 0))
        d_soft = int(vc_fam.get("soft", 0))
        d_mixed = int(vc_fam.get("mixed", 0))
        d_any_soft = d_soft + d_mixed

        dominant_family = vc_fam.index[0] if n_d > 0 else "missing"
        dominant_crit = vc_crit.index[0] if n_d > 0 else "missing"

        row = {
            "dataset": ds,
            "n_found": n_d,
            "n_expected": expected_per_ds,
            "is_complete": n_d == expected_per_ds,
            "hard_count": d_hard,
            "hard_pct": round(100.0 * d_hard / n_d, 2) if n_d else np.nan,
            "soft_count": d_soft,
            "soft_pct": round(100.0 * d_soft / n_d, 2) if n_d else np.nan,
            "mixed_count": d_mixed,
            "mixed_pct": round(100.0 * d_mixed / n_d, 2) if n_d else np.nan,
            "soft_or_mixed_count": d_any_soft,
            "soft_or_mixed_pct": round(100.0 * d_any_soft / n_d, 2) if n_d else np.nan,
            "soft_or_mixed_beats_hard": bool(d_any_soft > d_hard) if n_d > 0 else np.nan,
            "pure_soft_beats_hard": bool(d_soft > d_hard) if n_d > 0 else np.nan,
            "dominant_family": dominant_family,
            "dominant_criterium": dominant_crit,
        }
        for crit in ordered_criteria:
            row[f"crit_{crit}"] = int(vc_crit.get(crit, 0))
        ds_rows.append(row)

    dataset_breakdown_df = pd.DataFrame(ds_rows)
    if not meta_df.empty and "dataset" in meta_df.columns:
        dataset_breakdown_df = dataset_breakdown_df.merge(meta_df, on="dataset", how="left")

    # Add dataset-level majority sign test (among datasets with found optimisations)
    found_ds = dataset_breakdown_df[dataset_breakdown_df["n_found"] > 0]
    if len(found_ds) > 0:
        n_ds_any_soft_wins = int((found_ds["soft_or_mixed_count"] > found_ds["hard_count"]).sum())
        n_ds_ties = int((found_ds["soft_or_mixed_count"] == found_ds["hard_count"]).sum())
        n_ds_non_tie = len(found_ds) - n_ds_ties
        if n_ds_non_tie > 0:
            bt_ds = binomtest(n_ds_any_soft_wins, n_ds_non_tie, p=0.5, alternative="greater")
            stat_rows.append(
                {
                    "test": "Dataset-level sign test: datasets where Any Soft > Hard (excl. ties)",
                    "observed_k": n_ds_any_soft_wins,
                    "n": n_ds_non_tie,
                    "observed_rate": round(n_ds_any_soft_wins / n_ds_non_tie, 4),
                    "null_rate": 0.5,
                    "statistic": np.nan,
                    "p_value": float(bt_ds.pvalue),
                }
            )

    # 7. Optional within-study head-to-head trial summary (from opt_results.csv)
    h2h_summary_rows = []
    if not trial_h2h_df.empty:
        for label, col in [
            ("Best Any Soft (Soft + Mixed) vs. Best Hard", "diff_any_soft_minus_hard"),
            ("Best Pure Soft vs. Best Hard", "diff_soft_only_minus_hard"),
        ]:
            diffs = trial_h2h_df[col].dropna().to_numpy(dtype=float)
            if len(diffs) == 0:
                continue
            tol = 1e-12
            wins = int(np.sum(diffs > tol))
            ties = int(np.sum(np.abs(diffs) <= tol))
            losses = int(np.sum(diffs < -tol))
            non_zero = diffs[np.abs(diffs) > tol]
            if len(non_zero) >= 5:
                w_stat, w_p = wilcoxon(non_zero, alternative="greater")
            else:
                w_stat, w_p = np.nan, np.nan

            h2h_summary_rows.append(
                {
                    "comparison": label,
                    "n_paired_studies": len(diffs),
                    "wins": wins,
                    "ties": ties,
                    "losses": losses,
                    "win_pct": round(100.0 * wins / len(diffs), 2),
                    "win_or_tie_pct": round(100.0 * (wins + ties) / len(diffs), 2),
                    "mean_delta_fidelity": round(float(np.mean(diffs)), 5),
                    "median_delta_fidelity": round(float(np.median(diffs)), 5),
                    "wilcoxon_stat": round(float(w_stat), 2) if pd.notna(w_stat) else np.nan,
                    "wilcoxon_p_value": float(w_p) if pd.notna(w_p) else np.nan,
                }
            )
            if pd.notna(w_p):
                stat_rows.append(
                    {
                        "test": f"Wilcoxon signed-rank (opt_results.csv): {label} > 0",
                        "observed_k": wins,
                        "n": len(non_zero),
                        "observed_rate": round(wins / len(non_zero), 4),
                        "null_rate": 0.5,
                        "statistic": round(float(w_stat), 2),
                        "p_value": float(w_p),
                    }
                )

    tables = {
        "all_optimisations_criteria": opt_df,
        "overall_criterion_counts": overall_criterion_df,
        "overall_family_summary": overall_family_df,
        "statistical_tests_summary": pd.DataFrame(stat_rows),
        "model_criteria_breakdown": model_breakdown_df,
        "seed_criteria_breakdown": seed_breakdown_df,
        "dataset_criteria_breakdown": dataset_breakdown_df,
    }
    if h2h_summary_rows:
        tables["trial_head_to_head_summary"] = pd.DataFrame(h2h_summary_rows)
        tables["trial_head_to_head_per_study"] = trial_h2h_df
    return tables


#######################################################
#################### PLOT FUNCTIONS ###################
#######################################################


def plot_overall_criteria_distribution(
    crit_df: pd.DataFrame,
    fam_df: pd.DataFrame,
    total_n: int,
    save_path: Path,
) -> None:
    """Two-panel figure: individual criteria counts/shares (left) and family shares vs prior (right)."""
    if crit_df.empty or total_n == 0:
        return

    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.45, 1.0]}
    )

    # Left panel: horizontal bar chart of individual criteria grouped by family
    plot_df = crit_df.copy()
    plot_df["fam_rank"] = plot_df["family"].map({"hard": 0, "soft": 1, "mixed": 2}).fillna(3)
    plot_df = plot_df.sort_values(["fam_rank", "count"], ascending=[True, False]).reset_index(drop=True)

    y_pos = np.arange(len(plot_df))
    colors = [FAMILY_COLORS.get(f, FAMILY_COLORS["other"]) for f in plot_df["family"]]
    ax_left.barh(
        y_pos,
        plot_df["pct"],
        color=colors,
        edgecolor="black",
        linewidth=0.8,
        height=0.72,
    )
    ax_left.axvline(
        10.0,
        color="black",
        linestyle="--",
        linewidth=1.1,
        alpha=0.75,
        label=_tex_escape("Uniform prior (10%)"),
    )

    max_pct = max(float(plot_df["pct"].max()), 12.0)
    ax_left.set_xlim(0, max_pct * 1.32)
    for i, row in plot_df.iterrows():
        label_txt = _tex_escape(f"{int(row['count'])} ({row['pct']:.1f}%)")
        ax_left.text(
            row["pct"] + max_pct * 0.02,
            i,
            label_txt,
            va="center",
            ha="left",
            fontsize=9.5,
        )

    ax_left.set_yticks(y_pos)
    ax_left.set_yticklabels([_tex_escape(lbl) for lbl in plot_df["criterium_label"]])
    ax_left.invert_yaxis()
    ax_left.set_xlabel(_tex_escape("Share of DECODE Optimisations (%)"))
    ax_left.set_title(_tex_escape(f"Selected Impurity Criteria (N = {total_n})"))
    ax_left.grid(axis="x", linestyle="--", linewidth=0.6, alpha=0.35)
    ax_left.set_axisbelow(True)
    ax_left.spines["top"].set_visible(False)
    ax_left.spines["right"].set_visible(False)

    legend_handles = [
        Patch(facecolor=FAMILY_COLORS[f], edgecolor="black", label=_tex_escape(FAMILY_LABELS[f]))
        for f in FAMILY_ORDER
    ]
    legend_handles.append(
        plt.Line2D([0], [0], color="black", linestyle="--", linewidth=1.1, label=_tex_escape("Uniform prior (10%)"))
    )
    ax_left.legend(handles=legend_handles, loc="lower right", frameon=True, fontsize=9.5)

    # Right panel: family observed share vs search-space prior
    fam_sub = fam_df[fam_df["group"].isin(FAMILY_ORDER)].copy()
    x_pos = np.arange(len(fam_sub))
    width = 0.36

    obs_bars = ax_right.bar(
        x_pos - width / 2,
        fam_sub["pct"],
        width=width,
        color=[FAMILY_COLORS[g] for g in fam_sub["group"]],
        edgecolor="black",
        linewidth=0.8,
        label="Observed",
    )
    prior_bars = ax_right.bar(
        x_pos + width / 2,
        fam_sub["search_space_prior_pct"],
        width=width,
        color=palettes.grey_palette[2],
        edgecolor="black",
        linewidth=0.8,
        hatch="///",
        label="Search-space prior",
    )

    for bar, (_, row) in zip(obs_bars, fam_sub.iterrows()):
        ax_right.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.2,
            _tex_escape(f"{row['pct']:.1f}%\n({int(row['count'])})"),
            ha="center",
            va="bottom",
            fontsize=9.2,
        )
    for bar, (_, row) in zip(prior_bars, fam_sub.iterrows()):
        ax_right.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.2,
            _tex_escape(f"{row['search_space_prior_pct']:.0f}%"),
            ha="center",
            va="bottom",
            fontsize=9.2,
            color="#444444",
        )

    any_soft_row = fam_df[fam_df["group"] == "soft_or_mixed"]
    if not any_soft_row.empty:
        any_soft_pct = float(any_soft_row.iloc[0]["pct"])
        any_soft_cnt = int(any_soft_row.iloc[0]["count"])
        ax_right.set_title(
            _tex_escape(f"Criterion Families (Any Soft = {any_soft_pct:.1f}%, n = {any_soft_cnt})")
        )
    else:
        ax_right.set_title("Criterion Families")

    ax_right.set_xticks(x_pos)
    ax_right.set_xticklabels(
        [_tex_escape(f"{FAMILY_LABELS[g]}\n({FAMILY_SPACE_SIZE[g]}/10)") for g in fam_sub["group"]]
    )
    ax_right.set_ylabel(_tex_escape("Share of Optimisations (%)"))
    ax_right.set_ylim(0, max(float(fam_sub["pct"].max()), 60.0) + 16.0)
    ax_right.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.35)
    ax_right.set_axisbelow(True)
    ax_right.spines["top"].set_visible(False)
    ax_right.spines["right"].set_visible(False)
    ax_right.legend(loc="upper right", frameon=True, fontsize=9.5)

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_family_by_model(model_df: pd.DataFrame, save_path: Path) -> None:
    """Stacked 100% bar chart of Hard vs. Soft vs. Mixed selection share per black-box model."""
    plot_df = model_df[model_df["total"] > 0].copy()
    if plot_df.empty:
        return

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    x = np.arange(len(plot_df))
    bottoms = np.zeros(len(plot_df))

    for fam in ["soft", "mixed", "hard"]:
        vals = plot_df[f"{fam}_pct"].to_numpy(dtype=float)
        ax.bar(
            x,
            vals,
            bottom=bottoms,
            width=0.58,
            color=FAMILY_COLORS[fam],
            edgecolor="black",
            linewidth=0.8,
            label=_tex_escape(FAMILY_LABELS[fam]),
        )
        for i, v in enumerate(vals):
            if v >= 6.5:
                txt_color = "white" if fam in ("soft", "hard") else "black"
                ax.text(
                    x[i],
                    bottoms[i] + v / 2.0,
                    _tex_escape(f"{v:.1f}%"),
                    ha="center",
                    va="center",
                    fontsize=9.5,
                    fontweight="bold",
                    color=txt_color,
                )
        bottoms += vals

    ax.axhline(
        80.0,
        color="black",
        linestyle="--",
        linewidth=1.1,
        alpha=0.8,
        label=_tex_escape("Any-Soft search-space prior (80%)"),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [_tex_escape(f"{r['model_label']}\n(n={int(r['total'])})") for _, r in plot_df.iterrows()]
    )
    ax.set_ylabel(_tex_escape("Share of Optimisations (%)"))
    ax.set_ylim(0, 108)
    ax.set_title("Selected Impurity Criterion Family by Black-Box Model")
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=4, frameon=True, fontsize=10)

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_model_criterion_heatmap(model_df: pd.DataFrame, save_path: Path) -> None:
    """Annotated heatmap of selection share (%) across Model (6) x Canonical Criterion (10)."""
    plot_df = model_df[model_df["total"] > 0].copy()
    if plot_df.empty:
        return

    pct_cols = [f"crit_{c}_pct" for c in CANONICAL_CRITERIA if f"crit_{c}_pct" in plot_df.columns]
    crit_keys = [c for c in CANONICAL_CRITERIA if f"crit_{c}_pct" in plot_df.columns]
    mat = plot_df[pct_cols].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(12.2, 4.6))
    im = ax.imshow(mat, aspect="auto", cmap="Blues", vmin=0.0, vmax=max(30.0, float(np.nanmax(mat))))

    ax.set_xticks(np.arange(len(crit_keys)))
    ax.set_xticklabels(
        [_tex_escape(format_criterion_label(c)) for c in crit_keys],
        rotation=30,
        ha="right",
    )
    ax.set_yticks(np.arange(len(plot_df)))
    ax.set_yticklabels([_tex_escape(lbl) for lbl in plot_df["model_label"]])

    vmax = max(30.0, float(np.nanmax(mat)))
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            cnt = int(plot_df.iloc[i][f"crit_{crit_keys[j]}_count"])
            txt_color = "white" if val >= 0.55 * vmax else "black"
            ax.text(
                j,
                i,
                _tex_escape(f"{val:.1f}%\n({cnt})"),
                ha="center",
                va="center",
                fontsize=8.5,
                color=txt_color,
            )

    # Vertical dividers separating Hard | Soft | Mixed
    hard_end = len(HARD_CRITERIA) - 0.5
    soft_end = len(HARD_CRITERIA) + len(SOFT_CRITERIA) - 0.5
    ax.axvline(hard_end, color="black", linewidth=1.8)
    ax.axvline(soft_end, color="black", linewidth=1.8)

    # Group headers above columns
    ax.text(
        (len(HARD_CRITERIA) - 1) / 2,
        -0.75,
        "Hard-label",
        ha="center",
        va="bottom",
        fontsize=10.5,
        fontweight="bold",
        color=FAMILY_COLORS["hard"],
    )
    ax.text(
        len(HARD_CRITERIA) + (len(SOFT_CRITERIA) - 1) / 2,
        -0.75,
        "Soft-label",
        ha="center",
        va="bottom",
        fontsize=10.5,
        fontweight="bold",
        color=FAMILY_COLORS["soft"],
    )
    ax.text(
        len(HARD_CRITERIA) + len(SOFT_CRITERIA) + (len(MIXED_CRITERIA) - 1) / 2,
        -0.75,
        "Mixed (Hard + Soft)",
        ha="center",
        va="bottom",
        fontsize=10.5,
        fontweight="bold",
        color=FAMILY_COLORS["mixed"],
    )

    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label(_tex_escape("Selection Share (%)"))
    ax.set_title("DECODE Criterion Selection Share by Black-Box Model", pad=26)

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_dataset_soft_share_distribution(ds_df: pd.DataFrame, save_path: Path) -> None:
    """Distribution of per-dataset Any-Soft (Soft + Mixed) share across datasets."""
    plot_df = ds_df[ds_df["n_found"] > 0].copy()
    if plot_df.empty:
        return

    fig, (ax_hist, ax_rank) = plt.subplots(
        1, 2, figsize=(13.2, 5.0), gridspec_kw={"width_ratios": [1.0, 1.35]}
    )

    # Left: histogram of per-dataset Any-Soft %
    vals = plot_df["soft_or_mixed_pct"].to_numpy(dtype=float)
    bins = np.linspace(0, 100, 21)
    ax_hist.hist(
        vals,
        bins=bins,
        color=FAMILY_COLORS["soft"],
        edgecolor="black",
        linewidth=0.8,
        alpha=0.85,
    )
    ax_hist.axvline(50.0, color=FAMILY_COLORS["hard"], linestyle="--", linewidth=1.4, label=_tex_escape("50% parity"))
    ax_hist.axvline(80.0, color="black", linestyle=":", linewidth=1.3, label=_tex_escape("80% search-space prior"))
    n_gt_50 = int((plot_df["soft_or_mixed_count"] > plot_df["hard_count"]).sum())
    ax_hist.set_xlabel(_tex_escape("Any-Soft (Soft + Mixed) Share per Dataset (%)"))
    ax_hist.set_ylabel("Number of Datasets")
    ax_hist.set_title(
        _tex_escape(f"Per-Dataset Any-Soft Share ({n_gt_50}/{len(plot_df)} datasets > 50%)")
    )
    ax_hist.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.35)
    ax_hist.set_axisbelow(True)
    ax_hist.spines["top"].set_visible(False)
    ax_hist.spines["right"].set_visible(False)
    ax_hist.legend(loc="upper left", frameon=True, fontsize=9.5)

    # Right: sorted stacked composition across all found datasets
    sorted_df = plot_df.sort_values(
        ["soft_or_mixed_pct", "soft_pct", "dataset"], ascending=[False, False, True]
    ).reset_index(drop=True)
    x = np.arange(len(sorted_df))
    ax_rank.bar(x, sorted_df["soft_pct"], width=0.85, color=FAMILY_COLORS["soft"], label="Soft-label")
    ax_rank.bar(
        x,
        sorted_df["mixed_pct"],
        bottom=sorted_df["soft_pct"],
        width=0.85,
        color=FAMILY_COLORS["mixed"],
        label="Mixed (Hard + Soft)",
    )
    ax_rank.bar(
        x,
        sorted_df["hard_pct"],
        bottom=sorted_df["soft_pct"] + sorted_df["mixed_pct"],
        width=0.85,
        color=FAMILY_COLORS["hard"],
        label="Hard-label",
    )
    ax_rank.axhline(50.0, color="black", linestyle="--", linewidth=1.0, alpha=0.8)
    ax_rank.set_xlim(-0.8, len(sorted_df) - 0.2)
    ax_rank.set_ylim(0, 102)
    ax_rank.set_xlabel(f"Datasets Ranked by Any-Soft Share (n = {len(sorted_df)})")
    ax_rank.set_ylabel(_tex_escape("Composition of Optimisations (%)"))
    ax_rank.set_title("Per-Dataset Criterion Family Composition")
    ax_rank.spines["top"].set_visible(False)
    ax_rank.spines["right"].set_visible(False)
    ax_rank.legend(loc="lower left", frameon=True, fontsize=9.5)

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_seed_consistency(seed_df: pd.DataFrame, save_path: Path) -> None:
    """Stacked bar chart of Hard vs. Soft vs. Mixed share across the 5 random seeds."""
    plot_df = seed_df[seed_df["total"] > 0].copy()
    if plot_df.empty:
        return

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    x = np.arange(len(plot_df))
    bottoms = np.zeros(len(plot_df))

    for fam in ["soft", "mixed", "hard"]:
        vals = plot_df[f"{fam}_pct"].to_numpy(dtype=float)
        ax.bar(
            x,
            vals,
            bottom=bottoms,
            width=0.55,
            color=FAMILY_COLORS[fam],
            edgecolor="black",
            linewidth=0.8,
            label=_tex_escape(FAMILY_LABELS[fam]),
        )
        for i, v in enumerate(vals):
            if v >= 6.5:
                txt_color = "white" if fam in ("soft", "hard") else "black"
                ax.text(
                    x[i],
                    bottoms[i] + v / 2.0,
                    _tex_escape(f"{v:.1f}%"),
                    ha="center",
                    va="center",
                    fontsize=9.5,
                    fontweight="bold",
                    color=txt_color,
                )
        bottoms += vals

    ax.axhline(
        80.0,
        color="black",
        linestyle="--",
        linewidth=1.1,
        alpha=0.8,
        label=_tex_escape("Any-Soft prior (80%)"),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [_tex_escape(f"Seed {int(r['seed'])}\n(n={int(r['total'])})") for _, r in plot_df.iterrows()]
    )
    ax.set_ylabel(_tex_escape("Share of Optimisations (%)"))
    ax.set_ylim(0, 108)
    ax.set_title("Criterion Family Consistency Across Random Seeds")
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, frameon=True, fontsize=9.5)

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


#######################################################
######################## MAIN #########################
#######################################################


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Count and analyze impurity criteria selected across DECODE optimisations."
    )
    parser.add_argument(
        "--optimisations-dir",
        type=str,
        default=str(PROJECT_ROOT / configs.folders.optimisations / "decode"),
        help="Path to optimisations/decode directory (default: from configs.yaml)",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Optional subset of dataset names to include (defaults to data/final_datasets.yaml)",
    )
    parser.add_argument(
        "--exclude-datasets",
        nargs="+",
        default=None,
        help="Optional dataset names to exclude (e.g. --exclude-datasets real_use_case)",
    )
    parser.add_argument(
        "--require-complete-datasets",
        action="store_true",
        help="Restrict analysis to datasets with all 30 (5 seeds x 6 models) optimisations present.",
    )
    parser.add_argument(
        "--skip-trials",
        action="store_true",
        help="Skip scanning opt_results.csv for within-study head-to-head trial comparisons.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating PDF figures (only print summary and save CSV tables).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    opt_root = Path(args.optimisations_dir)

    datasets = load_dataset_list(
        include_datasets=args.datasets,
        exclude_datasets=args.exclude_datasets,
    )
    expected_per_ds = len(SEEDS) * len(model_order)
    expected_total = len(datasets) * expected_per_ds

    print(f"Scanning DECODE optimisations in: {opt_root}")
    print(f"Expected grid: {len(datasets)} datasets x {len(SEEDS)} seeds x {len(model_order)} models = {expected_total} optimisations")

    opt_df, missing_df, trial_h2h_df = load_decode_optimisations(
        opt_root=opt_root,
        datasets=datasets,
        seeds=SEEDS,
        models=model_order,
        load_trials=not args.skip_trials,
    )

    if opt_df.empty:
        print("No hyperparams.yaml files were found matching the expected dataset/seed/model layout.")
        raise SystemExit(0)

    # Completeness audit
    ds_counts = opt_df.groupby("dataset").size()
    complete_datasets = sorted(ds_counts[ds_counts == expected_per_ds].index.tolist())
    partial_datasets = sorted(ds_counts[(ds_counts > 0) & (ds_counts < expected_per_ds)].index.tolist())
    missing_datasets = sorted(set(datasets) - set(ds_counts.index.tolist()))

    print(
        f"Found {len(opt_df)}/{expected_total} optimisations across {len(ds_counts)}/{len(datasets)} datasets "
        f"({len(complete_datasets)} complete with {expected_per_ds}/{expected_per_ds}, "
        f"{len(partial_datasets)} partial, {len(missing_datasets)} missing)."
    )

    if args.require_complete_datasets:
        if not complete_datasets:
            print("No datasets have all 30 optimisations present; rerun without --require-complete-datasets.")
            raise SystemExit(0)
        datasets = complete_datasets
        opt_df = opt_df[opt_df["dataset"].isin(complete_datasets)].reset_index(drop=True)
        if not trial_h2h_df.empty:
            trial_h2h_df = trial_h2h_df[trial_h2h_df["dataset"].isin(complete_datasets)].reset_index(
                drop=True
            )
        print(f"Filtered to {len(complete_datasets)} complete datasets ({len(opt_df)} optimisations).")

    os.makedirs(target_results_path, exist_ok=True)
    os.makedirs(target_fig_path, exist_ok=True)

    meta_df = load_dataset_metadata()
    tables = build_summary_tables(
        opt_df=opt_df,
        datasets=datasets,
        meta_df=meta_df,
        trial_h2h_df=trial_h2h_df,
    )
    tables["missing_optimisations"] = missing_df

    # Save CSVs
    for name, df in tables.items():
        out_csv = target_results_path / f"{name}.csv"
        df.to_csv(out_csv, index=False)

    # Print key summaries to stdout
    print("\n=== 1. Criterion Family Summary ===")
    print(
        tables["overall_family_summary"][
            [
                "group_label",
                "n_criteria_in_space",
                "count",
                "pct",
                "search_space_prior_pct",
                "per_criterion_avg_pct",
                "enrichment_vs_prior",
            ]
        ].to_string(index=False)
    )

    print("\n=== 2. Individual Impurity Criterion Counts ===")
    print(
        tables["overall_criterion_counts"][
            [
                "criterium_label",
                "family_label",
                "count",
                "pct",
                "search_space_prior_pct",
                "enrichment_vs_prior",
                "median_fidelity",
            ]
        ].to_string(index=False)
    )

    print("\n=== 3. Breakdown by Black-Box Model (%) ===")
    print(
        tables["model_criteria_breakdown"][
            [
                "model_label",
                "total",
                "hard_count",
                "hard_pct",
                "soft_count",
                "soft_pct",
                "mixed_count",
                "mixed_pct",
                "soft_or_mixed_pct",
            ]
        ].to_string(index=False)
    )

    print("\n=== 4. Statistical Tests ===")
    if not tables["statistical_tests_summary"].empty:
        print(tables["statistical_tests_summary"].to_string(index=False))

    if "trial_head_to_head_summary" in tables:
        print("\n=== 5. Within-Study Head-to-Head Trial Comparison (opt_results.csv) ===")
        print(tables["trial_head_to_head_summary"].to_string(index=False))

    found_ds_df = tables["dataset_criteria_breakdown"]
    found_ds_df = found_ds_df[found_ds_df["n_found"] > 0]
    n_any_soft_dom = int((found_ds_df["soft_or_mixed_count"] > found_ds_df["hard_count"]).sum())
    n_pure_soft_dom = int((found_ds_df["soft_count"] > found_ds_df["hard_count"]).sum())
    print(
        f"\nDataset-level dominance (across {len(found_ds_df)} datasets with results): "
        f"Any Soft (Soft + Mixed) > Hard in {n_any_soft_dom}/{len(found_ds_df)} datasets "
        f"({100.0 * n_any_soft_dom / len(found_ds_df):.1f}%); "
        f"Pure Soft > Hard in {n_pure_soft_dom}/{len(found_ds_df)} datasets "
        f"({100.0 * n_pure_soft_dom / len(found_ds_df):.1f}%)."
    )

    print(f"\nSaved {len(tables)} CSV tables to: {target_results_path}")

    # Generate PDF figures
    if not args.no_plots:
        plot_overall_criteria_distribution(
            tables["overall_criterion_counts"],
            tables["overall_family_summary"],
            len(opt_df),
            target_fig_path / "overall_criteria_distribution.pdf",
        )
        plot_family_by_model(
            tables["model_criteria_breakdown"],
            target_fig_path / "criteria_family_by_model.pdf",
        )
        plot_model_criterion_heatmap(
            tables["model_criteria_breakdown"],
            target_fig_path / "criteria_heatmap_model_x_criterion.pdf",
        )
        plot_dataset_soft_share_distribution(
            tables["dataset_criteria_breakdown"],
            target_fig_path / "dataset_soft_vs_hard_share.pdf",
        )
        plot_seed_consistency(
            tables["seed_criteria_breakdown"],
            target_fig_path / "seed_consistency_criteria_families.pdf",
        )
        print(f"Saved 5 PDF figures to: {target_fig_path}")
