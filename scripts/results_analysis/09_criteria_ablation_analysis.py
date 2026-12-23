"""
    Statistical analysis and visualization for the controlled DECODE splitting-criterion
    ablation study produced by `scripts/evaluate_framework/04_criteria_ablation.py`.

    Goal:
        Compare all 10 canonical OptDECODE impurity criteria across three families
        (Hard: gini, log_loss; Soft: soft_gini, soft_log_loss, mutual_info, js, brier;
        Hybrid: gini+js, gini+mutual_info, gini+brier) built under identical fixed
        neutral constraints, evaluated at Full depth and Post-hoc Pruned depths (5 and 3)
        on Expanded (Sobol), Decision-Boundary, and Empirical (Real) test sets, plus
        tree-complexity parity diagnostics.

    Statistical methodology (matching aux_functions.py & Section 5 of the paper):
        - Strict complete-block filtering per (dataset, model, seed) across all 10 criteria
        - Averaged across retained seeds per (dataset, model, criterion)
        - Dataset-level independent blocks (averaging across retained black-box teachers)
        - Friedman omnibus test + Iman-Davenport F + Kendall's W
        - All-pairs two-sided Wilcoxon signed-rank with Holm-Bonferroni correction
        - Matched-pairs rank-biserial correlation (r_rb) & dataset-level 95% BCa CIs
        - Cardinality-fair family comparisons (Family Mean AND 1-vs-1-vs-1 Best Representative)

    Inputs:
        - results/criteria_ablation/seed_<seed>/{real_perf,real_xai,sobol_xai,neighbour_fid,complexity}_metrics.csv
        - results/criteria_ablation/seed_<seed>/counters.json
        - results/criteria_ablation/seed_<seed>/run_config.yaml (optional metadata)

    Outputs:
        - results/post_processing/09_criteria_ablation_analysis/*.csv
        - results/post_processing/09_criteria_ablation_analysis/latex_tables.tex
        - figures/09_criteria_ablation_analysis/*.pdf

    Examples:
        python scripts/results_analysis/09_criteria_ablation_analysis.py
        python scripts/results_analysis/09_criteria_ablation_analysis.py --results-dir results/criteria_ablation_d10
        python scripts/results_analysis/09_criteria_ablation_analysis.py --no-plots
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from munch import Munch

# Ensure sibling aux_functions.py is importable regardless of working directory
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from aux_functions import (  # noqa: E402
    _bootstrap_mean_ci,
    _build_complete_block_matrix,
    _wilcoxon_pair_stats,
    compute_reference_vs_comparators_summary,
    filter_surrogate_results,
    holm_bonferroni_adjust,
    run_friedman_wilcoxon_analysis,
)
from decode_comparison.utils import load_configs  # noqa: E402

###############################################################################
############################# BASE CONFIGURATIONS #############################
###############################################################################

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
configs = load_configs()

DEFAULT_SEEDS = [5, 29, 47, 71, 97]
MODEL_NAMES = {
    "logreg": "LogReg",
    "gaussian": "GaussianNB",
    "rf": "RF",
    "svm": "SVM",
    "knn": "KNN",
    "mlp": "MLP",
}
MODEL_ORDER = ["logreg", "gaussian", "rf", "svm", "knn", "mlp"]

HARD_CRITERIA = ["gini", "log_loss"]
SOFT_CRITERIA = ["soft_gini", "soft_log_loss", "mutual_info", "js", "brier"]
HYBRID_CRITERIA = ["gini+js", "gini+mutual_info", "gini+brier"]
CANONICAL_CRITERIA = HARD_CRITERIA + SOFT_CRITERIA + HYBRID_CRITERIA

CRITERION_TO_FAMILY = {
    **{c: "hard" for c in HARD_CRITERIA},
    **{c: "soft" for c in SOFT_CRITERIA},
    **{c: "hybrid" for c in HYBRID_CRITERIA},
}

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

FAMILY_ORDER = ["hard", "soft", "hybrid"]
FAMILY_LABELS = {
    "hard": "Hard-label",
    "soft": "Soft-label",
    "hybrid": "Hybrid (Hard + Soft)",
}
FAMILY_SHORT_LABELS = {
    "hard": "Hard",
    "soft": "Soft",
    "hybrid": "Hybrid",
}

# Plotting style (matches scripts 03..08 with clean fallback when TeX is absent)
sns.set_style("ticks")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["axes.titlesize"] = 15
plt.rcParams["axes.labelsize"] = 13
plt.rcParams["xtick.labelsize"] = 11
plt.rcParams["ytick.labelsize"] = 11
plt.rcParams["legend.fontsize"] = 10.5
plt.rcParams["font.size"] = 13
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

FAMILY_COLORS = {
    "hard": palettes.red_palette[5],
    "soft": palettes.blue_palette[6],
    "hybrid": palettes.green_palette[5],
}

FAMILY_MARKERS = {
    "hard": "s",
    "soft": "o",
    "hybrid": "^",
}

METRIC_DISPLAY = {
    "sobol_fidelity": "Expanded Fidelity",
    "boundary_fidelity": "Decision-Boundary Fidelity",
    "real_fidelity": "Empirical Test Fidelity",
    "sobol_kappa": r"Expanded Cohen's $\kappa$",
    "boundary_kappa": r"Decision-Boundary Cohen's $\kappa$",
    "real_mcc": "Empirical Test MCC",
}


def _tex_escape(text: str) -> str:
    """Escape LaTeX special characters when Matplotlib TeX rendering is active."""
    if not USE_TEX:
        return str(text)
    return (
        str(text)
        .replace("\\", r"\textbackslash ")
        .replace("&", r"\&")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace(">", r"$>$")
        .replace("<", r"$<$")
    )


def variant_id_for_regime(crit_key: str, depth_regime: str) -> str:
    if depth_regime == "full":
        return crit_key
    return f"{crit_key}__{depth_regime}"


def regime_display_label(depth_regime: str, full_depth: int | None = None) -> str:
    if depth_regime == "full":
        return f"Full (Depth {full_depth})" if full_depth is not None else "Full"
    if depth_regime.startswith("pruned_"):
        d = depth_regime.split("_", 1)[1]
        return f"Pruned (Depth {d})"
    return depth_regime


def regime_short_label(depth_regime: str, full_depth: int | None = None) -> str:
    if depth_regime == "full":
        return f"D{full_depth} (Full)" if full_depth is not None else "Full"
    if depth_regime.startswith("pruned_"):
        d = depth_regime.split("_", 1)[1]
        return f"P{d}"
    return depth_regime


def _fmt_p_plain(p: float) -> str:
    if not np.isfinite(p):
        return "nan"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def _fmt_p_latex(p: float) -> str:
    if not np.isfinite(p):
        return "--"
    if p == 0.0:
        return r"$< 10^{-16}$"
    if p < 1e-4:
        mant, exp = f"{p:.2e}".split("e")
        return rf"${mant} \times 10^{{{int(exp)}}}$"
    return rf"${p:.4f}$"


def _sig_stars(p: float) -> str:
    if not np.isfinite(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


###############################################################################
################################ DATA LOADING #################################
###############################################################################


def detect_available_seeds(results_dir: Path, requested_seeds: list[int]) -> list[int]:
    """Return requested seeds that actually have CSVs and counters.json on disk."""
    available = []
    for seed in requested_seeds:
        sdir = results_dir / f"seed_{seed}"
        if (sdir / "sobol_xai_metrics.csv").exists() and (sdir / "counters.json").exists():
            available.append(seed)
    return available


def load_run_metadata(results_dir: Path, seeds: list[int]) -> dict:
    """Load run_config.yaml from the first available seed directory."""
    for seed in seeds:
        cfg_path = results_dir / f"seed_{seed}" / "run_config.yaml"
        if cfg_path.exists():
            with open(cfg_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
    return {}


def load_suite_across_seeds(
    results_dir: Path,
    seeds: list[int],
    filename: str,
    exclude_datasets: set[str],
    include_datasets: set[str] | None = None,
) -> pd.DataFrame:
    """Concatenate a suite CSV across seeds, adding the `seed` column."""
    frames = []
    for seed in seeds:
        csv_path = results_dir / f"seed_{seed}" / filename
        if not csv_path.exists() or csv_path.stat().st_size == 0:
            continue
        df = pd.read_csv(csv_path)
        if df.empty:
            continue
        df["seed"] = int(seed)
        frames.append(df)

    if not frames:
        return pd.DataFrame()

    full_df = pd.concat(frames, ignore_index=True)
    if exclude_datasets:
        full_df = full_df.loc[~full_df["dataset"].isin(exclude_datasets)].copy()
    if include_datasets is not None:
        full_df = full_df.loc[full_df["dataset"].isin(include_datasets)].copy()
    return full_df.reset_index(drop=True)


def detect_depth_regimes(df: pd.DataFrame) -> tuple[list[str], int | None]:
    """Discover present depth regimes ordered deepest -> shallowest (full, pruned_5, pruned_3)."""
    if df.empty or "depth_regime" not in df.columns:
        return [], None

    full_depth = None
    if "target_depth" in df.columns:
        full_rows = df.loc[df["depth_regime"] == "full", "target_depth"].dropna()
        if not full_rows.empty:
            full_depth = int(full_rows.iloc[0])

    regimes = sorted(df["depth_regime"].dropna().unique().tolist())
    pruned = []
    for r in regimes:
        if r.startswith("pruned_"):
            try:
                pruned.append((int(r.split("_", 1)[1]), r))
            except ValueError:
                pruned.append((0, r))
    # Deepest pruned depth first (e.g., pruned_5 then pruned_3)
    pruned_sorted = [r for _, r in sorted(pruned, key=lambda x: x[0], reverse=True)]
    ordered = (["full"] if "full" in regimes else []) + pruned_sorted
    return ordered, full_depth


def prepare_filtered_seed_averaged_tables(
    raw_suites: dict[str, pd.DataFrame],
    results_dir: Path,
    seeds: list[int],
    depth_regimes: list[str],
    use_exact_fidelity: bool = True,
    require_all_seeds: bool = False,
) -> tuple[dict[str, dict[str, pd.DataFrame]], dict[str, pd.DataFrame]]:
    """
    Filter each suite strictly via `filter_surrogate_results` per depth regime so all
    10 criteria are evaluated on identical complete (dataset, model, seed) blocks.

    Returns:
        by_regime_metric[depth_regime][metric_key] -> seed-averaged DataFrame with
            columns ['dataset', 'model', 'surrogate' (= canonical crit_key), metric_key]
        filtered_seed_level[suite_name] -> dict[depth_regime -> seed-level filtered df]
    """
    fid_col = "fidelity_exact" if use_exact_fidelity else "fidelity"

    # Build unified metric extraction specs: (metric_key, suite_name, source_col)
    metric_specs = [
        ("sobol_fidelity", "sobol_xai", fid_col),
        ("sobol_kappa", "sobol_xai", "kappa"),
        ("sobol_jaccard", "sobol_xai", "jaccard"),
        ("boundary_fidelity", "neighbour_fid", fid_col),
        ("boundary_kappa", "neighbour_fid", "kappa"),
        ("boundary_jaccard", "neighbour_fid", "jaccard_global"),
        ("real_fidelity", "real_xai", fid_col),
        ("real_correctness", "real_xai", "correctness"),
        ("real_kappa", "real_xai", "kappa"),
        ("real_jaccard", "real_xai", "jaccard"),
        ("real_mcc", "real_perf", "mcc"),
        ("real_f1", "real_perf", "f1_score"),
        ("fit_time", "real_perf", "fit_time"),
        ("total_nodes", "complexity", "total_nodes"),
        ("n_leaves", "complexity", "n_leaves"),
        ("max_depth", "complexity", "max_depth"),
        ("avg_rule_length", "complexity", "avg_rule_length"),
    ]

    by_regime_metric: dict[str, dict[str, pd.DataFrame]] = {r: {} for r in depth_regimes}
    filtered_seed_level: dict[str, dict[str, pd.DataFrame]] = {r: {} for r in depth_regimes}

    for regime in depth_regimes:
        selected_variants = [variant_id_for_regime(c, regime) for c in CANONICAL_CRITERIA]
        variant_to_crit = {variant_id_for_regime(c, regime): c for c in CANONICAL_CRITERIA}

        # Filter each metric independently on its required column so e.g. undefined kappa
        # on single-class predictions does not drop valid fidelity blocks.
        for metric_key, suite_name, src_col in metric_specs:
            raw_df = raw_suites.get(suite_name, pd.DataFrame())
            if raw_df.empty:
                continue
            col_to_use = src_col
            if col_to_use not in raw_df.columns:
                if col_to_use == "fidelity_exact" and "fidelity" in raw_df.columns:
                    col_to_use = "fidelity"
                else:
                    continue

            filtered_df, _, _ = filter_surrogate_results(
                results_df=raw_df,
                counters_base_path=results_dir,
                seeds=seeds,
                selected_surrogates=selected_variants,
                required_metrics=[col_to_use],
                require_all_seeds=require_all_seeds,
            )
            if filtered_df.empty:
                continue

            filtered_df = filtered_df.copy()
            filtered_df["surrogate"] = filtered_df["surrogate"].map(variant_to_crit)
            filtered_df[metric_key] = pd.to_numeric(filtered_df[col_to_use], errors="coerce")

            if metric_key in ("sobol_fidelity", "boundary_fidelity", "real_fidelity", "total_nodes"):
                filtered_seed_level[regime][metric_key] = filtered_df[
                    ["dataset", "model", "seed", "surrogate", metric_key]
                ].copy()

            avg_df = (
                filtered_df.groupby(["dataset", "model", "surrogate"], as_index=False)[metric_key]
                .mean()
            )
            by_regime_metric[regime][metric_key] = avg_df

    return by_regime_metric, filtered_seed_level


###############################################################################
########################### STATISTICAL ANALYSES ##############################
###############################################################################


def build_criterion_summary_table(
    by_regime_metric: dict[str, dict[str, pd.DataFrame]],
    omnibus_lookup: dict[tuple[str, str], pd.DataFrame],
    depth_regimes: list[str],
    full_depth: int | None,
) -> pd.DataFrame:
    """Dataset-level mean, median, std, and Global average rank for all 10 criteria per depth."""
    metrics_to_summarize = [
        "sobol_fidelity",
        "sobol_kappa",
        "sobol_jaccard",
        "boundary_fidelity",
        "boundary_kappa",
        "boundary_jaccard",
        "real_fidelity",
        "real_kappa",
        "real_correctness",
        "real_mcc",
        "total_nodes",
        "n_leaves",
        "max_depth",
        "avg_rule_length",
        "fit_time",
    ]

    rows = []
    for regime in depth_regimes:
        regime_data = by_regime_metric.get(regime, {})
        # Build dataset-level mean matrices per metric (N independent datasets)
        ds_matrices: dict[str, pd.DataFrame] = {}
        for m in metrics_to_summarize:
            if m in regime_data and not regime_data[m].empty:
                ds_matrices[m] = _build_complete_block_matrix(
                    df=regime_data[m],
                    metric=m,
                    methods=CANONICAL_CRITERIA,
                    model_order=MODEL_ORDER,
                    scope="global",
                )

        for crit in CANONICAL_CRITERIA:
            row = {
                "depth_regime": regime,
                "depth_label": regime_display_label(regime, full_depth),
                "criterium": crit,
                "criterium_label": CRITERION_LABELS[crit],
                "family": CRITERION_TO_FAMILY[crit],
                "family_label": FAMILY_LABELS[CRITERION_TO_FAMILY[crit]],
            }
            for m in metrics_to_summarize:
                mat = ds_matrices.get(m)
                if mat is not None and not mat.empty and crit in mat.columns:
                    vals = mat[crit].to_numpy(dtype=float)
                    row[f"{m}_mean"] = float(np.mean(vals))
                    row[f"{m}_median"] = float(np.median(vals))
                    row[f"{m}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                    row[f"{m}_n_ds"] = int(len(vals))
                else:
                    row[f"{m}_mean"] = np.nan
                    row[f"{m}_median"] = np.nan
                    row[f"{m}_std"] = np.nan
                    row[f"{m}_n_ds"] = 0

            # Pull Global Friedman average rank for primary metrics
            for rank_m in ("sobol_fidelity", "boundary_fidelity", "real_fidelity", "real_mcc"):
                omni = omnibus_lookup.get((regime, rank_m))
                rank_col = f"rank_{crit}"
                if omni is not None and not omni.empty and rank_col in omni.columns:
                    glob = omni.loc[omni["scope"] == "global", rank_col]
                    row[f"{rank_m}_global_rank"] = float(glob.iloc[0]) if not glob.empty else np.nan
                else:
                    row[f"{rank_m}_global_rank"] = np.nan

            rows.append(row)

    return pd.DataFrame(rows)


def run_family_mean_analysis(
    by_regime_metric: dict[str, dict[str, pd.DataFrame]],
    depth_regimes: list[str],
    target_metrics: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """
    Cardinality-fair Family Comparison (View 1: Family Mean).
    Computes the mean score across criteria within each family (Hard, Soft, Hybrid)
    per (dataset, model), then runs 3-way Friedman + Holm-Wilcoxon + paired BCa CIs.
    """
    all_omni = []
    all_pw = []
    all_paired_ci = []
    p_mats_lookup = {}

    for regime in depth_regimes:
        for metric in target_metrics:
            df_m = by_regime_metric.get(regime, {}).get(metric)
            if df_m is None or df_m.empty:
                continue

            fam_df = df_m.copy()
            fam_df["surrogate"] = fam_df["surrogate"].map(CRITERION_TO_FAMILY)
            fam_df = (
                fam_df.groupby(["dataset", "model", "surrogate"], as_index=False)[metric]
                .mean()
            )

            omni, pw, pmats = run_friedman_wilcoxon_analysis(
                df=fam_df,
                metric=metric,
                surrogates=FAMILY_ORDER,
                model_order=MODEL_ORDER,
                higher_is_better=True,
                analysis_name=f"family_mean_{regime}_{metric}",
            )
            if not omni.empty:
                omni.insert(0, "depth_regime", regime)
                all_omni.append(omni)
            if not pw.empty:
                pw.insert(0, "depth_regime", regime)
                all_pw.append(pw)
            p_mats_lookup[(regime, metric)] = pmats

            # Global paired differences with 95% BCa CIs: Soft - Hard, Hybrid - Hard, Hybrid - Soft
            if not pw.empty:
                for ref, comp in [("soft", "hard"), ("hybrid", "hard"), ("hybrid", "soft")]:
                    summary = compute_reference_vs_comparators_summary(
                        df=fam_df,
                        metric=metric,
                        reference=ref,
                        comparators=[comp],
                        all_surrogates=FAMILY_ORDER,
                        model_order=MODEL_ORDER,
                        pairwise_df=pw,
                        scope="global",
                        scale=100.0,
                    )
                    summary.insert(0, "depth_regime", regime)
                    summary.insert(1, "aggregation", "family_mean")
                    all_paired_ci.append(summary)

    omni_df = pd.concat(all_omni, ignore_index=True) if all_omni else pd.DataFrame()
    pw_df = pd.concat(all_pw, ignore_index=True) if all_pw else pd.DataFrame()
    paired_df = pd.concat(all_paired_ci, ignore_index=True) if all_paired_ci else pd.DataFrame()
    return omni_df, pw_df, paired_df, p_mats_lookup


def run_family_best_representative_analysis(
    by_regime_metric: dict[str, dict[str, pd.DataFrame]],
    criterion_omnibus_lookup: dict[tuple[str, str], pd.DataFrame],
    depth_regimes: list[str],
    target_metrics: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Cardinality-fair Family Comparison (View 2: 1-vs-1-vs-1 Best Global Representative).
    For each (depth_regime, metric), picks the single globally top-ranked criterion
    from Hard, Soft, and Hybrid (using the 10-way Global Friedman rank) and runs a
    clean 3-way paired Friedman + Holm-Wilcoxon + 95% BCa CI comparison.
    """
    all_omni = []
    all_pw = []
    all_paired_ci = []
    rep_records = []

    family_members = {
        "hard": HARD_CRITERIA,
        "soft": SOFT_CRITERIA,
        "hybrid": HYBRID_CRITERIA,
    }

    for regime in depth_regimes:
        for metric in target_metrics:
            df_m = by_regime_metric.get(regime, {}).get(metric)
            omni_10 = criterion_omnibus_lookup.get((regime, metric))
            if df_m is None or df_m.empty or omni_10 is None or omni_10.empty:
                continue

            glob_row = omni_10.loc[omni_10["scope"] == "global"]
            if glob_row.empty:
                continue
            glob_row = glob_row.iloc[0]

            reps: dict[str, str] = {}
            for fam, members in family_members.items():
                best_c = min(members, key=lambda c: float(glob_row.get(f"rank_{c}", np.inf)))
                reps[fam] = best_c

            rep_records.append(
                {
                    "depth_regime": regime,
                    "metric": metric,
                    "rep_hard": reps["hard"],
                    "rep_soft": reps["soft"],
                    "rep_hybrid": reps["hybrid"],
                }
            )

            rep_to_fam = {v: k for k, v in reps.items()}
            sub_df = df_m.loc[df_m["surrogate"].isin(list(reps.values()))].copy()
            sub_df["surrogate"] = sub_df["surrogate"].map(rep_to_fam)

            omni, pw, _ = run_friedman_wilcoxon_analysis(
                df=sub_df,
                metric=metric,
                surrogates=FAMILY_ORDER,
                model_order=MODEL_ORDER,
                higher_is_better=True,
                analysis_name=f"family_best_rep_{regime}_{metric}",
            )
            if not omni.empty:
                omni.insert(0, "depth_regime", regime)
                omni["rep_hard"] = reps["hard"]
                omni["rep_soft"] = reps["soft"]
                omni["rep_hybrid"] = reps["hybrid"]
                all_omni.append(omni)
            if not pw.empty:
                pw.insert(0, "depth_regime", regime)
                pw["rep_hard"] = reps["hard"]
                pw["rep_soft"] = reps["soft"]
                pw["rep_hybrid"] = reps["hybrid"]
                all_pw.append(pw)

                for ref, comp in [("soft", "hard"), ("hybrid", "hard"), ("hybrid", "soft")]:
                    summary = compute_reference_vs_comparators_summary(
                        df=sub_df,
                        metric=metric,
                        reference=ref,
                        comparators=[comp],
                        all_surrogates=FAMILY_ORDER,
                        model_order=MODEL_ORDER,
                        pairwise_df=pw,
                        scope="global",
                        scale=100.0,
                    )
                    summary.insert(0, "depth_regime", regime)
                    summary.insert(1, "aggregation", "best_representative_1v1v1")
                    summary["rep_reference"] = reps[ref]
                    summary["rep_comparator"] = reps[comp]
                    all_paired_ci.append(summary)

    omni_df = pd.concat(all_omni, ignore_index=True) if all_omni else pd.DataFrame()
    pw_df = pd.concat(all_pw, ignore_index=True) if all_pw else pd.DataFrame()
    paired_df = pd.concat(all_paired_ci, ignore_index=True) if all_paired_ci else pd.DataFrame()
    reps_df = pd.DataFrame(rep_records)
    return omni_df, pw_df, paired_df, reps_df


def run_pruning_degradation_analysis(
    by_regime_metric: dict[str, dict[str, pd.DataFrame]],
    depth_regimes: list[str],
    fidelity_metrics: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute matched paired fidelity drop (pruned - full, in pp) and node reduction (%)
    for every criterion and family across pruned depths.
    """
    pruned_regimes = [r for r in depth_regimes if r != "full"]
    if "full" not in depth_regimes or not pruned_regimes:
        return pd.DataFrame(), pd.DataFrame()

    crit_rows = []
    fam_rows = []

    # Node reduction helper
    nodes_full = by_regime_metric.get("full", {}).get("total_nodes")

    for p_regime in pruned_regimes:
        nodes_pruned = by_regime_metric.get(p_regime, {}).get("total_nodes")
        node_red_map: dict[str, tuple[float, float]] = {}
        if nodes_full is not None and nodes_pruned is not None:
            merged_n = nodes_full.merge(
                nodes_pruned,
                on=["dataset", "model", "surrogate"],
                suffixes=("_full", "_pruned"),
            )
            if not merged_n.empty:
                merged_n["node_red_pct"] = (
                    100.0
                    * (merged_n["total_nodes_full"] - merged_n["total_nodes_pruned"])
                    / merged_n["total_nodes_full"].replace(0, np.nan)
                )
                ds_n = merged_n.groupby(["dataset", "surrogate"], as_index=False)["node_red_pct"].mean()
                for c, grp in ds_n.groupby("surrogate"):
                    vals = grp["node_red_pct"].dropna().to_numpy(dtype=float)
                    if vals.size:
                        node_red_map[c] = (float(np.mean(vals)), float(np.median(vals)))

        for metric in fidelity_metrics:
            df_full = by_regime_metric.get("full", {}).get(metric)
            df_pruned = by_regime_metric.get(p_regime, {}).get(metric)
            if df_full is None or df_pruned is None or df_full.empty or df_pruned.empty:
                continue

            merged = df_full.merge(
                df_pruned,
                on=["dataset", "model", "surrogate"],
                suffixes=("_full", "_pruned"),
            )
            if merged.empty:
                continue

            # Keep complete (dataset, model) blocks containing all 10 criteria
            counts = merged.groupby(["dataset", "model"])["surrogate"].nunique()
            complete_blocks = counts.loc[counts.eq(len(CANONICAL_CRITERIA))].reset_index()[
                ["dataset", "model"]
            ]
            merged = merged.merge(complete_blocks, on=["dataset", "model"], how="inner")
            if merged.empty:
                continue

            merged["delta_pp"] = 100.0 * (merged[f"{metric}_pruned"] - merged[f"{metric}_full"])
            ds_agg = merged.groupby(["dataset", "surrogate"], as_index=False).agg(
                full_mean=(f"{metric}_full", "mean"),
                pruned_mean=(f"{metric}_pruned", "mean"),
                delta_pp=("delta_pp", "mean"),
            )

            for crit in CANONICAL_CRITERIA:
                sub = ds_agg.loc[ds_agg["surrogate"] == crit]
                if sub.empty:
                    continue
                deltas = sub["delta_pp"].to_numpy(dtype=float)
                ci_lo, ci_hi = _bootstrap_mean_ci(deltas)
                nr_mean, nr_med = node_red_map.get(crit, (np.nan, np.nan))
                crit_rows.append(
                    {
                        "pruned_regime": p_regime,
                        "metric": metric,
                        "criterium": crit,
                        "criterium_label": CRITERION_LABELS[crit],
                        "family": CRITERION_TO_FAMILY[crit],
                        "n_datasets": int(len(deltas)),
                        "full_mean": float(sub["full_mean"].mean()),
                        "pruned_mean": float(sub["pruned_mean"].mean()),
                        "mean_drop_pp": float(np.mean(deltas)),
                        "ci_low_95_pp": float(ci_lo),
                        "ci_high_95_pp": float(ci_hi),
                        "median_drop_pp": float(np.median(deltas)),
                        "mean_node_reduction_pct": nr_mean,
                        "median_node_reduction_pct": nr_med,
                    }
                )

            # Family-mean pruning degradation summary
            ds_agg["family"] = ds_agg["surrogate"].map(CRITERION_TO_FAMILY)
            fam_ds = ds_agg.groupby(["dataset", "family"], as_index=False).agg(
                full_mean=("full_mean", "mean"),
                pruned_mean=("pruned_mean", "mean"),
                delta_pp=("delta_pp", "mean"),
            )
            piv_drop = fam_ds.pivot(index="dataset", columns="family", values="delta_pp").dropna()
            for fam in FAMILY_ORDER:
                sub = fam_ds.loc[fam_ds["family"] == fam]
                if sub.empty:
                    continue
                deltas = sub["delta_pp"].to_numpy(dtype=float)
                ci_lo, ci_hi = _bootstrap_mean_ci(deltas)
                row = {
                    "pruned_regime": p_regime,
                    "metric": metric,
                    "family": fam,
                    "family_label": FAMILY_LABELS[fam],
                    "n_datasets": int(len(deltas)),
                    "full_mean": float(sub["full_mean"].mean()),
                    "pruned_mean": float(sub["pruned_mean"].mean()),
                    "mean_drop_pp": float(np.mean(deltas)),
                    "ci_low_95_pp": float(ci_lo),
                    "ci_high_95_pp": float(ci_hi),
                    "median_drop_pp": float(np.median(deltas)),
                }
                if fam != "hard" and not piv_drop.empty and {"hard", fam}.issubset(piv_drop.columns):
                    st = _wilcoxon_pair_stats(
                        piv_drop[fam].to_numpy(dtype=float),
                        piv_drop["hard"].to_numpy(dtype=float),
                    )
                    row["diff_drop_vs_hard_pp"] = st["mean_diff"]
                    row["p_raw_drop_vs_hard"] = st["p_raw"]
                else:
                    row["diff_drop_vs_hard_pp"] = np.nan
                    row["p_raw_drop_vs_hard"] = np.nan
                fam_rows.append(row)

    crit_df = pd.DataFrame(crit_rows)
    fam_df = pd.DataFrame(fam_rows)
    if not fam_df.empty and "p_raw_drop_vs_hard" in fam_df.columns:
        fam_df["p_holm_drop_vs_hard"] = np.nan
        for (p_reg, met), idx in fam_df.groupby(["pruned_regime", "metric"]).groups.items():
            mask = fam_df.loc[idx, "p_raw_drop_vs_hard"].notna()
            valid_idx = fam_df.loc[idx].index[mask]
            if len(valid_idx) > 0:
                fam_df.loc[valid_idx, "p_holm_drop_vs_hard"] = holm_bonferroni_adjust(
                    fam_df.loc[valid_idx, "p_raw_drop_vs_hard"].to_numpy(dtype=float)
                )
    return crit_df, fam_df


def build_complexity_parity_table(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Extract tree-complexity & runtime parity check across criteria and depth regimes."""
    cols = [
        "depth_regime",
        "depth_label",
        "criterium",
        "criterium_label",
        "family",
        "total_nodes_mean",
        "total_nodes_median",
        "n_leaves_mean",
        "max_depth_mean",
        "avg_rule_length_mean",
        "fit_time_mean",
        "fit_time_median",
        "sobol_fidelity_mean",
        "boundary_fidelity_mean",
    ]
    keep = [c for c in cols if c in summary_df.columns]
    return summary_df[keep].copy()


def generate_latex_tables(
    summary_df: pd.DataFrame,
    fam_mean_paired_df: pd.DataFrame,
    fam_rep_paired_df: pd.DataFrame,
    depth_regimes: list[str],
    full_depth: int | None,
    out_path: Path,
) -> None:
    """Write ready-to-paste booktabs LaTeX tables matching Section 5 style."""
    lines = [
        "% Auto-generated by scripts/results_analysis/09_criteria_ablation_analysis.py",
        "",
    ]

    # Table 1: 10-criterion summary for each depth regime
    for regime in depth_regimes:
        sub = summary_df.loc[summary_df["depth_regime"] == regime].copy()
        if sub.empty:
            continue
        r_label = regime_display_label(regime, full_depth)
        lines.extend(
            [
                r"\begin{table*}[pos=htb]",
                r"    \centering",
                r"    \footnotesize",
                r"    \renewcommand{\arraystretch}{1.15}",
                rf"    \caption{{Controlled splitting-criterion ablation summary at {r_label} under identical fixed building constraints. Values report dataset-level means across retained black-box teachers; average Friedman ranks ($1 = \text{{best}}$, $10 = \text{{worst}}$) are shown in parentheses. Best values per column are in \textbf{{bold}}.}}",
                rf"    \label{{tab:ablation_criteria_{regime}}}",
                r"    \begin{tabular}{llcccccc}",
                r"        \toprule",
                r"        Family & Criterion & Sobol Fid. (Rank) & Bnd. Fid. (Rank) & Real Fid. (Rank) & Real MCC & Nodes & Avg.\ Rule Len. \\",
                r"        \midrule",
            ]
        )

        best_sobol = sub["sobol_fidelity_mean"].max()
        best_bnd = sub["boundary_fidelity_mean"].max()
        best_real = sub["real_fidelity_mean"].max()
        best_mcc = sub["real_mcc_mean"].max()

        prev_fam = None
        for _, r in sub.iterrows():
            fam = r["family"]
            if prev_fam is not None and fam != prev_fam:
                lines.append(r"        \midrule")
            prev_fam = fam

            def _fmt_val_rank(val, rnk, best_v):
                if not np.isfinite(val):
                    return "--"
                v_str = f"{val:.3f}"
                if np.isfinite(best_v) and abs(val - best_v) < 1e-9:
                    v_str = rf"\mathbf{{{v_str}}}"
                if np.isfinite(rnk):
                    return rf"${v_str}$ (${rnk:.2f}$)"
                return rf"${v_str}$"

            s_cell = _fmt_val_rank(r.get("sobol_fidelity_mean", np.nan), r.get("sobol_fidelity_global_rank", np.nan), best_sobol)
            b_cell = _fmt_val_rank(r.get("boundary_fidelity_mean", np.nan), r.get("boundary_fidelity_global_rank", np.nan), best_bnd)
            r_cell = _fmt_val_rank(r.get("real_fidelity_mean", np.nan), r.get("real_fidelity_global_rank", np.nan), best_real)
            mcc_v = r.get("real_mcc_mean", np.nan)
            mcc_cell = (
                rf"$\mathbf{{{mcc_v:.3f}}}$"
                if np.isfinite(mcc_v) and np.isfinite(best_mcc) and abs(mcc_v - best_mcc) < 1e-9
                else (rf"${mcc_v:.3f}$" if np.isfinite(mcc_v) else "--")
            )
            nodes_v = r.get("total_nodes_mean", np.nan)
            nodes_cell = rf"${nodes_v:.1f}$" if np.isfinite(nodes_v) else "--"
            rl_v = r.get("avg_rule_length_mean", np.nan)
            rl_cell = rf"${rl_v:.2f}$" if np.isfinite(rl_v) else "--"

            lines.append(
                f"        {FAMILY_SHORT_LABELS[fam]} & {r['criterium_label']} & "
                f"{s_cell} & {b_cell} & {r_cell} & {mcc_cell} & {nodes_cell} & {rl_cell} \\\\"
            )

        lines.extend(
            [
                r"        \bottomrule",
                r"    \end{tabular}",
                r"\end{table*}",
                "",
            ]
        )

    # Table 2: Cardinality-fair family paired comparisons (Family Mean & 1v1v1 Best Rep)
    for title_tag, tbl_df in [
        ("Family Mean", fam_mean_paired_df),
        ("1-vs-1-vs-1 Best Representative", fam_rep_paired_df),
    ]:
        if tbl_df.empty:
            continue
        slug = title_tag.lower().replace(" ", "_").replace("-", "_")
        lines.extend(
            [
                r"\begin{table*}[pos=htb]",
                r"    \centering",
                r"    \footnotesize",
                r"    \renewcommand{\arraystretch}{1.15}",
                rf"    \caption{{Cardinality-fair family-level paired fidelity comparisons ({title_tag}) across full and pruned tree depths ($\Delta$ in percentage points, pp, with dataset-level 95\% BCa bootstrap CIs and Holm-adjusted two-sided Wilcoxon $p$-values).}}",
                rf"    \label{{tab:ablation_family_{slug}}}",
                r"    \begin{tabular}{lllccccc}",
                r"        \toprule",
                r"        Depth & Metric & Comparison & Mean $\Delta$ (pp) & 95\% CI (pp) & W / T / L & $r_{\mathrm{rb}}$ & $p_{\mathrm{Holm}}$ \\",
                r"        \midrule",
            ]
        )
        for _, r in tbl_df.iterrows():
            comp_str = f"{FAMILY_SHORT_LABELS.get(r['reference'], r['reference'])} $-$ {FAMILY_SHORT_LABELS.get(r['comparator'], r['comparator'])}"
            if "rep_reference" in r and pd.notna(r.get("rep_reference")):
                comp_str += f" ({CRITERION_LABELS.get(r['rep_reference'], r['rep_reference'])} vs. {CRITERION_LABELS.get(r['rep_comparator'], r['rep_comparator'])})"
            metric_short = {
                "sobol_fidelity": "Sobol Fid.",
                "boundary_fidelity": "Bnd. Fid.",
                "real_fidelity": "Real Fid.",
            }.get(r["metric"], r["metric"])
            lines.append(
                f"        {regime_short_label(r['depth_regime'], full_depth)} & {metric_short} & {comp_str} & "
                f"${r['mean_diff']:+.2f}$ & $[{r['ci_low_95']:+.2f},\\ {r['ci_high_95']:+.2f}]$ & "
                f"${int(r['wins_ref'])}$ / ${int(r['ties'])}$ / ${int(r['losses_ref'])}$ & "
                f"${r['rank_biserial_r']:+.3f}$ & {_fmt_p_latex(r['p_holm'])} \\\\"
            )
        lines.extend(
            [
                r"        \bottomrule",
                r"    \end{tabular}",
                r"\end{table*}",
                "",
            ]
        )

    out_path.write_text("\n".join(lines), encoding="utf-8")


###############################################################################
############################## PLOT FUNCTIONS #################################
###############################################################################


def _draw_rank_heatmap_on_ax(
    ax,
    omnibus_df: pd.DataFrame,
    p_matrices: dict[str, pd.DataFrame] | None,
    panel_title: str,
    show_yticklabels: bool = True,
    alpha: float = 0.05,
    annot_fontsize: float = 9.0,
) -> None:
    """Draw a 7x10 average-rank heatmap grouped as Hard | Soft | Hybrid with row-best boxes."""
    scopes = [*MODEL_ORDER, "global"]
    available_scopes = [sc for sc in scopes if sc in set(omnibus_df["scope"])]
    k = len(CANONICAL_CRITERIA)
    rank_cols = [f"rank_{c}" for c in CANONICAL_CRITERIA]

    rank_df = (
        omnibus_df.set_index("scope")
        .reindex(available_scopes)[rank_cols]
        .rename(columns={f"rank_{c}": c for c in CANONICAL_CRITERIA})
    )

    annot = pd.DataFrame("", index=available_scopes, columns=CANONICAL_CRITERIA, dtype=object)
    best_cells = []
    for r_idx, sc in enumerate(available_scopes):
        row_vals = rank_df.loc[sc]
        if row_vals.isna().all():
            continue
        best_crit = row_vals.idxmin()
        best_cells.append((r_idx, CANONICAL_CRITERIA.index(best_crit)))
        p_mat = p_matrices.get(sc) if p_matrices else None

        for c in CANONICAL_CRITERIA:
            val = float(row_vals[c])
            if not np.isfinite(val):
                annot.loc[sc, c] = ""
            elif c == best_crit:
                annot.loc[sc, c] = rf"$\mathbf{{{val:.2f}}}$"
            elif (
                p_mat is not None
                and best_crit in p_mat.index
                and c in p_mat.columns
                and pd.notna(p_mat.loc[best_crit, c])
                and float(p_mat.loc[best_crit, c]) >= alpha
            ):
                annot.loc[sc, c] = rf"${val:.2f}^\dagger$"
            else:
                annot.loc[sc, c] = rf"${val:.2f}$"

    row_labels = []
    for sc in available_scopes:
        n_ds = int(omnibus_df.loc[omnibus_df["scope"].eq(sc), "n_datasets"].iloc[0])
        base_lbl = "Global" if sc == "global" else MODEL_NAMES.get(sc, sc)
        row_labels.append(_tex_escape(f"{base_lbl} ({n_ds})"))

    sns.heatmap(
        rank_df,
        ax=ax,
        annot=annot,
        fmt="",
        cmap="RdBu_r",
        vmin=1.0,
        vmax=float(k),
        center=(1.0 + k) / 2.0,
        linewidths=0.6,
        linecolor="white",
        cbar=False,
        yticklabels=row_labels if show_yticklabels else False,
        annot_kws={"fontsize": annot_fontsize},
    )

    # Divider above Global row
    if "global" in available_scopes:
        ax.axhline(available_scopes.index("global"), color="#222222", linewidth=1.8)

    # Vertical dashed dividers separating Hard (2) | Soft (5) | Hybrid (3)
    ax.axvline(len(HARD_CRITERIA), color="#222222", linestyle="--", linewidth=1.3)
    ax.axvline(len(HARD_CRITERIA) + len(SOFT_CRITERIA), color="#222222", linestyle="--", linewidth=1.3)

    # Crisp outline around each row's best-ranked criterion
    for r_idx, c_idx in best_cells:
        ax.add_patch(
            plt.Rectangle(
                (c_idx, r_idx), 1, 1, fill=False, edgecolor="#111111", linewidth=1.4, zorder=5
            )
        )

    # Family group headers above columns (y=1.015 in axes-fraction coords sits right above heatmap)
    group_centers = [
        (len(HARD_CRITERIA) / 2.0, "Hard", FAMILY_COLORS["hard"]),
        (len(HARD_CRITERIA) + len(SOFT_CRITERIA) / 2.0, "Soft", FAMILY_COLORS["soft"]),
        (
            len(HARD_CRITERIA) + len(SOFT_CRITERIA) + len(HYBRID_CRITERIA) / 2.0,
            "Hybrid",
            FAMILY_COLORS["hybrid"],
        ),
    ]
    for x_pos, grp_lbl, color in group_centers:
        ax.text(
            x_pos, 1.015, _tex_escape(grp_lbl),
            ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=color,
            transform=ax.get_xaxis_transform(),
        )

    col_labels = [_tex_escape(CRITERION_LABELS[c]) for c in CANONICAL_CRITERIA]
    ax.set_xticklabels(col_labels, rotation=32, ha="right", fontsize=9.5)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title(_tex_escape(panel_title), fontsize=12.0, pad=22)

    if show_yticklabels:
        ax.set_yticks(np.arange(len(row_labels)) + 0.5)
        ax.set_yticklabels(row_labels, rotation=0, fontsize=10.0)
    else:
        ax.tick_params(axis="y", left=False, labelleft=False)
    return row_labels


def plot_side_by_side_criteria_rank_heatmaps(
    omnibus_lookup: dict[tuple[str, str], pd.DataFrame],
    p_mat_lookup: dict[tuple[str, str], dict],
    regime: str,
    full_depth: int | None,
    save_path: Path,
) -> None:
    """Figure 1: Side-by-side 7x10 average-rank heatmaps (Sobol vs. Boundary) at Full depth."""
    left_omni = omnibus_lookup.get((regime, "sobol_fidelity"))
    right_omni = omnibus_lookup.get((regime, "boundary_fidelity"))
    if left_omni is None or right_omni is None or left_omni.empty or right_omni.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.4), sharey=True, layout="constrained")
    d_lbl = regime_display_label(regime, full_depth)
    row_labels = _draw_rank_heatmap_on_ax(
        axes[0],
        left_omni,
        p_mat_lookup.get((regime, "sobol_fidelity")),
        f"(a) Expanded (Sobol) Fidelity — {d_lbl}",
        show_yticklabels=True,
    )
    _draw_rank_heatmap_on_ax(
        axes[1],
        right_omni,
        p_mat_lookup.get((regime, "boundary_fidelity")),
        f"(b) Decision-Boundary Fidelity — {d_lbl}",
        show_yticklabels=False,
    )
    # Re-apply shared y-ticks and labels on axes[0] after drawing both panels
    axes[0].set_yticks(np.arange(len(row_labels)) + 0.5)
    axes[0].set_yticklabels(row_labels, rotation=0, fontsize=10.0)

    cbar = fig.colorbar(axes[0].collections[0], ax=axes, shrink=0.88, pad=0.02)
    cbar.set_label(r"Average rank ($1 = \mathrm{best},\ 10 = \mathrm{worst}$)", fontsize=11.0)
    fig.text(
        0.46, -0.03,
        r"Bold / boxed: lowest (best) average rank per row. $\dagger$: statistically indistinguishable from row best (Holm-adjusted Wilcoxon, $p_{\mathrm{Holm}} \ge 0.05$).",
        ha="center", va="top", fontsize=9.2, color="#333333",
    )
    fig.savefig(save_path, bbox_inches="tight", dpi=220)
    plt.close(fig)


def plot_criteria_rank_heatmaps_across_depths(
    omnibus_lookup: dict[tuple[str, str], pd.DataFrame],
    p_mat_lookup: dict[tuple[str, str], dict],
    depth_regimes: list[str],
    metric: str,
    full_depth: int | None,
    save_path: Path,
) -> None:
    """Figures 2 & 3: Multi-panel rank heatmaps across Full -> Pruned-5 -> Pruned-3."""
    valid_regimes = [
        r for r in depth_regimes
        if (r, metric) in omnibus_lookup and not omnibus_lookup[(r, metric)].empty
    ]
    if not valid_regimes:
        return

    n_panels = len(valid_regimes)
    fig, axes = plt.subplots(
        1, n_panels, figsize=(7.6 * n_panels, 5.4), sharey=True, layout="constrained"
    )
    axes_list = [axes] if n_panels == 1 else list(axes)
    panel_letters = [f"({chr(ord('a') + i)})" for i in range(n_panels)]
    first_row_labels = None

    for idx, (ax, regime) in enumerate(zip(axes_list, valid_regimes)):
        lbls = _draw_rank_heatmap_on_ax(
            ax,
            omnibus_lookup[(regime, metric)],
            p_mat_lookup.get((regime, metric)),
            f"{panel_letters[idx]} {regime_display_label(regime, full_depth)}",
            show_yticklabels=(idx == 0),
            annot_fontsize=8.2 if n_panels >= 3 else 9.0,
        )
        if idx == 0:
            first_row_labels = lbls
    if first_row_labels is not None:
        axes_list[0].set_yticks(np.arange(len(first_row_labels)) + 0.5)
        axes_list[0].set_yticklabels(first_row_labels, rotation=0, fontsize=10.0)

    cbar = fig.colorbar(axes_list[0].collections[0], ax=axes_list, shrink=0.88, pad=0.015)
    cbar.set_label(r"Average rank ($1 = \mathrm{best},\ 10 = \mathrm{worst}$)", fontsize=11.0)
    fig.suptitle(
        _tex_escape(f"{METRIC_DISPLAY.get(metric, metric)}: Criterion Rankings Across Tree Depths"),
        fontsize=14.0,
        y=1.04,
    )
    fig.text(
        0.46, -0.03,
        r"Bold / boxed: lowest (best) average rank per row. $\dagger$: statistically indistinguishable from row best ($p_{\mathrm{Holm}} \ge 0.05$).",
        ha="center", va="top", fontsize=9.2, color="#333333",
    )
    fig.savefig(save_path, bbox_inches="tight", dpi=220)
    plt.close(fig)


def plot_family_comparison_across_depths(
    fam_mean_omni_df: pd.DataFrame,
    fam_mean_paired_df: pd.DataFrame,
    fam_rep_paired_df: pd.DataFrame,
    depth_regimes: list[str],
    full_depth: int | None,
    save_path: Path,
) -> None:
    """
    Figure 4: Cardinality-fair family comparison across Full, Pruned-5, Pruned-3.
      Top row: Global average Friedman rank (1=best, 3=worst) under Family Mean.
      Bottom row: Paired gain over Hard (delta pp + 95% BCa CI) for Soft & Hybrid
                  comparing Family Mean vs. 1-vs-1-vs-1 Best Representative.
    """
    metrics = ["sobol_fidelity", "boundary_fidelity", "real_fidelity"]
    valid_metrics = [
        m for m in metrics
        if not fam_mean_omni_df.empty and (fam_mean_omni_df["metric"] == m).any()
    ]
    if not valid_metrics:
        return

    fig, axes = plt.subplots(
        2, len(valid_metrics), figsize=(5.2 * len(valid_metrics), 7.6), layout="constrained"
    )
    if len(valid_metrics) == 1:
        axes = np.asarray(axes).reshape(2, 1)

    x = np.arange(len(depth_regimes))
    x_labels = [_tex_escape(regime_short_label(r, full_depth)) for r in depth_regimes]
    width = 0.25

    for col_idx, metric in enumerate(valid_metrics):
        # Top panel: Average Friedman rank (Family Mean)
        ax_top = axes[0, col_idx]
        sub_omni = fam_mean_omni_df.loc[
            (fam_mean_omni_df["metric"] == metric) & (fam_mean_omni_df["scope"] == "global")
        ].set_index("depth_regime")

        for f_idx, fam in enumerate(FAMILY_ORDER):
            ranks = [
                float(sub_omni.loc[r, f"rank_{fam}"]) if r in sub_omni.index else np.nan
                for r in depth_regimes
            ]
            bars = ax_top.bar(
                x + (f_idx - 1) * width,
                ranks,
                width=width * 0.9,
                color=FAMILY_COLORS[fam],
                edgecolor="black",
                linewidth=0.8,
                label=_tex_escape(FAMILY_SHORT_LABELS[fam]),
            )
            for bar, val in zip(bars, ranks):
                if np.isfinite(val):
                    ax_top.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        val + 0.05,
                        f"{val:.2f}",
                        ha="center", va="bottom", fontsize=8.8,
                    )

        panel_tag = f"({chr(ord('a') + col_idx)})"
        ax_top.set_title(
            f"{panel_tag} {_tex_escape(METRIC_DISPLAY[metric])}",
            fontsize=12.5,
            pad=10,
        )
        ax_top.set_xticks(x, x_labels)
        ax_top.set_ylim(0, 3.45)
        ax_top.axhline(2.0, color="#666666", linestyle=":", linewidth=0.9)
        ax_top.grid(axis="y", linestyle=":", alpha=0.45)
        if col_idx == 0:
            ax_top.set_ylabel("Avg. Family Rank (lower = better)")

        # Bottom panel: Paired Delta vs. Hard (pp) with 95% BCa CI
        ax_bot = axes[1, col_idx]
        ax_bot.axhline(0.0, color="#333333", linestyle="--", linewidth=1.0)

        series_specs = [
            ("Soft vs. Hard (Mean)", fam_mean_paired_df, "soft", -0.24, FAMILY_COLORS["soft"], "o"),
            ("Hybrid vs. Hard (Mean)", fam_mean_paired_df, "hybrid", -0.08, FAMILY_COLORS["hybrid"], "^"),
            ("Soft vs. Hard (Best 1v1)", fam_rep_paired_df, "soft", 0.08, FAMILY_COLORS["soft"], "s"),
            ("Hybrid vs. Hard (Best 1v1)", fam_rep_paired_df, "hybrid", 0.24, FAMILY_COLORS["hybrid"], "D"),
        ]
        for lbl, src_df, ref_fam, offset, color, marker in series_specs:
            if src_df.empty:
                continue
            sub_p = src_df.loc[
                (src_df["metric"] == metric)
                & (src_df["reference"] == ref_fam)
                & (src_df["comparator"] == "hard")
            ].set_index("depth_regime")
            ys, err_lo, err_hi, sigs = [], [], [], []
            for r in depth_regimes:
                if r in sub_p.index:
                    row = sub_p.loc[r]
                    if isinstance(row, pd.DataFrame):
                        row = row.iloc[0]
                    y = float(row["mean_diff"])
                    ys.append(y)
                    err_lo.append(max(0.0, y - float(row["ci_low_95"])))
                    err_hi.append(max(0.0, float(row["ci_high_95"]) - y))
                    sigs.append(_sig_stars(float(row["p_holm"])))
                else:
                    ys.append(np.nan)
                    err_lo.append(0.0)
                    err_hi.append(0.0)
                    sigs.append("")
            is_filled = "(Mean)" in lbl
            ax_bot.errorbar(
                x + offset,
                ys,
                yerr=[err_lo, err_hi],
                fmt=marker,
                color=color,
                markerfacecolor=color if is_filled else "white",
                markeredgecolor=color,
                markeredgewidth=1.4,
                markersize=6.5,
                capsize=3.5,
                elinewidth=1.3,
                label=_tex_escape(lbl),
            )
            for xi, yv, hi, sg in zip(x + offset, ys, err_hi, sigs):
                if np.isfinite(yv) and sg and sg != "ns":
                    ax_bot.annotate(
                        sg,
                        (xi, yv + hi),
                        textcoords="offset points",
                        xytext=(0, 4),
                        ha="center", va="bottom", fontsize=7.8, color=color,
                    )

        ax_bot.set_xticks(x, x_labels)
        ax_bot.grid(axis="y", linestyle=":", alpha=0.45)
        if col_idx == 0:
            ax_bot.set_ylabel(r"Paired $\Delta$ Fidelity vs. Hard (pp)")

    axes[0, -1].legend(loc="upper right", ncol=3, fontsize=9.0, frameon=True)
    handles_b, labels_b = axes[1, 0].get_legend_handles_labels()
    fig.legend(
        handles_b, labels_b, loc="lower center", ncol=4, fontsize=9.5, frameon=True,
        bbox_to_anchor=(0.5, -0.045),
    )
    fig.savefig(save_path, bbox_inches="tight", dpi=220)
    plt.close(fig)


def plot_paired_gain_vs_best_hard_forest(
    paired_vs_hard_df: pd.DataFrame,
    depth_regimes: list[str],
    full_depth: int | None,
    save_path: Path,
) -> None:
    """
    Figure 5: Forest plot of paired Delta Fidelity (pp, 95% BCa CI) of all 8 Soft/Hybrid
    criteria vs. the stronger Hard baseline (chosen per metric/depth), across Full/P5/P3.
    """
    if paired_vs_hard_df.empty:
        return

    metrics = ["sobol_fidelity", "boundary_fidelity", "real_fidelity"]
    valid_metrics = [m for m in metrics if (paired_vs_hard_df["metric"] == m).any()]
    if not valid_metrics:
        return

    soft_and_hybrid = SOFT_CRITERIA + HYBRID_CRITERIA
    y_positions = np.arange(len(soft_and_hybrid))
    depth_offsets = np.linspace(-0.22, 0.22, len(depth_regimes)) if len(depth_regimes) > 1 else [0.0]
    depth_markers = ["o", "s", "^", "D"]

    fig, axes = plt.subplots(
        1, len(valid_metrics), figsize=(5.2 * len(valid_metrics), 5.6), sharey=True, layout="constrained"
    )
    axes_list = [axes] if len(valid_metrics) == 1 else list(axes)

    for ax_idx, (ax, metric) in enumerate(zip(axes_list, valid_metrics)):
        ax.axvline(0.0, color="#222222", linestyle="--", linewidth=1.1)
        ax.axhline(len(SOFT_CRITERIA) - 0.5, color="#888888", linestyle=":", linewidth=1.0)

        for d_idx, regime in enumerate(depth_regimes):
            sub = paired_vs_hard_df.loc[
                (paired_vs_hard_df["metric"] == metric)
                & (paired_vs_hard_df["depth_regime"] == regime)
                & (paired_vs_hard_df["is_best_hard_comparator"] == True)  # noqa: E712
            ].set_index("reference")

            for y_i, crit in enumerate(soft_and_hybrid):
                if crit not in sub.index:
                    continue
                row = sub.loc[crit]
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[0]
                val = float(row["mean_diff"])
                lo = max(0.0, val - float(row["ci_low_95"]))
                hi = max(0.0, float(row["ci_high_95"]) - val)
                fam = CRITERION_TO_FAMILY[crit]
                color = FAMILY_COLORS[fam]
                sig = bool(row["significant_holm_05"])
                ax.errorbar(
                    val,
                    y_i + depth_offsets[d_idx],
                    xerr=[[lo], [hi]],
                    fmt=depth_markers[d_idx % len(depth_markers)],
                    color=color,
                    markerfacecolor=color if sig else "white",
                    markeredgecolor=color,
                    markeredgewidth=1.3,
                    markersize=6.0,
                    capsize=2.8,
                    elinewidth=1.2,
                )

        ax.set_title(_tex_escape(METRIC_DISPLAY[metric]), fontsize=11.8)
        ax.set_xlabel(r"Paired $\Delta$ Fidelity vs. Best Hard (pp)")
        ax.grid(axis="x", linestyle=":", alpha=0.45)
        if ax_idx == 0:
            ax.set_yticks(y_positions)
            ax.set_yticklabels([_tex_escape(CRITERION_LABELS[c]) for c in soft_and_hybrid], fontsize=10.0)
            ax.invert_yaxis()

    legend_handles = [
        Line2D([0], [0], color="#333333", marker=depth_markers[i % len(depth_markers)], linestyle="None",
               markersize=6.5, label=_tex_escape(regime_display_label(r, full_depth)))
        for i, r in enumerate(depth_regimes)
    ] + [
        Patch(facecolor=FAMILY_COLORS["soft"], edgecolor="black", label="Soft-label"),
        Patch(facecolor=FAMILY_COLORS["hybrid"], edgecolor="black", label="Hybrid"),
        Line2D([0], [0], color="#333333", marker="o", markerfacecolor="white", linestyle="None",
               markersize=6.5, label=r"Hollow: $p_{\mathrm{Holm}} \ge 0.05$"),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", ncol=len(legend_handles),
        fontsize=9.2, frameon=True, bbox_to_anchor=(0.5, -0.06),
    )
    fig.savefig(save_path, bbox_inches="tight", dpi=220)
    plt.close(fig)


def plot_pruning_fidelity_complexity_trajectories(
    summary_df: pd.DataFrame,
    depth_regimes: list[str],
    full_depth: int | None,
    save_path: Path,
) -> None:
    """
    Figure 6: Fidelity vs. Mean Total Nodes along the Pruned-3 -> Pruned-5 -> Full
    trajectory for each family mean (thick curves) and individual criteria (points).
    """
    if summary_df.empty or "total_nodes_mean" not in summary_df.columns:
        return

    # Order shallowest -> deepest for left-to-right trajectory
    ordered_regimes = list(reversed(depth_regimes))
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), layout="constrained")
    panels = [
        ("sobol_fidelity_mean", "(a) Expanded (Sobol) Fidelity vs. Tree Size"),
        ("boundary_fidelity_mean", "(b) Decision-Boundary Fidelity vs. Tree Size"),
    ]

    for ax, (y_col, title) in zip(axes, panels):
        if y_col not in summary_df.columns:
            continue
        for fam in FAMILY_ORDER:
            fam_sub = summary_df.loc[summary_df["family"] == fam]
            color = FAMILY_COLORS[fam]
            marker = FAMILY_MARKERS[fam]

            # Individual criterion faint scatter
            ax.scatter(
                fam_sub["total_nodes_mean"],
                fam_sub[y_col],
                color=color,
                marker=marker,
                s=36,
                alpha=0.45,
                edgecolors="none",
            )

            # Family mean trajectory across depths
            xs, ys = [], []
            for r in ordered_regimes:
                r_sub = fam_sub.loc[fam_sub["depth_regime"] == r]
                if not r_sub.empty:
                    xs.append(float(r_sub["total_nodes_mean"].mean()))
                    ys.append(float(r_sub[y_col].mean()))
            if xs:
                ax.plot(
                    xs, ys, color=color, marker=marker, markersize=8.5,
                    linewidth=2.2, markeredgecolor="black", markeredgewidth=0.8,
                    label=_tex_escape(f"{FAMILY_LABELS[fam]} (mean)"),
                )
                if fam == "hybrid":
                    for xi, yi, r in zip(xs, ys, ordered_regimes):
                        ax.annotate(
                            _tex_escape(regime_short_label(r, full_depth)),
                            (xi, yi),
                            textcoords="offset points",
                            xytext=(0, 9),
                            ha="center",
                            fontsize=9.0,
                            fontweight="bold",
                            color="#222222",
                        )

        ax.set_title(_tex_escape(title), fontsize=12.0)
        ax.set_xlabel("Mean Total Tree Nodes")
        ax.set_ylabel("Mean Fidelity")
        ax.grid(True, linestyle=":", alpha=0.5)

    axes[0].legend(loc="lower right", fontsize=9.8, frameon=True)
    fig.savefig(save_path, bbox_inches="tight", dpi=220)
    plt.close(fig)


def plot_real_vs_expanded_tradeoff(
    summary_df: pd.DataFrame,
    regime: str,
    full_depth: int | None,
    save_path: Path,
) -> None:
    """Figure 7: Real Test Fidelity & MCC vs. Sobol/Boundary Fidelity across all 10 criteria."""
    sub = summary_df.loc[summary_df["depth_regime"] == regime].copy()
    if sub.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2), layout="constrained")
    specs = [
        ("real_fidelity_mean", "sobol_fidelity_mean", "Real Test Fidelity", "Expanded (Sobol) Fidelity", "(a) Real vs. Expanded Fidelity"),
        ("real_mcc_mean", "boundary_fidelity_mean", "Real Test MCC", "Decision-Boundary Fidelity", "(b) Real MCC vs. Boundary Fidelity"),
    ]

    for ax, (x_col, y_col, x_lbl, y_lbl, title) in zip(axes, specs):
        if x_col not in sub.columns or y_col not in sub.columns:
            continue
        for _, r in sub.iterrows():
            fam = r["family"]
            ax.scatter(
                r[x_col],
                r[y_col],
                color=FAMILY_COLORS[fam],
                marker=FAMILY_MARKERS[fam],
                s=95,
                edgecolors="black",
                linewidths=0.8,
                zorder=4,
            )
            ax.annotate(
                _tex_escape(r["criterium_label"]),
                (r[x_col], r[y_col]),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=8.6,
                color="#222222",
            )
        ax.set_title(_tex_escape(f"{title} — {regime_display_label(regime, full_depth)}"), fontsize=11.5)
        ax.set_xlabel(_tex_escape(x_lbl))
        ax.set_ylabel(_tex_escape(y_lbl))
        ax.grid(True, linestyle=":", alpha=0.5)

    handles = [
        Line2D([0], [0], color=FAMILY_COLORS[f], marker=FAMILY_MARKERS[f], linestyle="None",
               markeredgecolor="black", markersize=8.0, label=_tex_escape(FAMILY_LABELS[f]))
        for f in FAMILY_ORDER
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=10.0, frameon=True, bbox_to_anchor=(0.5, -0.05))
    fig.savefig(save_path, bbox_inches="tight", dpi=220)
    plt.close(fig)


###############################################################################
#################################### MAIN #####################################
###############################################################################


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Statistical analysis and plots for the controlled DECODE criteria ablation."
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=str(PROJECT_ROOT / configs.folders.results / "criteria_ablation"),
        help="Input directory containing seed_<seed>/*.csv and counters.json",
    )
    parser.add_argument(
        "--output-results-dir",
        type=str,
        default=str(PROJECT_ROOT / configs.folders.results / "post_processing" / "09_criteria_ablation_analysis"),
        help="Output directory for post-processed CSV and LaTeX tables",
    )
    parser.add_argument(
        "--output-fig-dir",
        type=str,
        default=str(PROJECT_ROOT / configs.folders.figures / "09_criteria_ablation_analysis"),
        help="Output directory for PDF figures",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=DEFAULT_SEEDS,
        help="Seeds to aggregate (default: 5 29 47 71 97)",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Optional whitelist of dataset names to analyze",
    )
    parser.add_argument(
        "--exclude-datasets",
        nargs="*",
        default=["real_use_case"],
        help="Dataset names to exclude (default: real_use_case, matching the 71-dataset PMLB benchmark)",
    )
    parser.add_argument(
        "--require-all-seeds",
        action="store_true",
        help="Require all available seeds to succeed per (dataset, model) block",
    )
    parser.add_argument(
        "--use-rounded-fidelity",
        action="store_true",
        help="Use 3-decimal rounded fidelity instead of full-precision fidelity_exact",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating PDF figures (only print summary and save tables)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    out_results_dir = Path(args.output_results_dir)
    out_fig_dir = Path(args.output_fig_dir)

    seeds = detect_available_seeds(results_dir, args.seeds)
    if not seeds:
        print(f"No completed ablation seed folders found in: {results_dir}")
        raise SystemExit(1)

    run_meta = load_run_metadata(results_dir, seeds)
    exclude_ds = set(args.exclude_datasets or [])
    include_ds = set(args.datasets) if args.datasets else None

    print(f"Loading DECODE criteria ablation results from: {results_dir}")
    print(f"Seeds detected: {seeds} | Excluded datasets: {sorted(exclude_ds) if exclude_ds else 'none'}")
    if run_meta.get("fixed_constraints"):
        print(f"Fixed constraints (run_config.yaml): {run_meta['fixed_constraints']}")

    suite_files = {
        "real_perf": "real_perf_metrics.csv",
        "real_xai": "real_xai_metrics.csv",
        "sobol_xai": "sobol_xai_metrics.csv",
        "neighbour_fid": "neighbour_fid_metrics.csv",
        "complexity": "complexity_metrics.csv",
    }
    raw_suites = {
        k: load_suite_across_seeds(results_dir, seeds, fname, exclude_ds, include_ds)
        for k, fname in suite_files.items()
    }

    if raw_suites["sobol_xai"].empty:
        print("Loaded sobol_xai_metrics.csv is empty after filtering.")
        raise SystemExit(1)

    depth_regimes, full_depth = detect_depth_regimes(raw_suites["sobol_xai"])
    if full_depth is None and run_meta.get("fixed_constraints"):
        full_depth = run_meta["fixed_constraints"].get("max_depth")
    print(f"Detected depth regimes: {depth_regimes} (full_depth={full_depth})")

    by_regime_metric, _ = prepare_filtered_seed_averaged_tables(
        raw_suites=raw_suites,
        results_dir=results_dir,
        seeds=seeds,
        depth_regimes=depth_regimes,
        use_exact_fidelity=not args.use_rounded_fidelity,
        require_all_seeds=args.require_all_seeds,
    )

    os.makedirs(out_results_dir, exist_ok=True)
    if not args.no_plots:
        os.makedirs(out_fig_dir, exist_ok=True)

    # 1. All 10 individual criteria: Friedman omnibus + Holm-Wilcoxon rankings
    rank_metrics = [
        "sobol_fidelity",
        "boundary_fidelity",
        "real_fidelity",
        "sobol_kappa",
        "boundary_kappa",
        "real_mcc",
    ]
    all_crit_omni = []
    all_crit_pw = []
    omnibus_lookup: dict[tuple[str, str], pd.DataFrame] = {}
    p_mat_lookup: dict[tuple[str, str], dict] = {}

    for regime in depth_regimes:
        for metric in rank_metrics:
            df_m = by_regime_metric.get(regime, {}).get(metric)
            if df_m is None or df_m.empty:
                continue
            omni, pw, pmats = run_friedman_wilcoxon_analysis(
                df=df_m,
                metric=metric,
                surrogates=CANONICAL_CRITERIA,
                model_order=MODEL_ORDER,
                higher_is_better=True,
                analysis_name=f"criteria_10way_{regime}_{metric}",
            )
            omnibus_lookup[(regime, metric)] = omni
            p_mat_lookup[(regime, metric)] = pmats
            if not omni.empty:
                omni_out = omni.copy()
                omni_out.insert(0, "depth_regime", regime)
                all_crit_omni.append(omni_out)
            if not pw.empty:
                pw_out = pw.copy()
                pw_out.insert(0, "depth_regime", regime)
                all_crit_pw.append(pw_out)

    crit_omni_df = pd.concat(all_crit_omni, ignore_index=True) if all_crit_omni else pd.DataFrame()
    crit_pw_df = pd.concat(all_crit_pw, ignore_index=True) if all_crit_pw else pd.DataFrame()

    # 2. Criterion summary table across all depth regimes
    summary_df = build_criterion_summary_table(
        by_regime_metric=by_regime_metric,
        omnibus_lookup=omnibus_lookup,
        depth_regimes=depth_regimes,
        full_depth=full_depth,
    )

    # 3. Direct paired Soft & Hybrid vs. Hard baselines (both gini and log_loss)
    fidelity_metrics = ["sobol_fidelity", "boundary_fidelity", "real_fidelity"]
    paired_hard_rows = []
    for regime in depth_regimes:
        for metric in fidelity_metrics:
            df_m = by_regime_metric.get(regime, {}).get(metric)
            omni_m = omnibus_lookup.get((regime, metric))
            if df_m is None or df_m.empty or omni_m is None or omni_m.empty:
                continue
            pw_m = crit_pw_df.loc[
                (crit_pw_df["depth_regime"] == regime) & (crit_pw_df["metric"] == metric)
            ]
            glob_rows = omni_m.loc[omni_m["scope"] == "global"]
            if glob_rows.empty:
                continue
            glob_row = glob_rows.iloc[0]
            best_hard = min(HARD_CRITERIA, key=lambda c: float(glob_row.get(f"rank_{c}", np.inf)))

            for cand in SOFT_CRITERIA + HYBRID_CRITERIA:
                res = compute_reference_vs_comparators_summary(
                    df=df_m,
                    metric=metric,
                    reference=cand,
                    comparators=HARD_CRITERIA,
                    all_surrogates=CANONICAL_CRITERIA,
                    model_order=MODEL_ORDER,
                    pairwise_df=pw_m,
                    scope="global",
                    scale=100.0,
                )
                res.insert(0, "depth_regime", regime)
                res["reference_family"] = CRITERION_TO_FAMILY[cand]
                res["is_best_hard_comparator"] = res["comparator"] == best_hard
                paired_hard_rows.append(res)

    paired_vs_hard_df = (
        pd.concat(paired_hard_rows, ignore_index=True) if paired_hard_rows else pd.DataFrame()
    )

    # 4. Cardinality-fair family analyses (Family Mean & 1-vs-1-vs-1 Best Representative)
    fam_mean_omni_df, fam_mean_pw_df, fam_mean_paired_df, _ = run_family_mean_analysis(
        by_regime_metric=by_regime_metric,
        depth_regimes=depth_regimes,
        target_metrics=fidelity_metrics,
    )
    fam_rep_omni_df, fam_rep_pw_df, fam_rep_paired_df, fam_reps_df = (
        run_family_best_representative_analysis(
            by_regime_metric=by_regime_metric,
            criterion_omnibus_lookup=omnibus_lookup,
            depth_regimes=depth_regimes,
            target_metrics=fidelity_metrics,
        )
    )

    # 5. Post-hoc pruning degradation analysis
    pruning_crit_df, pruning_fam_df = run_pruning_degradation_analysis(
        by_regime_metric=by_regime_metric,
        depth_regimes=depth_regimes,
        fidelity_metrics=fidelity_metrics,
    )

    # 6. Complexity parity audit
    complexity_audit_df = build_complexity_parity_table(summary_df)

    # Save all CSV tables
    tables_to_save = {
        "criterion_summary_by_depth.csv": summary_df,
        "criterion_friedman_omnibus.csv": crit_omni_df,
        "criterion_wilcoxon_pairwise.csv": crit_pw_df,
        "soft_hybrid_vs_hard_paired.csv": paired_vs_hard_df,
        "family_mean_friedman_omnibus.csv": fam_mean_omni_df,
        "family_mean_wilcoxon_pairwise.csv": fam_mean_pw_df,
        "family_mean_paired_diffs.csv": fam_mean_paired_df,
        "family_best_rep_selection.csv": fam_reps_df,
        "family_best_rep_friedman_omnibus.csv": fam_rep_omni_df,
        "family_best_rep_wilcoxon_pairwise.csv": fam_rep_pw_df,
        "family_best_rep_paired_diffs.csv": fam_rep_paired_df,
        "pruning_degradation_by_criterion.csv": pruning_crit_df,
        "pruning_degradation_by_family.csv": pruning_fam_df,
        "complexity_parity_audit.csv": complexity_audit_df,
    }
    for fname, df in tables_to_save.items():
        if df is not None and not df.empty:
            df.to_csv(out_results_dir / fname, index=False)

    # Save LaTeX tables
    generate_latex_tables(
        summary_df=summary_df,
        fam_mean_paired_df=fam_mean_paired_df,
        fam_rep_paired_df=fam_rep_paired_df,
        depth_regimes=depth_regimes,
        full_depth=full_depth,
        out_path=out_results_dir / "latex_tables.tex",
    )

    # Print concise terminal report
    print("\n" + "=" * 95)
    print("SUMMARY: 10-CRITERION GLOBAL FIDELITY & AVERAGE FRIEDMAN RANKS (1 = best, 10 = worst)")
    print("=" * 95)
    for regime in depth_regimes:
        sub = summary_df.loc[summary_df["depth_regime"] == regime].copy()
        if sub.empty:
            continue
        print(f"\n--- {regime_display_label(regime, full_depth)} ---")
        show_cols = [
            "family",
            "criterium_label",
            "sobol_fidelity_mean",
            "sobol_fidelity_global_rank",
            "boundary_fidelity_mean",
            "boundary_fidelity_global_rank",
            "real_fidelity_mean",
            "real_fidelity_global_rank",
            "total_nodes_mean",
        ]
        avail_cols = [c for c in show_cols if c in sub.columns]
        print(sub[avail_cols].round(4).to_string(index=False))

    if not fam_mean_paired_df.empty:
        print("\n" + "=" * 95)
        print("CARDINALITY-FAIR FAMILY COMPARISON (FAMILY MEAN, DELTA IN PP)")
        print("=" * 95)
        print(
            fam_mean_paired_df[
                [
                    "depth_regime", "metric", "reference", "comparator",
                    "n_datasets", "mean_diff", "ci_low_95", "ci_high_95",
                    "wins_ref", "ties", "losses_ref", "rank_biserial_r", "p_holm",
                ]
            ].round(4).to_string(index=False)
        )

    if not fam_rep_paired_df.empty:
        print("\n" + "=" * 95)
        print("CARDINALITY-FAIR FAMILY COMPARISON (1-vs-1-vs-1 BEST GLOBAL REPRESENTATIVE, DELTA IN PP)")
        print("=" * 95)
        print(
            fam_rep_paired_df[
                [
                    "depth_regime", "metric", "reference", "comparator",
                    "rep_reference", "rep_comparator", "n_datasets",
                    "mean_diff", "ci_low_95", "ci_high_95",
                    "wins_ref", "ties", "losses_ref", "rank_biserial_r", "p_holm",
                ]
            ].round(4).to_string(index=False)
        )

    print(f"\nSaved tables & LaTeX snippets to: {out_results_dir}")

    # Generate PDF figures
    if not args.no_plots:
        if "full" in depth_regimes:
            plot_side_by_side_criteria_rank_heatmaps(
                omnibus_lookup=omnibus_lookup,
                p_mat_lookup=p_mat_lookup,
                regime="full",
                full_depth=full_depth,
                save_path=out_fig_dir / "criteria_rank_heatmaps_full_sobol_vs_boundary.pdf",
            )
            plot_real_vs_expanded_tradeoff(
                summary_df=summary_df,
                regime="full",
                full_depth=full_depth,
                save_path=out_fig_dir / "real_vs_expanded_criteria_tradeoff.pdf",
            )
        plot_criteria_rank_heatmaps_across_depths(
            omnibus_lookup=omnibus_lookup,
            p_mat_lookup=p_mat_lookup,
            depth_regimes=depth_regimes,
            metric="sobol_fidelity",
            full_depth=full_depth,
            save_path=out_fig_dir / "criteria_rank_heatmaps_across_depths_sobol.pdf",
        )
        plot_criteria_rank_heatmaps_across_depths(
            omnibus_lookup=omnibus_lookup,
            p_mat_lookup=p_mat_lookup,
            depth_regimes=depth_regimes,
            metric="boundary_fidelity",
            full_depth=full_depth,
            save_path=out_fig_dir / "criteria_rank_heatmaps_across_depths_boundary.pdf",
        )
        plot_family_comparison_across_depths(
            fam_mean_omni_df=fam_mean_omni_df,
            fam_mean_paired_df=fam_mean_paired_df,
            fam_rep_paired_df=fam_rep_paired_df,
            depth_regimes=depth_regimes,
            full_depth=full_depth,
            save_path=out_fig_dir / "family_comparison_across_depths.pdf",
        )
        plot_paired_gain_vs_best_hard_forest(
            paired_vs_hard_df=paired_vs_hard_df,
            depth_regimes=depth_regimes,
            full_depth=full_depth,
            save_path=out_fig_dir / "paired_gain_vs_best_hard_forest.pdf",
        )
        plot_pruning_fidelity_complexity_trajectories(
            summary_df=summary_df,
            depth_regimes=depth_regimes,
            full_depth=full_depth,
            save_path=out_fig_dir / "pruning_fidelity_complexity_trajectories.pdf",
        )
        print(f"Saved PDF figures to: {out_fig_dir}")


if __name__ == "__main__":
    main()
