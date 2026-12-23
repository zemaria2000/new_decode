"""
    Supplementary analysis of timeouts, errors, completion reliability, failure drivers
    (dataset dimensionality / sample size / black-box model / seed stability), and
    surrogate fitting times across all evaluated seeds.

    Inputs:
        - results/comparative_testing/seed_<seed>/counters.json
        - results/comparative_testing/seed_<seed>/real_perf_metrics.csv
        - data/all_summary_stats.tsv & data/require_encoding.yaml

    Outputs:
        - figures/07_timeout_error_analysis/*.pdf
        - results/post_processing/07_timeout_error_analysis/*.csv
"""

from __future__ import annotations

import json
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

from decode_comparison.utils import load_configs

#######################################################
################# BASE CONFIGURATIONS #################
#######################################################

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
configs = load_configs()

TIMEOUT_SECONDS = 600

SEEDS = [5, 29, 47, 71, 97]
model_names = dict(
    logreg = 'LogReg',
    gaussian = 'GaussianNB',
    rf = 'RF',
    svm = 'SVM',
    knn = 'KNN',
    mlp = 'MLP'
)
surr_model_names = dict(
    dt = 'DT',
    trepan = 'TREPAN',
    bat = 'BAT',
    alpa = 'ALPA',
    prelim_kde = 'PRELIM-KDE',
    prelim_unif = 'PRELIM-UNIF',
    prelim_smote = 'PRELIM-SMOTE',
    prelim_gmm = 'PRELIM-GMM',
    decode = 'DECODE',
    decode_opt = 'DECODE-OPT',
    decode_unl = 'DECODE-UNL',
    decode_opt_pruned_3 = 'DECODE-P3',
    decode_opt_pruned_5 = 'DECODE-P5',
    decode_opt_pruned_7 = 'DECODE-P7',
)
model_order = ['logreg', 'gaussian', 'rf', 'svm', 'knn', 'mlp']
surr_model_order = ['dt', 'trepan', 'bat', 'alpa', 'prelim_kde', 'prelim_unif', 'prelim_smote', 'prelim_gmm', 'decode', 'decode_opt', 'decode_unl', 'decode_opt_pruned_3', 'decode_opt_pruned_5', 'decode_opt_pruned_7']
surr_model_order_reduced = ['dt', 'trepan', 'bat', 'alpa', 'prelim_kde', 'decode', 'decode_opt', 'decode_unl']
# Hatches for each surrogate model
hatch_patterns = [
    # 1–4: Other surrogates
    "xxx", "+++", "---", "|||",
    # 5–8: PRELIM variants
    "///", "//////", "\\\\", "\\\\" * 3,
    # 9–14: DECODE variants
    "...", ".....", "oo", "oooo", "OO", "OOOO"
]
hatch_dict = dict(zip(surr_model_order, hatch_patterns))

markers = [
    # 1–4: Other surrogates
    "s", "D", "P", "X",
    # 5–8: PRELIM variants
    "^", "v", "<", ">",
    # 9–14: DECODE variants
    "o", "p", "h", "H", "8", "*"
]
marker_dict = dict(zip(surr_model_order, markers))

# Plotting style (matches 01..06_results_analysis scripts; falls back cleanly if TeX is absent)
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
palettes.custom_palette = [
    palettes.blue_palette[6],
    palettes.blue_palette[2],
    palettes.red_palette[5],
    palettes.red_palette[2],
    palettes.green_palette[5],
    palettes.green_palette[2],
    palettes.grey_palette[7],
    palettes.grey_palette[2],
]
palettes.extended_palette = [
    palettes.blue_palette[6],
    palettes.blue_palette[4],
    palettes.blue_palette[2],
    palettes.red_palette[6],
    palettes.red_palette[4],
    palettes.red_palette[2],
    palettes.green_palette[6],
    palettes.green_palette[4],
    palettes.green_palette[2],
    palettes.grey_palette[7],
    palettes.grey_palette[2],
    palettes.yellow_palette[6],
    palettes.yellow_palette[4],
    palettes.yellow_palette[2],
]

color_dict = dict(zip(surr_model_order, palettes.extended_palette[: len(surr_model_order)]))

TIMEOUT_COLOR = palettes.yellow_palette[5]
ERROR_COLOR = palettes.red_palette[5]

target_fig_path = PROJECT_ROOT / configs.folders.figures / "07_timeout_error_analysis"
target_results_path = PROJECT_ROOT / configs.folders.results / "post_processing" / "07_timeout_error_analysis"
os.makedirs(target_fig_path, exist_ok=True)
os.makedirs(target_results_path, exist_ok=True)


def _tex_escape(label: str) -> str:
    """Escape underscores when Matplotlib LaTeX rendering is active."""
    return label.replace("_", r"\_") if USE_TEX else label


#######################################################
#################### DATA LOADING #####################
#######################################################


def load_dataset_metadata() -> pd.DataFrame:
    """Load dataset size/dimensionality metadata and encoding flag."""
    data_dir = PROJECT_ROOT / configs.folders.data
    stats_df = pd.read_csv(data_dir / "all_summary_stats.tsv", sep="\t")
    with open(data_dir / "require_encoding.yaml", "r", encoding="utf-8") as f:
        req_enc = set(yaml.safe_load(f))

    keep_cols = [
        "dataset",
        "n_instances",
        "n_features",
        "n_binary_features",
        "n_categorical_features",
        "n_continuous_features",
        "n_classes",
        "imbalance",
    ]
    meta_df = stats_df[[c for c in keep_cols if c in stats_df.columns]].copy()

    # Fallback entry for real_use_case if evaluated later
    if "real_use_case" not in set(meta_df["dataset"]):
        real_csv = PROJECT_ROOT / "others" / "real_use_case" / "real_use_case.csv"
        if real_csv.exists():
            real_df = pd.read_csv(real_csv)
            y = real_df["result"]
            class_props = y.value_counts(normalize=True).to_numpy()
            k = len(class_props)
            imbalance = float(k * np.sum((class_props - 1.0 / k) ** 2) / (k - 1)) if k > 1 else 0.0
            meta_df = pd.concat(
                [
                    meta_df,
                    pd.DataFrame(
                        [
                            {
                                "dataset": "real_use_case",
                                "n_instances": len(real_df),
                                "n_features": real_df.shape[1] - 1,
                                "n_binary_features": np.nan,
                                "n_categorical_features": np.nan,
                                "n_continuous_features": np.nan,
                                "n_classes": k,
                                "imbalance": imbalance,
                            }
                        ]
                    ),
                ],
                ignore_index=True,
            )

    meta_df["require_encoding"] = meta_df["dataset"].isin(req_enc)
    return meta_df


def load_all_seeds_data(
    seeds: list[int],
    surrogates: list[str],
    models: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load real_perf_metrics.csv and counters.json for all seeds.

    Returns:
        perf_df: completed runs (dataset, model, surrogate, seed, fit_time, ...)
        events_df: tidy failure events (seed, model, surrogate, dataset, failure_type)
        seed_model_surr_df: aggregated counts per (seed, model, surrogate)
    """
    comp_base = PROJECT_ROOT / configs.folders.results / "comparative_testing"
    perf_frames = []
    event_rows = []
    agg_rows = []

    for seed in seeds:
        seed_dir = comp_base / f"seed_{seed}"
        perf_path = seed_dir / "real_perf_metrics.csv"
        counter_path = seed_dir / "counters.json"

        perf_seed = pd.read_csv(perf_path)
        perf_seed = perf_seed[
            perf_seed["surrogate"].isin(surrogates) & perf_seed["model"].isin(models)
        ].copy()
        perf_seed["seed"] = seed
        perf_seed["fit_time"] = pd.to_numeric(perf_seed["fit_time"], errors="coerce")
        perf_frames.append(perf_seed)

        with open(counter_path, "r", encoding="utf-8") as f:
            counters = json.load(f)

        completed_counts = (
            perf_seed.groupby(["model", "surrogate"]).size().to_dict()
        )
        n_datasets_seed = perf_seed["dataset"].nunique()

        for model in models:
            for surr in surrogates:
                to_list = sorted(set(counters["details"]["timeout"].get(model, {}).get(surr, [])))
                er_list = sorted(set(counters["details"]["error"].get(model, {}).get(surr, [])))
                n_timeout = int(counters["timeout"].get(model, {}).get(surr, len(to_list)))
                n_error = int(counters["error"].get(model, {}).get(surr, len(er_list)))
                n_completed = int(completed_counts.get((model, surr), 0))
                n_total = n_completed + n_timeout + n_error

                agg_rows.append(
                    {
                        "seed": seed,
                        "model": model,
                        "surrogate": surr,
                        "n_datasets_seed": n_datasets_seed,
                        "total_runs": n_total,
                        "completed": n_completed,
                        "timeout": n_timeout,
                        "error": n_error,
                        "total_failed": n_timeout + n_error,
                    }
                )

                for ds in to_list:
                    event_rows.append(
                        {
                            "seed": seed,
                            "model": model,
                            "surrogate": surr,
                            "dataset": ds,
                            "failure_type": "timeout",
                        }
                    )
                for ds in er_list:
                    event_rows.append(
                        {
                            "seed": seed,
                            "model": model,
                            "surrogate": surr,
                            "dataset": ds,
                            "failure_type": "error",
                        }
                    )

    perf_df = pd.concat(perf_frames, ignore_index=True)
    events_df = pd.DataFrame(
        event_rows,
        columns=["seed", "model", "surrogate", "dataset", "failure_type"],
    )
    seed_model_surr_df = pd.DataFrame(agg_rows)
    return perf_df, events_df, seed_model_surr_df


#######################################################
################## SUMMARY TABLES #####################
#######################################################


def build_summary_tables(
    perf_df: pd.DataFrame,
    events_df: pd.DataFrame,
    seed_model_surr_df: pd.DataFrame,
    meta_df: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Compute all CSV summary tables."""
    # 1. Per-seed × surrogate breakdown
    seed_surr_df = (
        seed_model_surr_df.groupby(["seed", "surrogate"], as_index=False)[
            ["total_runs", "completed", "timeout", "error", "total_failed"]
        ]
        .sum()
    )
    seed_surr_df["completion_rate_pct"] = 100.0 * seed_surr_df["completed"] / seed_surr_df["total_runs"]
    seed_surr_df["timeout_rate_pct"] = 100.0 * seed_surr_df["timeout"] / seed_surr_df["total_runs"]
    seed_surr_df["error_rate_pct"] = 100.0 * seed_surr_df["error"] / seed_surr_df["total_runs"]
    seed_surr_df["failure_rate_pct"] = 100.0 * seed_surr_df["total_failed"] / seed_surr_df["total_runs"]

    seed_fit_med = (
        perf_df.groupby(["seed", "surrogate"], as_index=False)["fit_time"]
        .median()
        .rename(columns={"fit_time": "fit_time_median_s"})
    )
    seed_surr_df = seed_surr_df.merge(seed_fit_med, on=["seed", "surrogate"], how="left")
    seed_surr_df["surrogate"] = pd.Categorical(seed_surr_df["surrogate"], categories=surr_model_order, ordered=True)
    seed_surr_df = seed_surr_df.sort_values(["seed", "surrogate"]).reset_index(drop=True)

    # 2. Overall reliability summary per surrogate
    overall_df = (
        seed_surr_df.groupby("surrogate", observed=False, as_index=False)
        .agg(
            total_runs=("total_runs", "sum"),
            completed=("completed", "sum"),
            timeout=("timeout", "sum"),
            error=("error", "sum"),
            total_failed=("total_failed", "sum"),
            timeout_mean_per_seed=("timeout", "mean"),
            timeout_std_per_seed=("timeout", "std"),
            error_mean_per_seed=("error", "mean"),
            error_std_per_seed=("error", "std"),
            failed_mean_per_seed=("total_failed", "mean"),
            failed_std_per_seed=("total_failed", "std"),
        )
    )
    overall_df.insert(1, "surrogate_label", overall_df["surrogate"].astype(str).map(surr_model_names))
    overall_df["completion_rate_pct"] = 100.0 * overall_df["completed"] / overall_df["total_runs"]
    overall_df["timeout_rate_pct"] = 100.0 * overall_df["timeout"] / overall_df["total_runs"]
    overall_df["error_rate_pct"] = 100.0 * overall_df["error"] / overall_df["total_runs"]
    overall_df["failure_rate_pct"] = 100.0 * overall_df["total_failed"] / overall_df["total_runs"]

    # Unique affected datasets per surrogate
    affected_rows = []
    for surr in surr_model_order:
        sub = events_df[events_df["surrogate"] == surr]
        affected_rows.append(
            {
                "surrogate": surr,
                "n_affected_datasets_timeout": sub.loc[sub["failure_type"] == "timeout", "dataset"].nunique(),
                "n_affected_datasets_error": sub.loc[sub["failure_type"] == "error", "dataset"].nunique(),
                "n_affected_datasets_any": sub["dataset"].nunique(),
            }
        )
    overall_df = overall_df.merge(pd.DataFrame(affected_rows), on="surrogate", how="left")

    # Fit-time overall stats per surrogate
    fit_overall_rows = []
    for surr in surr_model_order:
        ft = perf_df.loc[perf_df["surrogate"] == surr, "fit_time"].dropna()
        q25, med, q75, p90, p95 = np.percentile(ft, [25, 50, 75, 90, 95]) if len(ft) else [np.nan] * 5
        fit_overall_rows.append(
            {
                "surrogate": surr,
                "fit_time_median_s": med,
                "fit_time_q25_s": q25,
                "fit_time_q75_s": q75,
                "fit_time_iqr_s": q75 - q25,
                "fit_time_mean_s": float(ft.mean()) if len(ft) else np.nan,
                "fit_time_std_s": float(ft.std()) if len(ft) else np.nan,
                "fit_time_p90_s": p90,
                "fit_time_p95_s": p95,
                "fit_time_max_s": float(ft.max()) if len(ft) else np.nan,
                "pct_completed_over_60s": 100.0 * float((ft > 60).mean()) if len(ft) else np.nan,
                "pct_completed_over_300s": 100.0 * float((ft > 300).mean()) if len(ft) else np.nan,
            }
        )
    fit_overall_df = pd.DataFrame(fit_overall_rows)
    overall_df = overall_df.merge(fit_overall_df, on="surrogate", how="left")

    # 3. Black-box model × surrogate breakdown
    model_surr_df = (
        seed_model_surr_df.groupby(["model", "surrogate"], as_index=False)[
            ["total_runs", "completed", "timeout", "error", "total_failed"]
        ]
        .sum()
    )
    model_surr_df["completion_rate_pct"] = 100.0 * model_surr_df["completed"] / model_surr_df["total_runs"]
    model_surr_df["timeout_rate_pct"] = 100.0 * model_surr_df["timeout"] / model_surr_df["total_runs"]
    model_surr_df["error_rate_pct"] = 100.0 * model_surr_df["error"] / model_surr_df["total_runs"]
    model_surr_df["failure_rate_pct"] = 100.0 * model_surr_df["total_failed"] / model_surr_df["total_runs"]

    fit_ms_rows = []
    for m in model_order:
        for s in surr_model_order:
            ft = perf_df.loc[(perf_df["model"] == m) & (perf_df["surrogate"] == s), "fit_time"].dropna()
            q25, med, q75, p95 = np.percentile(ft, [25, 50, 75, 95]) if len(ft) else [np.nan] * 4
            fit_ms_rows.append(
                {
                    "model": m,
                    "surrogate": s,
                    "fit_time_count": int(len(ft)),
                    "fit_time_median_s": med,
                    "fit_time_iqr_s": q75 - q25,
                    "fit_time_mean_s": float(ft.mean()) if len(ft) else np.nan,
                    "fit_time_p95_s": p95,
                    "fit_time_max_s": float(ft.max()) if len(ft) else np.nan,
                }
            )
    fit_ms_df = pd.DataFrame(fit_ms_rows)
    model_surr_df = model_surr_df.merge(fit_ms_df, on=["model", "surrogate"], how="left")
    model_surr_df["model"] = pd.Categorical(model_surr_df["model"], categories=model_order, ordered=True)
    model_surr_df["surrogate"] = pd.Categorical(model_surr_df["surrogate"], categories=surr_model_order, ordered=True)
    model_surr_df = model_surr_df.sort_values(["model", "surrogate"]).reset_index(drop=True)

    # 4. Dataset × surrogate failure breakdown (joined with dataset metadata)
    evaluated_datasets = sorted(perf_df["dataset"].unique())
    max_runs_per_ds = len(SEEDS) * len(model_order)
    ds_rows = []
    for ds in evaluated_datasets:
        for surr in surr_model_order:
            sub = events_df[(events_df["dataset"] == ds) & (events_df["surrogate"] == surr)]
            n_to = int((sub["failure_type"] == "timeout").sum())
            n_er = int((sub["failure_type"] == "error").sum())
            n_fail = n_to + n_er
            ds_rows.append(
                {
                    "dataset": ds,
                    "surrogate": surr,
                    "total_runs": max_runs_per_ds,
                    "timeout": n_to,
                    "error": n_er,
                    "total_failed": n_fail,
                    "failure_rate_pct": 100.0 * n_fail / max_runs_per_ds,
                    "timeout_rate_pct": 100.0 * n_to / max_runs_per_ds,
                    "error_rate_pct": 100.0 * n_er / max_runs_per_ds,
                    "n_seeds_affected": int(sub["seed"].nunique()),
                    "n_models_affected": int(sub["model"].nunique()),
                }
            )
    dataset_fail_df = pd.DataFrame(ds_rows).merge(meta_df, on="dataset", how="left")
    dataset_fail_df = dataset_fail_df.sort_values(
        ["surrogate", "total_failed", "dataset"], ascending=[True, False, True]
    ).reset_index(drop=True)

    # 5. Dataset characteristics grouped by outcome (completed vs timeout vs error)
    # Build full run-level outcome table for all evaluated (seed, model, surrogate, dataset)
    completed_outcomes = perf_df[["seed", "model", "surrogate", "dataset"]].copy()
    completed_outcomes["outcome"] = "completed"
    failed_outcomes = events_df.rename(columns={"failure_type": "outcome"})[
        ["seed", "model", "surrogate", "dataset", "outcome"]
    ]
    all_outcomes = pd.concat([completed_outcomes, failed_outcomes], ignore_index=True).merge(
        meta_df, on="dataset", how="left"
    )

    char_rows = []
    for surr in surr_model_order:
        sub_s = all_outcomes[all_outcomes["surrogate"] == surr]
        for outcome in ("completed", "timeout", "error"):
            sub_o = sub_s[sub_s["outcome"] == outcome]
            if sub_o.empty:
                continue
            char_rows.append(
                {
                    "surrogate": surr,
                    "surrogate_label": surr_model_names[surr],
                    "outcome": outcome,
                    "n_runs": len(sub_o),
                    "n_unique_datasets": sub_o["dataset"].nunique(),
                    "n_instances_median": float(sub_o["n_instances"].median()),
                    "n_instances_iqr": float(sub_o["n_instances"].quantile(0.75) - sub_o["n_instances"].quantile(0.25)),
                    "n_features_median": float(sub_o["n_features"].median()),
                    "n_features_iqr": float(sub_o["n_features"].quantile(0.75) - sub_o["n_features"].quantile(0.25)),
                    "n_classes_median": float(sub_o["n_classes"].median()),
                    "imbalance_median": float(sub_o["imbalance"].median()),
                    "pct_require_encoding": 100.0 * float(sub_o["require_encoding"].mean()),
                }
            )
    char_by_outcome_df = pd.DataFrame(char_rows)

    # 6. Long-format failure events enriched with metadata
    events_enriched_df = events_df.merge(meta_df, on="dataset", how="left").sort_values(
        ["surrogate", "failure_type", "dataset", "seed", "model"]
    ).reset_index(drop=True)

    return {
        "overall_reliability_summary": overall_df,
        "model_surrogate_failure_breakdown": model_surr_df,
        "seed_surrogate_failure_breakdown": seed_surr_df,
        "dataset_failure_breakdown": dataset_fail_df,
        "dataset_characteristics_by_outcome": char_by_outcome_df,
        "fit_time_summary": fit_ms_df,
        "failure_events_long": events_enriched_df,
    }


#######################################################
#################### PLOT FUNCTIONS ###################
#######################################################


def plot_overall_failure_rates(overall_df: pd.DataFrame, save_path: Path) -> None:
    """Horizontal stacked bar chart of Timeout % and Error % per surrogate."""
    df = overall_df.copy()
    df["surrogate"] = pd.Categorical(df["surrogate"], categories=surr_model_order, ordered=True)
    df = df.sort_values("surrogate").reset_index(drop=True)

    y = np.arange(len(df))
    labels = [_tex_escape(surr_model_names[s]) for s in df["surrogate"]]

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    ax.barh(
        y,
        df["timeout_rate_pct"],
        color=TIMEOUT_COLOR,
        edgecolor="black",
        linewidth=0.8,
        hatch="///",
        label=f"Timeout ($>{TIMEOUT_SECONDS}$ s)",
    )
    ax.barh(
        y,
        df["error_rate_pct"],
        left=df["timeout_rate_pct"],
        color=ERROR_COLOR,
        edgecolor="black",
        linewidth=0.8,
        hatch="xxx",
        label="Runtime Error",
    )

    max_rate = float(df["failure_rate_pct"].max())
    x_pad = max(0.35, max_rate * 0.02)
    ax.set_xlim(0, max(12.0, max_rate * 1.50))

    for i, row in df.iterrows():
        rate = row["failure_rate_pct"]
        comp = row["completion_rate_pct"]
        n_to = int(row["timeout"])
        n_er = int(row["error"])
        if n_to + n_er == 0:
            txt = f"0 failures (100.0\\%)" if USE_TEX else "0 failures (100.0%)"
        else:
            pct_str = f"{comp:.1f}\\%" if USE_TEX else f"{comp:.1f}%"
            txt = f"{n_to}T / {n_er}E ({rate:.2f}" + (r"\%" if USE_TEX else "%") + f" fail; {pct_str} ok)"
        ax.text(rate + x_pad, i, txt, va="center", ha="left", fontsize=10)

    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel(r"Failure Rate across All 2,130 Runs (\%)" if USE_TEX else "Failure Rate across All 2,130 Runs (%)")
    ax.set_title("Surrogate Reliability across 5 Seeds (Timeouts vs. Runtime Errors)")
    ax.grid(axis="x", linestyle="--", linewidth=0.7, alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_failure_heatmaps(model_surr_df: pd.DataFrame, save_path: Path) -> None:
    """Two-panel heatmap (BB Model x Surrogate) for Timeout % and Error % with counts."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 4.8), sharey=True)

    panels = [
        ("timeout_rate_pct", "timeout", "YlOrBr", f"Timeout Rate (\\%, $>$ {TIMEOUT_SECONDS} s)" if USE_TEX else f"Timeout Rate (%, > {TIMEOUT_SECONDS} s)"),
        ("error_rate_pct", "error", "Reds", r"Runtime Error Rate (\%)" if USE_TEX else "Runtime Error Rate (%)"),
    ]

    for ax, (rate_col, count_col, cmap, title) in zip(axes, panels):
        piv_rate = model_surr_df.pivot(index="model", columns="surrogate", values=rate_col).loc[model_order, surr_model_order]
        piv_cnt = model_surr_df.pivot(index="model", columns="surrogate", values=count_col).loc[model_order, surr_model_order]

        annot = np.empty(piv_rate.shape, dtype=object)
        for r in range(piv_rate.shape[0]):
            for c in range(piv_rate.shape[1]):
                cnt = int(piv_cnt.iloc[r, c])
                rt = float(piv_rate.iloc[r, c])
                annot[r, c] = "0" if cnt == 0 else f"{rt:.1f}\n({cnt})"

        vmax = max(1.0, float(piv_rate.to_numpy().max()))
        sns.heatmap(
            piv_rate,
            ax=ax,
            cmap=cmap,
            vmin=0.0,
            vmax=vmax,
            annot=annot,
            fmt="",
            annot_kws={"fontsize": 8.5},
            linewidths=0.5,
            linecolor="#dddddd",
            cbar_kws={"label": r"\% of runs (355/cell)" if USE_TEX else "% of runs (355/cell)"},
        )
        ax.set_title(title, fontsize=13)
        ax.set_xticklabels([_tex_escape(surr_model_names[s]) for s in surr_model_order], rotation=40, ha="right", fontsize=9.5)
        ax.set_yticklabels([model_names[m] for m in model_order], rotation=0, fontsize=10.5)
        ax.set_xlabel("")
        ax.set_ylabel("Black-Box Model" if ax is axes[0] else "")

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_seed_consistency(seed_surr_df: pd.DataFrame, save_path: Path) -> None:
    """Per-seed stacked counts (timeouts + errors) for surrogates with >= 1 failure."""
    failing_surrs = [
        s for s in surr_model_order
        if seed_surr_df.loc[seed_surr_df["surrogate"] == s, "total_failed"].sum() > 0
    ]
    if not failing_surrs:
        return

    n_cols = 3
    n_rows = int(np.ceil(len(failing_surrs) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(13.5, 3.6 * n_rows), sharex=True)
    axes = np.atleast_1d(axes).ravel()

    x = np.arange(len(SEEDS))
    seed_labels = [f"Seed {s}" for s in SEEDS]

    for ax, surr in zip(axes, failing_surrs):
        sub = (
            seed_surr_df[seed_surr_df["surrogate"] == surr]
            .set_index("seed")
            .reindex(SEEDS)
        )
        ax.bar(x, sub["timeout"], color=TIMEOUT_COLOR, edgecolor="black", linewidth=0.7, hatch="///", label="Timeout")
        ax.bar(x, sub["error"], bottom=sub["timeout"], color=ERROR_COLOR, edgecolor="black", linewidth=0.7, hatch="xxx", label="Error")

        ymax = max(5, int(sub["total_failed"].max()))
        ax.set_ylim(0, ymax * 1.22)
        for xi, (_, row) in enumerate(sub.iterrows()):
            tot = int(row["total_failed"])
            if tot > 0:
                ax.text(xi, tot + ymax * 0.03, str(tot), ha="center", va="bottom", fontsize=9.5)

        tot_all = int(sub["total_failed"].sum())
        ax.set_title(f"{_tex_escape(surr_model_names[surr])} (total = {tot_all})", fontsize=12)
        ax.set_xticks(x, seed_labels, rotation=20, ha="right")
        ax.set_ylabel("Failed Runs (of 426)")
        ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.35)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for ax in axes[len(failing_surrs):]:
        ax.set_visible(False)

    handles = [
        Patch(facecolor=TIMEOUT_COLOR, edgecolor="black", hatch="///", label=f"Timeout ($>{TIMEOUT_SECONDS}$ s)"),
        Patch(facecolor=ERROR_COLOR, edgecolor="black", hatch="xxx", label="Runtime Error"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=True, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Seed-to-Seed Stability of Timeouts and Errors (Surrogates with $\\geq 1$ Failure)", y=1.08, fontsize=15)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_top_failing_datasets(dataset_fail_df: pd.DataFrame, save_path: Path, top_k: int = 10) -> None:
    """Multi-panel horizontal bar chart of top failing datasets for major failure-prone surrogates."""
    focus_surrs = ["alpa", "prelim_gmm", "decode_opt", "decode_unl"]
    focus_surrs = [
        s for s in focus_surrs
        if dataset_fail_df.loc[dataset_fail_df["surrogate"] == s, "total_failed"].sum() > 0
    ]
    if not focus_surrs:
        return

    fig, axes = plt.subplots(2, 2, figsize=(15, 9.2), sharex=True)
    axes = axes.ravel()
    max_runs = len(SEEDS) * len(model_order)

    for ax, surr in zip(axes, focus_surrs):
        sub = (
            dataset_fail_df[(dataset_fail_df["surrogate"] == surr) & (dataset_fail_df["total_failed"] > 0)]
            .sort_values(["total_failed", "dataset"], ascending=[False, True])
            .head(top_k)
        )
        y = np.arange(len(sub))
        labels = [
            f"{_tex_escape(r['dataset'])} ($N$={int(r['n_instances'])}, $d$={int(r['n_features'])})"
            if pd.notna(r["n_instances"])
            else _tex_escape(r["dataset"])
            for _, r in sub.iterrows()
        ]

        ax.barh(y, sub["timeout"], color=TIMEOUT_COLOR, edgecolor="black", linewidth=0.7, hatch="///", label="Timeout")
        ax.barh(y, sub["error"], left=sub["timeout"], color=ERROR_COLOR, edgecolor="black", linewidth=0.7, hatch="xxx", label="Error")

        for i, (_, r) in enumerate(sub.iterrows()):
            tot = int(r["total_failed"])
            ax.text(tot + 0.5, i, f"{tot}/{max_runs}", va="center", ha="left", fontsize=9)

        ax.set_yticks(y, labels, fontsize=9.5)
        ax.invert_yaxis()
        ax.set_xlim(0, max_runs + 5)
        ax.set_title(
            f"{_tex_escape(surr_model_names[surr])} — Top {len(sub)} Failing Datasets",
            fontsize=12.5,
        )
        ax.set_xlabel(f"Failed Runs (out of {max_runs} = 5 seeds $\\times$ 6 models)")
        ax.grid(axis="x", linestyle="--", linewidth=0.6, alpha=0.35)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for ax in axes[len(focus_surrs):]:
        ax.set_visible(False)

    handles = [
        Patch(facecolor=TIMEOUT_COLOR, edgecolor="black", hatch="///", label=f"Timeout ($>{TIMEOUT_SECONDS}$ s)"),
        Patch(facecolor=ERROR_COLOR, edgecolor="black", hatch="xxx", label="Runtime Error"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=True, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(save_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_dataset_characteristic_drivers(dataset_fail_df: pd.DataFrame, save_path: Path) -> None:
    """Log-log scatter (n_instances vs n_features) colored/sized by failure rate per key surrogate."""
    focus_surrs = ["alpa", "prelim_gmm", "decode_opt", "decode_unl"]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), sharex=True, sharey=True)
    axes = axes.ravel()

    last_sc = None
    for ax, surr in zip(axes, focus_surrs):
        sub = dataset_fail_df[dataset_fail_df["surrogate"] == surr].dropna(subset=["n_instances", "n_features"])
        ok = sub[sub["total_failed"] == 0]
        bad = sub[sub["total_failed"] > 0].sort_values("failure_rate_pct")

        ax.scatter(
            ok["n_instances"],
            ok["n_features"],
            s=28,
            color="#cccccc",
            edgecolors="#777777",
            linewidths=0.4,
            alpha=0.75,
            label="0 failures",
            zorder=2,
        )
        if not bad.empty:
            last_sc = ax.scatter(
                bad["n_instances"],
                bad["n_features"],
                c=bad["failure_rate_pct"],
                s=45 + 2.4 * bad["failure_rate_pct"],
                cmap="YlOrRd",
                vmin=0,
                vmax=100,
                edgecolors="black",
                linewidths=0.7,
                zorder=4,
            )
            # Annotate top 3 datasets per panel, staggering labels that share (N, d) coordinates
            top_annot = bad.tail(3)
            coord_seen: dict[tuple[float, float], int] = {}
            for _, r in top_annot.iterrows():
                coord = (float(r["n_instances"]), float(r["n_features"]))
                occ = coord_seen.get(coord, 0)
                coord_seen[coord] = occ + 1
                dx = -34 if coord[0] > 6e4 else 6
                dy = (5 if occ == 0 else -12) if coord[0] <= 6e4 else -14
                ax.annotate(
                    _tex_escape(r["dataset"]),
                    coord,
                    xytext=(dx, dy),
                    textcoords="offset points",
                    fontsize=8.5,
                    zorder=5,
                )

        ax.axhline(5.5, color="#444444", linestyle=":", linewidth=0.9, alpha=0.6)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(
            f"{_tex_escape(surr_model_names[surr])} ({len(bad)}/{len(sub)} datasets affected)",
            fontsize=12.5,
        )
        ax.grid(True, which="major", linestyle="--", linewidth=0.6, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[2].set_xlabel(r"Number of Instances ($N$, log scale)")
    axes[3].set_xlabel(r"Number of Instances ($N$, log scale)")
    axes[0].set_ylabel(r"Number of Features ($d$, log scale)")
    axes[2].set_ylabel(r"Number of Features ($d$, log scale)")

    fig.tight_layout(rect=[0, 0, 0.91, 0.96])
    if last_sc is not None:
        cbar_ax = fig.add_axes([0.925, 0.14, 0.018, 0.72])
        cbar = fig.colorbar(last_sc, cax=cbar_ax)
        cbar.set_label(r"Failure Rate per Dataset (\%)" if USE_TEX else "Failure Rate per Dataset (%)")
    fig.suptitle(
        "Failure Regimes by Dataset Sample Size and Dimensionality (dotted line: AE threshold $d > 5$)",
        fontsize=14,
        y=0.99,
    )
    fig.savefig(save_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_fit_time_by_surrogate(
    perf_df: pd.DataFrame,
    overall_df: pd.DataFrame,
    save_path: Path,
) -> None:
    """Log-scale boxplot of completed fit_time across all 11 surrogates with 600s timeout line."""
    
    with plt.rc_context({"hatch.linewidth": 0.2}):
        fig, ax = plt.subplots(figsize=(12.5, 5.5))

        data_groups = [
            perf_df.loc[perf_df["surrogate"] == s, "fit_time"].dropna().to_numpy()
            for s in surr_model_order
        ]
        positions = np.arange(1, len(surr_model_order) + 1)

        bp = ax.boxplot(
            data_groups,
            positions=positions,
            widths=0.58,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color="black", linewidth=1.6),
            whiskerprops=dict(color="black", linewidth=1.0),
            capprops=dict(color="black", linewidth=1.0),
            boxprops=dict(edgecolor="black", linewidth=1.0),
        )

        for patch, surr in zip(bp["boxes"], surr_model_order):
            patch.set_facecolor('white')
            patch.set_hatch(hatch_dict[surr])
            patch.set_alpha(0.85)

        ax.axhline(
            TIMEOUT_SECONDS,
            color=ERROR_COLOR,
            linestyle="--",
            linewidth=1.5,
            label=f"Timeout Cap ({TIMEOUT_SECONDS} s)",
        )
        ax.set_yscale("log")
        ax.set_ylim(bottom=1e-4, top=TIMEOUT_SECONDS * 3.0)

        # # Scatter individual points for completed runs, jittered horizontally for visibility
        # for pos, surr in zip(positions, surr_model_order):
        #     ft = perf_df.loc[perf_df["surrogate"] == surr, "fit_time"].dropna().to_numpy()
        #     if len(ft) > 0:
        #         jitter = np.random.uniform(-0.18, 0.18, size=len(ft))
        #         ax.scatter(
        #             np.full_like(ft, pos) + jitter,
        #             ft,
        #             color=color_dict[surr],
        #             edgecolor="black",
        #             linewidth=0.4,
        #             alpha=0.75,
        #             s=22,
        #             zorder=3,
        #         )

        # Annotate timeout counts above the 600s cap
        to_map = dict(zip(overall_df["surrogate"], overall_df["timeout"]))
        for pos, surr in zip(positions, surr_model_order):
            n_to = int(to_map.get(surr, 0))
            if n_to > 0:
                ax.text(
                    pos,
                    TIMEOUT_SECONDS * 1.25,
                    f"{n_to}T",
                    ha="center",
                    va="bottom",
                    fontsize=9.5,
                    color=ERROR_COLOR,
                    fontweight="bold",
                )

        ax.set_xticks(positions, [_tex_escape(surr_model_names[s]) for s in surr_model_order], rotation=32, ha="right")
        ax.set_ylabel("Surrogate Fitting Time (s, log scale)")
        ax.set_title("Surrogate Fitting Time Distribution across Completed Runs (5 Seeds)")
        ax.grid(axis="y", which="major", linestyle="--", linewidth=0.6, alpha=0.35)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="lower right", frameon=True)

        fig.tight_layout()
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
        plt.close(fig)


def plot_fit_time_by_model(perf_df: pd.DataFrame, save_path: Path) -> None:
    """Grouped log-scale boxplot of fit_time across black-box models for the reduced 8 surrogates."""
    
    with plt.rc_context({"hatch.linewidth": 0.2}):
        fig, ax = plt.subplots(figsize=(14, 5.6))

        n_surr = len(surr_model_order_reduced)
        group_width = 0.80
        box_width = group_width / n_surr
        offsets = np.linspace(-group_width / 2 + box_width / 2, group_width / 2 - box_width / 2, n_surr)

        for s_idx, surr in enumerate(surr_model_order_reduced):
            positions = np.arange(len(model_order)) + offsets[s_idx]
            groups = [
                perf_df.loc[(perf_df["model"] == m) & (perf_df["surrogate"] == surr), "fit_time"].dropna().to_numpy()
                for m in model_order
            ]
            bp = ax.boxplot(
                groups,
                positions=positions,
                widths=box_width * 0.86,
                patch_artist=True,
                showfliers=False,
                medianprops=dict(color="black", linewidth=1.2),
                whiskerprops=dict(color="black", linewidth=0.7),
                capprops=dict(color="black", linewidth=0.7),
                boxprops=dict(edgecolor="black", linewidth=0.7),
            )
            for patch in bp["boxes"]:
                patch.set_facecolor('white')
                patch.set_hatch(hatch_dict[surr])
                patch.set_alpha(0.85)

        ax.axhline(TIMEOUT_SECONDS, color=ERROR_COLOR, linestyle="--", linewidth=1.3)
        ax.set_yscale("log")
        ax.set_ylim(bottom=1e-4, top=TIMEOUT_SECONDS * 2.2)
        ax.set_xticks(np.arange(len(model_order)), [model_names[m] for m in model_order])
        ax.set_ylabel("Surrogate Fitting Time (s, log scale)")
        ax.set_title("Surrogate Fitting Time by Black-Box Model (Completed Runs, 5 Seeds)")
        ax.grid(axis="y", which="major", linestyle="--", linewidth=0.6, alpha=0.35)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        handles = [
            Patch(
                facecolor='white',
                edgecolor="black",
                hatch=hatch_dict[s],
                label=_tex_escape(surr_model_names[s]),
            )
            for i, s in enumerate(surr_model_order_reduced)
        ]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=4, frameon=True)

        fig.tight_layout()
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
        plt.close(fig)


#######################################################
######################## MAIN #########################
#######################################################


if __name__ == "__main__":
    print(f"Loading comparative testing counters and fit_times across seeds {SEEDS}...")
    meta_df = load_dataset_metadata()
    perf_df, events_df, seed_model_surr_df = load_all_seeds_data(
        seeds=SEEDS,
        surrogates=surr_model_order,
        models=model_order,
    )

    tables = build_summary_tables(
        perf_df=perf_df,
        events_df=events_df,
        seed_model_surr_df=seed_model_surr_df,
        meta_df=meta_df,
    )

    # Save all summary CSVs
    for name, df in tables.items():
        out_csv = target_results_path / f"{name}.csv"
        df.to_csv(out_csv, index=False)
        print(f"Saved CSV: {out_csv} ({len(df)} rows)")

    # Print key overview to stdout
    print("\n=== Overall Reliability & Fit-Time Summary (All 5 Seeds) ===")
    display_cols = [
        "surrogate_label",
        "total_runs",
        "completed",
        "timeout",
        "error",
        "completion_rate_pct",
        "n_affected_datasets_any",
        "fit_time_median_s",
        "fit_time_p95_s",
    ]
    print(tables["overall_reliability_summary"][display_cols].to_string(index=False))

    # Generate all publication-ready PDF figures
    plot_overall_failure_rates(
        tables["overall_reliability_summary"],
        target_fig_path / "overall_failure_rates_by_surrogate.pdf",
    )
    plot_failure_heatmaps(
        tables["model_surrogate_failure_breakdown"],
        target_fig_path / "failure_heatmap_model_x_surrogate.pdf",
    )
    plot_seed_consistency(
        tables["seed_surrogate_failure_breakdown"],
        target_fig_path / "seed_consistency_failures.pdf",
    )
    plot_top_failing_datasets(
        tables["dataset_failure_breakdown"],
        target_fig_path / "top_failing_datasets.pdf",
    )
    plot_dataset_characteristic_drivers(
        tables["dataset_failure_breakdown"],
        target_fig_path / "dataset_characteristics_failure_drivers.pdf",
    )
    plot_fit_time_by_surrogate(
        perf_df,
        tables["overall_reliability_summary"],
        target_fig_path / "fit_time_distribution_by_surrogate.pdf",
    )
    plot_fit_time_by_model(
        perf_df,
        target_fig_path / "fit_time_by_model_and_surrogate.pdf",
    )

    print(f"\nSaved all 7 PDF figures to: {target_fig_path}")
