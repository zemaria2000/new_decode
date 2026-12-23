import numpy as np
import pandas as pd
import matplotlib.pyplot as plt 
import seaborn as sns
from decode_comparison.utils import base_bb_models, load_configs
from munch import Munch
import os
import yaml
from aux_functions import (
    compute_reference_vs_comparators_summary,
    compute_zone_degradation_stats,
    filter_surrogate_results,
    run_friedman_wilcoxon_analysis,
)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from collections.abc import Mapping

sns.set_style("ticks")
# Set default figure size
plt.rcParams['figure.figsize'] = (10, 6)
# Set text sizes
plt.rcParams['axes.titlesize'] = 18
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12
plt.rcParams['legend.fontsize'] = 12
plt.rcParams['font.size'] = 16
plt.rcParams['axes.linewidth'] = 1.0
# Use LaTeX for rendering text
plt.rcParams['text.usetex'] = True
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = 'CMU'
plt.rcParams['text.latex.preamble'] = r'\usepackage{amsmath}'

palettes = Munch()
palettes.blue_palette = sns.color_palette("Blues", 8)
palettes.red_palette = sns.color_palette("Reds", 8)
palettes.green_palette = sns.color_palette("Greens", 8)
palettes.grey_palette = sns.color_palette("Greys", 8)
palettes.yellow_palette = sns.color_palette("YlOrBr", 8)
palettes.custom_palette = [palettes.blue_palette[6], palettes.blue_palette[2], palettes.red_palette[5], palettes.red_palette[2], palettes.green_palette[5], palettes.green_palette[2], palettes.grey_palette[7], palettes.grey_palette[2]]


#######################################################
################# BASE CONFIGURATIONS #################
#######################################################

configs = load_configs()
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
    decode_opt_pruned_7 = 'DECODE-P7'
)
model_order = ['logreg', 'gaussian', 'rf', 'svm', 'knn', 'mlp']
surr_model_order = ['dt', 'trepan', 'bat', 'alpa', 'prelim_kde', 'prelim_unif', 'prelim_smote', 'prelim_gmm', 'decode', 'decode_opt', 'decode_unl', 'decode_opt_pruned_3', 'decode_opt_pruned_5', 'decode_opt_pruned_7']
surr_model_order_reduced = ['dt', 'trepan', 'bat', 'alpa', 'prelim_kde', 'decode', 'decode_opt', 'decode_unl']
surr_model_order_competitive = ['dt', 'trepan', 'bat', 'alpa', 'prelim_kde', 'decode', 'decode_opt']
# Hatches for each surrogate model
hatch_patterns = [
    # 1–4: Other surrogates
    "xxx", "+++", "---", "|||",
    # 5–8: PRELIM variants
    "///", "//////", "\\\\", "\\\\" * 3,
    # 9–13: DECODE variants
    "...", ".....", "oo", "oooo", "OO",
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

target_fig_path = os.path.join(configs.folders.figures, '04_zone_fidelity_test')
target_results_path = os.path.join(configs.folders.results, 'post_processing', '04_zone_fidelity_test')
os.makedirs(target_fig_path, exist_ok = True)
os.makedirs(target_results_path, exist_ok = True)


#######################################################
#################### PLOT FUNCTIONS ###################
#######################################################

def plot_zone_trends(
    zone_df, target_var = 'mean', surrogate_order=None, surr_renamed_models=None,
    palette=None, markers=None, figsize=(8, 4), ylim=(0.5, 1.05),
):
    zones = [f"zone_{i}" for i in range(5)]

    per_dataset = (
        zone_df
        .groupby(["dataset", "model", "surrogate"], as_index=False)[zones]
        .mean()
        .melt(
            id_vars=["dataset", "model", "surrogate"],
            value_vars=zones,
            var_name="zone",
            value_name="fidelity",
        )
    )
    per_dataset["zone"] = per_dataset["zone"].str.removeprefix("zone_").astype(int)

    summary = (
        per_dataset.groupby(["surrogate", "zone"], sort=False)["fidelity"]
        .agg(
            median="median",
            mean="mean",
            q25=lambda x: x.quantile(0.25),
            q75=lambda x: x.quantile(0.75),
            n_pairs="count",
        )
        .reset_index()
    )

    order = (
        list(surrogate_order) if surrogate_order is not None
        else summary["surrogate"].unique().tolist()
    )
    names = surr_renamed_models or {}

    # Accept dictionaries keyed by surrogate or lists in plotting order.
    styles = {}
    for name, values in [("color", palette), ("marker", markers)]:
        if values is None:
            continue
        if not isinstance(values, Mapping):
            # if len(values) != len(order):
            #     raise ValueError(f"Provide one {name} per surrogate in surrogate_order.")
            values = dict(zip(order, values))
        styles[name] = values

    # if palette is not None and len(palette) != len(order):
    #     raise ValueError("Provide one palette colour per surrogate in surrogate_order.")

    fig, ax = plt.subplots(figsize=figsize, layout="constrained")

    for i, surrogate in enumerate(order):
        values = (
            summary.loc[summary["surrogate"].eq(surrogate)]
            .set_index("zone")
            .reindex(range(5))
        )
        if values["median"].isna().all():
            continue

        ax.plot(
            values.index, values[target_var],
            color=palette[i] if palette is not None else None,
            marker=markers[surrogate] if markers is not None else None,
            linewidth=2, markersize=5,
            label=names.get(surrogate, surrogate),
        )

    ax.set(
        xlabel="Distance zone", ylabel="Median fidelity", ylim=ylim,
        xticks=range(5), xticklabels=["0\nNearest", "1", "2", "3", "4\nFarthest"],
    )
    ax.grid(axis="y", alpha=0.25)
    if ax.lines:
        ax.legend(loc="lower left", frameon=True, fontsize=9)

    return fig, ax, summary


def plot_distance_fidelity(
    df, distance_measurement, surrogate_order, palette, markers,
    surr_renamed_models=None, figsize=(8, 4.5),
    point_size=36, point_alpha=0.85, ylim=(0, 1.02),
    ax=None,
):
    order = list(surrogate_order)
    names = surr_renamed_models or {}

    if len(palette) != len(order):
        raise ValueError("Provide one palette colour per surrogate in surrogate_order.")

    missing_markers = [surrogate for surrogate in order if surrogate not in markers]
    if missing_markers:
        raise ValueError(f"Missing markers for {missing_markers}.")

    data = df.loc[
        df["distance_measurement"].eq(distance_measurement)
        & df["surrogate"].isin(order)
    ].copy()

    coordinates = data[["distance", "fidelity"]].to_numpy(
        dtype=float, na_value=np.nan
    )
    data = data.loc[np.isfinite(coordinates).all(axis=1)]

    if data.empty:
        raise ValueError(f"No valid points for {distance_measurement!r}.")

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    else:
        fig = ax.figure

    for surrogate, color in zip(order, palette):
        points = data.loc[data["surrogate"].eq(surrogate)]
        if points.empty:
            continue

        ax.scatter(
            points["distance"], points["fidelity"],
            marker=markers[surrogate], color=color, s=point_size,
            alpha=point_alpha, label=names.get(surrogate, surrogate),
        )

    ax.set(xlabel="Distance", ylabel="Fidelity", ylim=ylim)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=True, fontsize=9)

    return fig, ax


def plot_zone_evolution_two_panel(
    zone_curve_df,
    zone_summary_df,
    per_model_drop_df,
    surrogate_order,
    model_order,
    surr_renamed_models=None,
    reference_surrogate="prelim_unif",
    palette=None,
    markers=None,
    ylim=(0.69, 1.005),
    figsize=(14.5, 5.4),
):
    """Plot a 2-panel zone fidelity figure:
      (a) Mean fidelity across distance zones (0=Nearest to 4=Farthest) with
          95% dataset-level BCa bootstrap CI bands (N=70), plus an optional
          dashed reference line (e.g., PRELIM-UNIF).
      (b) Paired distance shift Delta(Zone 4 - Zone 0) in percentage points
          with 95% dataset-level BCa CIs and individual baseline-model means.
    """
    names = surr_renamed_models or {}
    surrs = list(surrogate_order)
    models = list(model_order)
    marker_map = markers or {}

    if palette is None:
        colors = dict(zip(surrs, sns.color_palette("tab10", len(surrs))))
    elif isinstance(palette, Mapping):
        colors = dict(palette)
    else:
        colors = dict(zip(surrs, palette))

    fig, (ax_trend, ax_shift) = plt.subplots(
        1, 2,
        figsize=figsize,
        gridspec_kw={"width_ratios": [1.28, 1.0]},
    )

    # --- Panel (a): Fidelity trajectories across distance zones with 95% BCa CI bands ---
    for surr in surrs:
        sub = (
            zone_curve_df.loc[zone_curve_df["surrogate"].eq(surr)]
            .sort_values("zone")
        )
        if sub.empty:
            continue
        color = colors[surr]
        is_decode_opt = surr == "decode_opt"
        ax_trend.plot(
            sub["zone"], sub["mean"],
            color=color,
            marker=marker_map.get(surr, "o"),
            linewidth=2.4 if is_decode_opt else 1.9,
            markersize=6.0 if is_decode_opt else 5.0,
            label=names.get(surr, surr),
            zorder=4 if is_decode_opt else 3,
        )

    # Optional dashed reference control line (e.g., PRELIM-UNIF)
    has_ref = (
        reference_surrogate is not None
        and reference_surrogate not in surrs
        and zone_curve_df["surrogate"].eq(reference_surrogate).any()
    )
    if has_ref:
        ref_sub = (
            zone_curve_df.loc[zone_curve_df["surrogate"].eq(reference_surrogate)]
            .sort_values("zone")
        )
        ax_trend.plot(
            ref_sub["zone"], ref_sub["mean"],
            color="#666666", linestyle="--", marker=marker_map.get(reference_surrogate, "v"),
            linewidth=1.5, markersize=4.5, alpha=0.9,
            label=f"{names.get(reference_surrogate, reference_surrogate)} (ref.)",
            zorder=3,
        )

    ax_trend.set(
        xlabel="Distance zone from training set",
        ylabel="Mean fidelity",
        ylim=ylim,
        xlim=(-0.15, 4.15),
        xticks=range(5),
        xticklabels=["0\nNearest", "1", "2", "3", "4\nFarthest"],
    )
    ax_trend.set_title(r"(a) Fidelity across distance zones ($N=70$ datasets)", fontsize=12.5, pad=10)
    ax_trend.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.35)
    ax_trend.set_axisbelow(True)
    ax_trend.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        ncol=4,
        frameon=True,
        facecolor="white",
        fontsize=9.2,
        columnspacing=1.0,
    )

    # --- Panel (b): Paired Zone 4 - Zone 0 shift (pp) with 95% BCa CIs ---
    panel_b_surrs = [*surrs]
    if has_ref:
        # Place PRELIM-UNIF right after PRELIM-KDE (before DECODE variants)
        decode_idx = next((idx for idx, s in enumerate(panel_b_surrs) if s.startswith("decode")), len(panel_b_surrs))
        panel_b_surrs.insert(decode_idx, reference_surrogate)

    n_rows = len(panel_b_surrs)
    y_pos = np.arange(n_rows, dtype=float)
    summary_idx = zone_summary_df.set_index("surrogate")
    decode_start_b = next((idx for idx, s in enumerate(panel_b_surrs) if s.startswith("decode")), None)

    for i in range(n_rows):
        if i % 2 == 1:
            ax_shift.axhspan(i - 0.48, i + 0.48, color="#F4F5F7", zorder=0)
    if decode_start_b is not None and 0 < decode_start_b < n_rows:
        ax_shift.axhline(decode_start_b - 0.5, color="#888888", linestyle=":", linewidth=1.0, zorder=1)
    ax_shift.axvline(0.0, color="#222222", linestyle="--", linewidth=1.1, zorder=2)
    ax_shift.grid(axis="x", linestyle="--", linewidth=0.6, alpha=0.35, zorder=0)
    ax_shift.set_axisbelow(True)

    for i, surr in enumerate(panel_b_surrs):
        is_ref = surr == reference_surrogate
        color = "#666666" if is_ref else colors[surr]
        marker = marker_map.get(surr, "o")

        # Individual baseline-model mean shifts as small faded points
        if surr in per_model_drop_df.columns:
            m_vals = per_model_drop_df.loc[models, surr].to_numpy(dtype=float)
            m_vals = m_vals[np.isfinite(m_vals)]
            ax_shift.scatter(
                m_vals, np.full_like(m_vals, i + 0.19),
                s=18, color=color, alpha=0.38, edgecolors="none", zorder=3,
            )

        row = summary_idx.loc[surr]
        mean_d = float(row["mean_delta_pp"])
        ci_lo = float(row["ci_low_95_pp"])
        ci_hi = float(row["ci_high_95_pp"])

        ax_shift.errorbar(
            mean_d, i - 0.04,
            xerr=[[mean_d - ci_lo], [ci_hi - mean_d]],
            fmt=marker, color=color,
            markeredgecolor="#111111" if not is_ref else "#444444",
            markeredgewidth=0.7,
            markersize=6.0, elinewidth=2.0, capsize=3.0, zorder=5,
        )

    y_labels_b = [
        f"{names.get(s, s)} (ref.)" if s == reference_surrogate else names.get(s, s)
        for s in panel_b_surrs
    ]
    ax_shift.set_yticks(y_pos)
    ax_shift.set_yticklabels(y_labels_b, fontsize=10.5)
    ax_shift.set_ylim(n_rows - 0.5, -0.5)
    ax_shift.set_xlabel(r"$\Delta\mathrm{Fidelity}$ (Zone 4 $-$ Zone 0, pp)", fontsize=12)
    ax_shift.set_title(r"(b) Distance shift $\Delta(\mathrm{Z4}-\mathrm{Z0})$ \& 95\% CI", fontsize=12.5, pad=10)

    shift_handles = [
        Line2D([0], [0], marker="o", color="#333333", markeredgecolor="#111111",
               markersize=5.5, linewidth=2.0, label=r"Global mean $\pm$ 95\% BCa CI ($N=70$)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#666666",
               alpha=0.5, markersize=5.0, label="Per-baseline means (6 teachers)"),
    ]
    ax_shift.legend(
        handles=shift_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        ncol=1,
        frameon=True,
        facecolor="white",
        fontsize=9.2,
    )

    fig.tight_layout(w_pad=2.2)
    return fig, (ax_trend, ax_shift)


def plot_zone_degradation_heatmap(
    per_model_drop_df,
    surrogate_order,
    model_order,
    datasets_per_model,
    n_global_datasets,
    surr_model_names=None,
    model_names=None,
    figsize=(10.2, 4.8),
):
    """Plot a 7x7 heatmap of paired Zone 4 - Zone 0 fidelity shift (pp) across
    the 6 baselines + Global row, matching the Section 3 heatmap styling.
    """
    surr_names = surr_model_names or {}
    m_names = model_names or {}
    surrogates = list(surrogate_order)
    scopes = [*model_order, "global"]

    matrix = per_model_drop_df.reindex(index=scopes, columns=surrogates).astype(float)
    limit = float(np.nanmax(np.abs(matrix.to_numpy(dtype=float))) or 1.0)

    row_labels = [
        f"{m_names.get(sc, sc)} ({int(datasets_per_model[sc])})"
        if sc != "global"
        else f"Global ({int(n_global_datasets)})"
        for sc in scopes
    ]
    col_labels = [surr_names.get(s, s) for s in surrogates]
    decode_start = next((idx for idx, s in enumerate(surrogates) if s.startswith("decode")), None)

    annot = matrix.map(lambda v: rf"${v:+.1f}$" if np.isfinite(v) else "")

    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    sns.heatmap(
        matrix,
        ax=ax,
        annot=annot,
        fmt="",
        cmap="RdBu",
        center=0.0,
        vmin=-limit,
        vmax=limit,
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"label": r"Mean $\Delta\mathrm{Fidelity}$ (Zone 4 $-$ Zone 0, pp)", "shrink": 0.94},
        annot_kws={"fontsize": 10.5},
    )

    ax.axhline(len(model_order), color="#222222", linewidth=1.8)
    if decode_start is not None and 0 < decode_start < len(surrogates):
        ax.axvline(decode_start, color="#222222", linestyle="--", linewidth=1.2)

    ax.set_yticklabels(row_labels, rotation=0, fontsize=10.5)
    ax.set_xticklabels(col_labels, rotation=25, ha="right", fontsize=10.5)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title(r"Fidelity shift from nearest (Zone 0) to farthest (Zone 4) across baselines", fontsize=12.5, pad=10)

    return fig, ax

    
if __name__ == '__main__':

        
    #######################################################
    ##################### LOAD RESULTS ####################
    #######################################################

    df = pd.DataFrame()
    base_results_path = os.path.join(configs.folders.results, 'comparative_testing')

    for seed in SEEDS:
        df_aux = pd.read_csv(os.path.join(base_results_path, f'seed_{seed}', 'zone_fid_metrics.csv'))
        df_aux['seed'] = seed
        df = pd.concat([df, df_aux], ignore_index=True)

    # Filtering results to only get valid comparison results
    filtered_df, retained_keys, retained_seeds = filter_surrogate_results(
        results_df = df,
        counters_base_path = 'results/comparative_testing',
        seeds = SEEDS,
        selected_surrogates = surr_model_order,
        required_metrics = ['zone_0', 'zone_1', 'zone_2', 'zone_3', 'zone_4'],
        require_all_seeds = False
    )
    datasets_per_model = {baseline: len(group.dataset.unique()) for baseline, group in filtered_df.groupby("model")}
    for baseline, group in filtered_df.groupby("model"):
        print(f"{baseline}: Number of available datasets for comparison: {len(group.dataset.unique())}")

    # Averaging across seeds
    averaged_df = filtered_df.groupby(['model', 'dataset', 'surrogate']).agg(
        zone_0=('zone_0', 'mean'),
        zone_1=('zone_1', 'mean'),
        zone_2=('zone_2', 'mean'),
        zone_3=('zone_3', 'mean'),
        zone_4=('zone_4', 'mean')
    ).reset_index()

    # Storing csv files
    averaged_df.to_csv(os.path.join(target_results_path, 'averaged_zone_fid_metrics.csv'), index = False)
    retained_keys.to_csv(
        os.path.join(target_results_path, "retained_keys.csv"),
        index=False,
    )
    retained_seeds.to_csv(
        os.path.join(target_results_path, "retained_seeds.csv"),
        index=False,
    )


    ##################################################################################
    ##################### NEAREST-FARTHEST FIDELITY EVOLUTION ########################
    ##################################################################################

    ##### 2.1. SUMMARY TABLE OF NEAREST-FARTHEST FIDELITY EVOLUTION #####

    # averaged_df contains seed-mean fidelity per dataset–teacher–surrogate.
    zone_cases = averaged_df.reset_index().copy()

    zone_cases["delta_pp"] = 100 * (
        zone_cases["zone_4"] - zone_cases["zone_0"]
    )
    overall_summary = (
        zone_cases
        .groupby("surrogate")
        .agg(
            n_pairs=("delta_pp", "count"),
            mean_nearest_fidelity=("zone_0", "mean"),
            mean_farthest_fidelity=("zone_4", "mean"),
            mean_delta_pp=("delta_pp", "mean"),
            median_delta_pp=("delta_pp", "median"),
        )
        .reindex(surr_model_order)
        .reset_index()
    )
    overall_summary.to_csv(os.path.join(target_results_path, 'nearest_farthest_fidelity_summary.csv'), index = False)

    print('=============================')
    print('Overall summary of nearest-farthest fidelity evolution')
    print(overall_summary.to_markdown(index = False, floatfmt = ".3f",))
    print('=============================\n')


    ##### 2.2. DATASET-LEVEL ZONE FIDELITY STATISTICS & PAPER TABLE (N=70) #####

    target_stats_path = os.path.join(target_results_path, 'statistical_tests')
    os.makedirs(target_stats_path, exist_ok = True)

    ds_zone_df, zone_curve_df, zone_summary_df, per_model_drop_df = compute_zone_degradation_stats(
        zone_df = averaged_df,
        surrogates = surr_model_order,
        model_order = model_order,
        n_resamples = 10000,
        confidence_level = 0.95,
        seed = 42,
    )
    zone_summary_df.to_csv(
        os.path.join(target_results_path, 'zone_fidelity_dataset_level_summary.csv'),
        index = False,
    )
    zone_curve_df.to_csv(
        os.path.join(target_results_path, 'zone_fidelity_curve_ci.csv'),
        index = False,
    )
    per_model_drop_df.round(3).to_csv(
        os.path.join(target_results_path, 'zone_degradation_by_model_pp.csv'),
        index = True,
    )

    # Paper-ready Table (CSV + LaTeX booktabs) in 3 clean blocks
    zone_table_order = [
        'dt', 'trepan', 'bat', 'alpa',
        'prelim_kde', 'prelim_unif', 'prelim_smote', 'prelim_gmm',
        'decode', 'decode_opt',
        'decode_opt_pruned_3', 'decode_opt_pruned_5', 'decode_opt_pruned_7', 'decode_unl',
    ]
    z_lookup = zone_summary_df.set_index("surrogate")
    constrained_z = z_lookup.drop(index = ['decode_unl'])
    best_z0 = round(float(constrained_z["zone_0_mean"].max()), 3)
    best_z2 = round(float(constrained_z["zone_2_mean"].max()), 3)
    best_z4 = round(float(constrained_z["zone_4_mean"].max()), 3)

    def _fmt_p_plain(p):
        return f"{p:.2e}" if p < 0.001 else f"{p:.4f}"

    def _fmt_p_latex(p):
        if p < 0.001:
            mant, exp = f"{p:.2e}".split("e")
            return rf"${mant} \times 10^{{{int(exp)}}}$"
        return f"${p:.4f}$"

    zone_paper_rows = []
    zone_tex_lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Dataset-level zone fidelity evolution from nearest (Zone 0) to farthest (Zone 4) expanded-set quantiles across $N=70$ datasets (per-dataset mean across retained baselines). $\Delta(\text{Z4}-\text{Z0})$ reports the mean paired shift in percentage points (pp) with 95\% dataset-level BCa bootstrap intervals ($B=10{,}000$). Two-sided Wilcoxon signed-rank $p$-values test Zone 4 vs.\ Zone 0 and are Holm--Bonferroni adjusted across all 14 surrogates; $r_{\mathrm{rb}}$ is the matched-pairs rank-biserial correlation. Best depth-constrained values per zone are shown in \textbf{bold}; $^\star$denotes the unconstrained reference (DECODE-UNL).}",
        r"\label{tab:zone_fidelity_summary}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Surrogate & Zone 0 & Zone 2 & Zone 4 & $\Delta(\text{Z4}-\text{Z0})$ pp [95\% BCa CI] & Degraded (\%) & $r_{\mathrm{rb}}$ & $p_{\mathrm{Holm}}$ \\",
        r"\midrule",
    ]
    for surr in zone_table_order:
        if surr in ('decode', 'decode_opt_pruned_3'):
            zone_tex_lines.append(r"\midrule")
        r = z_lookup.loc[surr]
        name = surr_model_names[surr]
        tex_name = name + (r"$^\star$" if surr == 'decode_unl' else "")
        z0_r = round(float(r["zone_0_mean"]), 3)
        z2_r = round(float(r["zone_2_mean"]), 3)
        z4_r = round(float(r["zone_4_mean"]), 3)
        delta_ci = f"{r['mean_delta_pp']:+.2f} [{r['ci_low_95_pp']:+.2f}, {r['ci_high_95_pp']:+.2f}]"

        zone_paper_rows.append({
            "Surrogate": name,
            "Zone 0 (Nearest)": z0_r,
            "Zone 2 (Mid)": z2_r,
            "Zone 4 (Farthest)": z4_r,
            "Delta (Z4 - Z0) pp [95% BCa CI]": delta_ci,
            "Degraded (%)": round(float(r["pct_degraded"]), 1),
            "r_rb": round(float(r["rank_biserial_r"]), 3),
            "p_holm": _fmt_p_plain(float(r["p_holm"])),
        })

        z0_tex = rf"$\mathbf{{{z0_r:.3f}}}$" if surr != 'decode_unl' and z0_r == best_z0 else f"${z0_r:.3f}$"
        z2_tex = rf"$\mathbf{{{z2_r:.3f}}}$" if surr != 'decode_unl' and z2_r == best_z2 else f"${z2_r:.3f}$"
        z4_tex = rf"$\mathbf{{{z4_r:.3f}}}$" if surr != 'decode_unl' and z4_r == best_z4 else f"${z4_r:.3f}$"
        zone_tex_lines.append(
            f"{tex_name} & {z0_tex} & {z2_tex} & {z4_tex} "
            f"& ${r['mean_delta_pp']:+.2f}$ $[{r['ci_low_95_pp']:+.2f}, {r['ci_high_95_pp']:+.2f}]$ "
            f"& ${r['pct_degraded']:.1f}$ & ${r['rank_biserial_r']:+.3f}$ & {_fmt_p_latex(float(r['p_holm']))} \\\\"
        )
    zone_tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ])

    zone_paper_df = pd.DataFrame(zone_paper_rows)
    zone_paper_df.to_csv(
        os.path.join(target_results_path, 'zone_fidelity_summary_table.csv'),
        index = False,
    )
    with open(
        os.path.join(target_results_path, 'zone_fidelity_summary_table.tex'),
        'w', encoding = 'utf-8',
    ) as tex_file:
        tex_file.write("\n".join(zone_tex_lines) + "\n")

    print('=============================')
    print('Dataset-level Zone Fidelity Summary Table (N=70 datasets):')
    print(zone_paper_df.to_markdown(index = False))
    print('=============================\n')

    # Paired DECODE-OPT vs. competitive surrogates in Zone 0 and Zone 4 (all-pairs m=21 Holm family)
    zone_pair_frames = []
    decode_opt_comps = [s for s in surr_model_order_competitive if s != "decode_opt"]
    for z_col in ["zone_0", "zone_4"]:
        _, pw_z, _ = run_friedman_wilcoxon_analysis(
            df = averaged_df,
            metric = z_col,
            surrogates = surr_model_order_competitive,
            model_order = model_order,
            higher_is_better = True,
            analysis_name = z_col,
        )
        ref_z = compute_reference_vs_comparators_summary(
            df = averaged_df,
            metric = z_col,
            reference = "decode_opt",
            comparators = decode_opt_comps,
            all_surrogates = surr_model_order_competitive,
            model_order = model_order,
            pairwise_df = pw_z,
            scope = "global",
            scale = 100.0,
            n_resamples = 10000,
            confidence_level = 0.95,
            seed = 42,
        )
        zone_pair_frames.append(ref_z)
    zone0_zone4_decode_opt_df = pd.concat(zone_pair_frames, ignore_index = True)
    zone0_zone4_decode_opt_df.to_csv(
        os.path.join(target_stats_path, 'zone0_zone4_decode_opt_vs_competitors.csv'),
        index = False,
    )

    print('=============================')
    print('Global paired DECODE-OPT vs. competitive surrogates in Zone 0 & Zone 4 (N=70):')
    print(
        zone0_zone4_decode_opt_df[[
            "metric", "comparator", "mean_diff", "ci_low_95", "ci_high_95",
            "wins_ref", "ties", "losses_ref", "rank_biserial_r", "p_holm",
        ]].to_markdown(index = False, floatfmt = ".3g")
    )
    print('=============================\n')


    ##### 2.3. PLOTS OF NEAREST-FARTHEST FIDELITY EVOLUTION #####

    fig, _ = plot_zone_evolution_two_panel(
        zone_curve_df = zone_curve_df,
        zone_summary_df = zone_summary_df,
        per_model_drop_df = per_model_drop_df,
        surrogate_order = surr_model_order_competitive,
        model_order = model_order,
        surr_renamed_models = surr_model_names,
        reference_surrogate = "prelim_unif",
        palette = palettes.custom_palette[:len(surr_model_order_competitive)],
        markers = marker_dict,
        ylim = (0.69, 1.005),
        figsize = (14.5, 5.4),
    )
    fig.savefig(
        os.path.join(target_fig_path, 'nearest_farthest_fidelity_evolution.pdf'),
        bbox_inches = 'tight',
        dpi = 300,
    )

    # Companion per-baseline Zone 4 - Zone 0 shift heatmap (styled like Section 3 heatmaps)
    n_global_ds = int(zone_summary_df["n_datasets"].iloc[0])
    fig, _ = plot_zone_degradation_heatmap(
        per_model_drop_df = per_model_drop_df,
        surrogate_order = surr_model_order_competitive,
        model_order = model_order,
        datasets_per_model = datasets_per_model,
        n_global_datasets = n_global_ds,
        surr_model_names = surr_model_names,
        model_names = model_names,
        figsize = (10.2, 4.8),
    )
    fig.savefig(
        os.path.join(target_fig_path, 'zone_degradation_by_model_heatmap.pdf'),
        bbox_inches = 'tight',
        dpi = 300,
    )


    #################################################################################
    ######################### DISTANCE-FIDELITY ANALYSES ############################
    #################################################################################

    distance_path = os.path.join(configs.folders.results, 'distances')
    distance_dfs = dict()
    for seed in SEEDS:
        distance_df = pd.read_csv(os.path.join(distance_path, f"seed_{seed}", "distances.csv"))
        distance_dfs[seed] = distance_df

    ##### 3.1. SCATTER PLOTS (FOR A SINGLE MODEL) #####

    distance_cols = ["d0", "d1", "d2", "d3", "d4"]
    plot_dfs = dict()

    for seed in SEEDS:

        distance_df = distance_dfs[seed]
        fidelity_df = filtered_df[filtered_df['seed'] == seed]

        merged_df = fidelity_df.merge(
            distance_df[["dataset", "distance_measurement", *distance_cols]],
            on = "dataset",
            how = "left",
            validate = "many_to_one",  # One distance row per dataset
            indicator = True,
        )
        # Check that every fidelity dataset has corresponding distances.
        missing = merged_df.loc[merged_df["_merge"] == "left_only", "dataset"].unique()
        if len(missing):
            raise ValueError(f"Distances missing for datasets: {missing.tolist()}")
        merged_df = merged_df.drop(columns="_merge")
        # Convert the five distance–fidelity pairs into long format.
        plot_df = pd.concat(
            [
                merged_df[
                    ["dataset", "model", "surrogate", "distance_measurement",
                    f"d{zone}", f"zone_{str(zone)}"]
                ].rename(columns={
                    f"d{zone}": "distance",
                    f"zone_{str(zone)}": "fidelity",
                }).assign(zone=str(zone))
                for zone in range(5)
            ],
            ignore_index=True,
        )
        plot_df[["distance", "fidelity"]] = plot_df[["distance", "fidelity"]].apply(pd.to_numeric, errors="raise")
        plot_dfs[seed] = plot_df

    model_name = "mlp"

    for seed in SEEDS:
        fig, axes = plt.subplots(ncols=2, figsize=(15, 4))
        for ax, dist in zip(axes, ["euclidean", "gower"]):
            plot_distance_fidelity(
                plot_dfs[seed].loc[plot_dfs[seed]["model"].eq(model_name)],
                distance_measurement=dist,
                surrogate_order=surr_model_order_reduced,
                palette=palettes.custom_palette,
                markers=marker_dict,
                surr_renamed_models=surr_model_names,
                ax=ax,
            )
            if ax.get_legend() is not None:
                ax.get_legend().remove()
        axes[0].set_xlabel("Euclidean distance")
        axes[1].set_xlabel("Gower distance")
        # Collect unique entries from both subplots.
        legend_entries = {}
        for ax in axes:
            handles, labels = ax.get_legend_handles_labels()
            for handle, label in zip(handles, labels):
                legend_entries.setdefault(label, handle)
        fig.legend(
            handles=list(legend_entries.values()),
            labels=list(legend_entries),
            loc="lower center",
            bbox_to_anchor=(0.5, -0.12),
            ncol=len(surr_model_order_reduced),
            frameon=True,
            fontsize=9,
        )
        fig.savefig(os.path.join(target_fig_path, f'distance_fidelity_scatter_{model_name}_seed_{seed}.pdf'), bbox_inches = 'tight', dpi = 300)


