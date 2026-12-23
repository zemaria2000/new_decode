"""
    One of the most important scripts, which compares performance and XAI metrics for both the empirical and Sobol test sets
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt 
import seaborn as sns
from decode_comparison.utils import base_bb_models, load_configs
from munch import Munch
import os
import yaml
from aux_functions import (
    compute_paired_mcc_gap_stats,
    compute_reference_vs_comparators_summary,
    filter_surrogate_results,
    format_indistinguishable_pairs,
    run_baseline_vs_surrogates_wilcoxon,
    run_friedman_wilcoxon_analysis,
)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import gaussian_kde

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

target_fig_path = os.path.join(configs.folders.figures, '03_performance_xai_metrics')
target_results_path = os.path.join(configs.folders.results, 'post_processing', '03_performance_xai_metrics')
os.makedirs(target_fig_path, exist_ok = True)
os.makedirs(target_results_path, exist_ok = True)

#######################################################
#################### PLOT FUNCTIONS ###################
#######################################################

def plot_grouped_surrogate_boxplots(
        df, metric, model_order, surr_model_order, surr_hatches,
        model_names=None, surr_model_names=None, surrogate_col="surr_model",
        baseline_key=None, ylabel=None, figsize=(12, 5),
        fontsize=12, linewidth=1.2, hatch_linewidth=0.8,
        point_size=12, point_alpha=0.55, point_color="#333333", seed=42, palette = None, datasets_per_model = None, hline = None):

    model_order = list(model_order)
    surrogates = list(surr_model_order)
    model_names = model_names or {}
    surr_model_names = surr_model_names or {}

    point_colors = (
    dict.fromkeys(model_order, point_color)
        if palette is None
        else dict(zip(model_order, palette))
    )
    

    if not model_order or len(model_order) != len(set(model_order)):
        raise ValueError("model_order must contain unique model IDs.")
    if baseline_key in surrogates or len(surrogates) != len(set(surrogates)):
        raise ValueError("Select unique surrogates and exclude baseline_key.")

    # missing_hatches = [s for s in surrogates if s not in surr_hatches]
    # if missing_hatches:
    #     raise ValueError(f"Missing hatches for: {missing_hatches}")

    methods = surrogates if baseline_key is None else [baseline_key, *surrogates]
    if not methods:
        raise ValueError("Select at least one surrogate when baseline_key=None.")
    
    centers = np.arange(len(model_order))
    spacing = min(0.8 / len(methods), 0.50)
    offsets = (np.arange(len(methods)) - (len(methods) - 1) / 2) * spacing
    box_width = spacing * 0.85
    rng = np.random.default_rng(seed)
    jitter = 0.30 * box_width

    facecolors = {method: "white" for method in methods}
    facecolors[baseline_key] = "#E0E0E0"
    hatches = {method: surr_hatches[method] for method in surrogates}
    hatches[baseline_key] = None

    with plt.rc_context({"font.size": fontsize,
                         "hatch.linewidth": hatch_linewidth}):
        fig, ax = plt.subplots(figsize=figsize, layout="constrained")

        for center, model in zip(centers, model_order):
            model_data = df.loc[df["model"].eq(model)]

            for offset, method in zip(offsets, methods):
                values = model_data.loc[
                    model_data[surrogate_col].eq(method), metric
                ].to_numpy(dtype=float, na_value=np.nan)
                values = values[np.isfinite(values)]

                if values.size == 0:
                    continue  # Keep the method's position empty

                position = center + offset

                ax.boxplot(
                    [values], positions=[position], widths=box_width,
                    manage_ticks=False, patch_artist=True, showfliers=False,
                    boxprops={"facecolor": facecolors[method],
                            "edgecolor": "black", "linewidth": linewidth,
                            "hatch": hatches[method]},
                    medianprops={"color": "darkred", "linewidth": 1.6, "zorder": 4},
                    whiskerprops={"color": "black", "linewidth": linewidth},
                    capprops={"color": "black", "linewidth": linewidth},
                )

                x = position + rng.uniform(-jitter, jitter, size=values.size)
                ax.scatter(
                    x, values, s=point_size, color=point_colors.get(model, point_color),
                    alpha=point_alpha, edgecolors="none", zorder=3,
                )

        model_labels = []
        for model in model_order:
            label = model_names.get(model, model)

            if datasets_per_model is not None:
                label = f"{label} ({datasets_per_model[model]})"

            model_labels.append(label)

        ax.set_xticks(centers, labels=model_labels)
        ax.set_xlim(-0.6, len(model_order) - 0.4)
        ax.set_ylabel(metric if ylabel is None else ylabel)

        if hline is not None:
            ax.axhline(hline, color="#555555", linestyle="--", linewidth=1.0, zorder=1)

        handles = [
            Patch(
                facecolor=facecolors[method], edgecolor="black",
                hatch=hatches[method], linewidth=linewidth,
                label=surr_model_names.get(
                    method, "Baseline" if method == baseline_key else method
                ),
            )
            for method in methods
        ]
        ax.legend(handles=handles, loc="upper center",
                  bbox_to_anchor=(0.5, -0.12),
                  fontsize=10,
                  ncol=min(len(methods), 9), frameon=True)

    return fig, ax

def plot_pairwise_heatmaps(
    pairwise_results,
    baseline_order=None,
    surrogate_order=None,
    value_col="mean_delta_pp",
    renamed_models=None,
    surr_renamed_models=None,
    include_global=True,
    panel_titles=None,
    cbar_label=None,
    figsize=(12.2, 4.9),
):
    data = pairwise_results.copy()

    base_models = (
        list(baseline_order) if baseline_order is not None
        else [m for m in data["baseline"].unique() if m != "global"]
    )
    has_global = include_global and data["baseline"].eq("global").any()
    row_order = [*base_models, "global"] if has_global else base_models

    surrogate_order = (
        list(surrogate_order) if surrogate_order is not None
        else list(data["comparator"].unique())
    )

    matrices = [
        data.loc[data["test_set"].eq(test_set)]
        .pivot(index="baseline", columns="comparator", values=value_col)
        .reindex(index=row_order, columns=surrogate_order)
        for test_set in ["real", "sobol"]
    ]
    matrices = [
        matrix.apply(pd.to_numeric, errors="raise").astype(float)
        for matrix in matrices
    ]
    values = np.concatenate([
        matrix.to_numpy(dtype=float, na_value=np.nan).ravel()
        for matrix in matrices
    ])
    finite_values = values[np.isfinite(values)]
    if not finite_values.size:
        raise ValueError("No finite pairwise differences to plot.")

    limit = float(np.abs(finite_values).max() or 1.0)
    baseline_names = renamed_models or {}
    surrogate_names = surr_renamed_models or {}

    # Build row labels with retained dataset counts (matching rank heatmaps)
    real_counts = (
        data.loc[data["test_set"].eq("real")]
        .groupby("baseline")["n_pairs"]
        .first()
        .to_dict()
    )
    row_labels = [
        f"Global ({int(real_counts[row])})" if row == "global" and row in real_counts
        else (
            f"{baseline_names.get(row, row)} ({int(real_counts[row])})"
            if row in real_counts
            else ("Global" if row == "global" else baseline_names.get(row, row))
        )
        for row in row_order
    ]
    col_labels = [surrogate_names.get(name, name) for name in surrogate_order]

    titles = panel_titles or [
        r"(a) Real test set (DECODE-OPT vs. competitors)",
        r"(b) Expanded test set (DECODE-OPT vs. competitors)",
    ]

    fig, axes = plt.subplots(
        1, 2,
        figsize=figsize,
        sharey=True,
        layout="constrained",
    )

    for panel_idx, (ax, matrix, title) in enumerate(zip(axes, matrices, titles)):
        annot = matrix.map(
            lambda v: rf"${v:+.1f}$" if np.isfinite(v) else ""
        )
        sns.heatmap(
            matrix,
            ax=ax,
            mask=matrix.isna(),
            annot=annot,
            fmt="",
            cmap="RdBu",
            center=0.0,
            vmin=-limit,
            vmax=limit,
            linewidths=0.6,
            linecolor="white",
            cbar=False,
            annot_kws={"fontsize": 10.5},
        )
        if has_global:
            ax.axhline(len(base_models), color="#222222", linewidth=1.8)

        ax.set_title(title, fontsize=12.5, pad=10)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_xticklabels(col_labels, rotation=25, ha="right", fontsize=10.5)
        if panel_idx == 1:
            ax.tick_params(axis="y", left=False)

    # Set shared y-tick labels after both heatmaps are drawn
    axes[0].set_yticklabels(row_labels, rotation=0, fontsize=10.5)

    if cbar_label is None:
        if value_col == "mean_percentual_improv":
            cbar_label = r"Mean relative fidelity change (\%)"
        else:
            cbar_label = r"Mean paired fidelity difference (pp)"

    colourbar = fig.colorbar(
        axes[0].collections[0],
        ax=axes,
        shrink=0.92,
        pad=0.02,
    )
    colourbar.set_label(cbar_label, fontsize=11.5)

    return fig, axes


def plot_rank_and_wins(
        ranks_df, wins_df, model_order, surrogate_order, surrogate_colors,
        datasets_per_model=None, model_names=None, surr_model_names=None,
        figsize=(14, 4.5)):
    """Plot average ranks and win counts or percentages in two panels."""
    model_names = model_names or {}
    surr_model_names = surr_model_names or {}

    if not model_order or not surrogate_order:
        raise ValueError("Select at least one model and one surrogate.")

    # Both input tables have model IDs as the index and surrogate IDs as columns.
    ranks = ranks_df.reindex(index=model_order, columns=surrogate_order)
    wins = wins_df.reindex(index=model_order, columns=surrogate_order)

    wins_ylabel = "Win count"
    if datasets_per_model is not None:
        counts = pd.Series(datasets_per_model, dtype=float).reindex(model_order)
        if counts.isna().any() or counts.lt(0).any():
            raise ValueError("Provide a valid dataset count for every model.")

        # Zero retained datasets gives an undefined percentage and no bar.
        wins = wins.div(counts.where(counts.gt(0)), axis="index").mul(100)
        wins_ylabel = "Wins (\%)"

    centers = np.arange(len(model_order))
    spacing = 0.80 / len(surrogate_order)
    offsets = (np.arange(len(surrogate_order)) - (len(surrogate_order) - 1) / 2) * spacing
    labels = [model_names.get(model, model) for model in model_order]

    fig, axes = plt.subplots(1, 2, figsize=figsize, sharex=True)
    handles = []

    for offset, surrogate in zip(offsets, surrogate_order):
        style = {
            "width": spacing * 0.85,
            "color": surrogate_colors[surrogate],
            "label": surr_model_names.get(surrogate, surrogate),
        }
        positions = centers + offset
        handles.append(axes[0].bar(positions, ranks[surrogate], **style))
        axes[1].bar(positions, wins[surrogate], **style)

    for ax, ylabel in zip(axes, ["Average rank", wins_ylabel]):
        ax.set_xticks(centers, labels=labels)
        ax.set_xlim(-0.6, len(model_order) - 0.4)
        ax.set_ylim(bottom=0)
        ax.set_ylabel(ylabel)
        ax.set_axisbelow(True)
        ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.3)

    fig.legend(handles=handles, loc="lower center",
            bbox_to_anchor=(0.5, 0.02), ncol=len(handles), frameon=True)
    fig.tight_layout(rect=(0, 0.12, 1, 1), w_pad=3)

    return fig, axes


def plot_paired_mcc_gap_summary(
    dataset_mean_df,
    gap_summary_df,
    surrogate_order,
    model_order,
    surr_model_names=None,
    model_names=None,
    model_palette=None,
    seed=42,
    figsize=(14.5, 6.2),
):
    """Plot dataset-level paired MCC difference distributions (surrogate - teacher)
    alongside 95% dataset-level bootstrap CIs per baseline and overall.
    """
    surr_names = surr_model_names or {}
    m_names = model_names or {}
    surrogates = list(surrogate_order)
    models = list(model_order)

    if model_palette is None:
        model_palette = sns.color_palette("tab10", len(models))
    model_colors = dict(zip(models, model_palette))

    rng = np.random.default_rng(seed)
    n_surr = len(surrogates)
    y_positions = np.arange(n_surr, dtype=float)

    fig, (ax_dist, ax_ci) = plt.subplots(
        1, 2,
        figsize=figsize,
        sharey=True,
        gridspec_kw={"width_ratios": [1.32, 1.0]},
    )

    # Alternating row shading and subtle separator between competitors and DECODE variants
    decode_start = next((idx for idx, s in enumerate(surrogates) if s.startswith("decode")), None)
    for ax in (ax_dist, ax_ci):
        for i in range(n_surr):
            if i % 2 == 1:
                ax.axhspan(i - 0.48, i + 0.48, color="#F4F5F7", zorder=0)
        if decode_start is not None and 0 < decode_start < n_surr:
            ax.axhline(decode_start - 0.5, color="#888888", linestyle=":", linewidth=1.0, zorder=1)
        ax.axvline(0.0, color="#222222", linestyle="--", linewidth=1.1, zorder=2)
        ax.grid(axis="x", linestyle="--", linewidth=0.6, alpha=0.35, zorder=0)
        ax.set_axisbelow(True)

    # --- Panel (a): Dataset-level raincloud + mean & 95% BCa bootstrap CI ---
    global_ds_stats = gap_summary_df.loc[
        gap_summary_df["scope"].eq("global_dataset_mean")
    ].set_index("surrogate")

    for i, surr in enumerate(surrogates):
        vals = dataset_mean_df.loc[
            dataset_mean_df["surrogate"].eq(surr), "delta"
        ].to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue

        is_decode = surr.startswith("decode")
        fill_color = "#C8524B" if is_decode else "#4A7AB5"
        edge_color = "#8E2D28" if is_decode else "#264B77"

        # Upper half-KDE violin
        if vals.size >= 3 and np.std(vals) > 1e-10:
            kde = gaussian_kde(vals)
            x_grid = np.linspace(vals.min(), vals.max(), 200)
            density = kde(x_grid)
            if density.max() > 0:
                density = (density / density.max()) * 0.34
                ax_dist.fill_between(
                    x_grid, i - 0.02, i - 0.02 - density,
                    facecolor=fill_color, alpha=0.28, edgecolor=edge_color,
                    linewidth=0.9, zorder=3,
                )

        # Horizontal IQR box + whiskers centered slightly below midline
        ax_dist.boxplot(
            [vals],
            positions=[i + 0.06],
            vert=False,
            widths=0.14,
            manage_ticks=False,
            patch_artist=True,
            showfliers=False,
            boxprops={"facecolor": "white", "edgecolor": "#222222", "linewidth": 0.9, "zorder": 4},
            medianprops={"color": "#222222", "linewidth": 1.6, "zorder": 5},
            whiskerprops={"color": "#222222", "linewidth": 0.9, "zorder": 4},
            capprops={"color": "#222222", "linewidth": 0.9, "zorder": 4},
        )

        # Jittered individual dataset points (N=70)
        y_pts = (i + 0.27) + rng.uniform(-0.075, 0.075, size=vals.size)
        ax_dist.scatter(
            vals, y_pts,
            s=11, color=fill_color, alpha=0.45, edgecolors="none", zorder=3,
        )

        # Mean + 95% BCa bootstrap CI overlay
        if surr in global_ds_stats.index:
            row = global_ds_stats.loc[surr]
            mean_val = float(row["mean_gap"])
            ci_lo = float(row["ci_low_95"])
            ci_hi = float(row["ci_high_95"])
            ax_dist.errorbar(
                mean_val, i - 0.08,
                xerr=[[mean_val - ci_lo], [ci_hi - mean_val]],
                fmt="D", color="#111111", markerfacecolor="#FFD166",
                markeredgecolor="#111111", markeredgewidth=0.9,
                markersize=5.5, elinewidth=1.8, capsize=3.0, zorder=6,
            )

    ax_dist.set_yticks(y_positions)
    ax_dist.set_yticklabels([surr_names.get(s, s) for s in surrogates], fontsize=11)
    ax_dist.set_ylim(n_surr - 0.5, -0.5)
    ax_dist.set_xlabel(r"Paired $\Delta\mathrm{MCC}$ (Surrogate $-$ Teacher)", fontsize=12)
    ax_dist.set_title(r"(a) Dataset-level $\Delta\mathrm{MCC}$ distribution ($N=70$)", fontsize=13)

    dist_handles = [
        Line2D([0], [0], marker="D", color="#111111", markerfacecolor="#FFD166",
               markeredgecolor="#111111", markersize=5.5, linewidth=1.8,
               label=r"Mean $\pm$ 95\% BCa CI"),
        Patch(facecolor="white", edgecolor="#222222", linewidth=0.9,
              label=r"Median \& IQR"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#4A7AB5",
               alpha=0.65, markersize=5, label=r"Competitors ($N=70$)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#C8524B",
               alpha=0.65, markersize=5, label=r"DECODE variants ($N=70$)"),
    ]
    ax_dist.legend(
        handles=dist_handles, loc="upper center", bbox_to_anchor=(0.5, -0.13),
        ncol=2, fontsize=9.5, frameon=True, facecolor="white",
    )

    # --- Panel (b): Mean Delta MCC + 95% dataset-level CI per baseline & overall ---
    offsets = np.linspace(-0.27, 0.15, len(models))
    macro_stats = gap_summary_df.loc[
        gap_summary_df["scope"].eq("global_macro_avg")
    ].set_index("surrogate")

    ci_handles = []
    for m_idx, (model_name, offset) in enumerate(zip(models, offsets)):
        m_stats = gap_summary_df.loc[
            gap_summary_df["scope"].eq(model_name)
        ].set_index("surrogate")
        color = model_colors[model_name]

        for i, surr in enumerate(surrogates):
            if surr not in m_stats.index:
                continue
            row = m_stats.loc[surr]
            mean_val = float(row["mean_gap"])
            ci_lo = float(row["ci_low_95"])
            ci_hi = float(row["ci_high_95"])
            ax_ci.errorbar(
                mean_val, i + offset,
                xerr=[[mean_val - ci_lo], [ci_hi - mean_val]],
                fmt="o", color=color, markersize=4.2,
                elinewidth=1.25, capsize=2.0, alpha=0.92, zorder=4,
            )

        ci_handles.append(
            Line2D([0], [0], marker="o", color=color, markersize=4.8,
                   linewidth=1.3, label=m_names.get(model_name, model_name))
        )

    # Overall macro-average (cluster bootstrap over datasets)
    for i, surr in enumerate(surrogates):
        if surr not in macro_stats.index:
            continue
        row = macro_stats.loc[surr]
        mean_val = float(row["mean_gap"])
        ci_lo = float(row["ci_low_95"])
        ci_hi = float(row["ci_high_95"])
        ax_ci.errorbar(
            mean_val, i + 0.29,
            xerr=[[mean_val - ci_lo], [ci_hi - mean_val]],
            fmt="D", color="#111111", markerfacecolor="#111111",
            markersize=4.8, elinewidth=1.9, capsize=2.8, zorder=6,
        )

    ci_handles.append(
        Line2D([0], [0], marker="D", color="#111111", markersize=5.0,
               linewidth=1.9, label="Average (6 baselines)")
    )

    ax_ci.set_xlabel(r"Mean $\Delta\mathrm{MCC}$ (95\% dataset-level bootstrap CI)", fontsize=12)
    ax_ci.set_title(r"(b) Mean $\Delta\mathrm{MCC}$ \& 95\% CI per baseline", fontsize=13)
    ax_ci.tick_params(axis="y", left=False)
    ax_ci.legend(
        handles=ci_handles, loc="upper center", bbox_to_anchor=(0.5, -0.13),
        ncol=3, fontsize=9.2, frameon=True, facecolor="white", columnspacing=1.0,
    )

    fig.tight_layout(w_pad=1.6)
    return fig, (ax_dist, ax_ci)


def plot_average_rank_heatmap(
    omnibus_df,
    p_matrices,
    surrogate_order,
    model_order,
    surr_model_names=None,
    model_names=None,
    alpha=0.05,
    title=None,
    figsize=(10.5, 4.8),
):
    """Plot a 7x8 average-rank heatmap (6 baselines + Global row) anchored on [1, k],
    marking the row best in bold and highlighting methods statistically indistinguishable
    from the row best (Holm-adjusted Wilcoxon p_holm >= alpha).
    """
    surr_names = surr_model_names or {}
    m_names = model_names or {}
    surrogates = list(surrogate_order)
    scopes = [*model_order, "global"]
    k = len(surrogates)

    rank_cols = [f"rank_{s}" for s in surrogates]
    rank_df = (
        omnibus_df.set_index("scope")
        .reindex(scopes)[rank_cols]
        .rename(columns={f"rank_{s}": s for s in surrogates})
    )

    # Order columns by global average rank (best to worst)
    ordered_surrs = rank_df.loc["global"].sort_values(ascending=True).index.tolist()
    rank_df = rank_df[ordered_surrs]

    row_labels = [
        f"{m_names.get(sc, sc)} ({int(omnibus_df.loc[omnibus_df['scope'].eq(sc), 'n_datasets'].iloc[0])})"
        if sc != "global"
        else f"Global ({int(omnibus_df.loc[omnibus_df['scope'].eq('global'), 'n_datasets'].iloc[0])})"
        for sc in scopes
    ]
    col_labels = [surr_names.get(s, s) for s in ordered_surrs]

    # Build LaTeX-formatted annotation strings & best-cell coordinates
    annot = pd.DataFrame("", index=scopes, columns=ordered_surrs, dtype=object)
    best_cells = []
    for r_idx, sc in enumerate(scopes):
        row_vals = rank_df.loc[sc]
        best_surr = row_vals.idxmin()
        best_c_idx = ordered_surrs.index(best_surr)
        best_cells.append((r_idx, best_c_idx))
        p_mat = p_matrices.get(sc)

        for s in ordered_surrs:
            val = float(row_vals[s])
            if s == best_surr:
                annot.loc[sc, s] = rf"$\mathbf{{{val:.2f}}}$"
            elif p_mat is not None and pd.notna(p_mat.loc[best_surr, s]) and p_mat.loc[best_surr, s] >= alpha:
                annot.loc[sc, s] = rf"${val:.2f}^\dagger$"
            else:
                annot.loc[sc, s] = rf"${val:.2f}$"

    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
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
        cbar_kws={"label": rf"Average rank ($1 = \mathrm{{best}},\ {k} = \mathrm{{worst}}$)", "shrink": 0.95},
        annot_kws={"fontsize": 10.5},
    )

    # Subtle divider separating the 6 baselines from the Global summary row
    ax.axhline(len(model_order), color="#222222", linewidth=1.8)

    # Crisp outline around each row's best-ranked surrogate
    for r_idx, c_idx in best_cells:
        ax.add_patch(
            plt.Rectangle(
                (c_idx, r_idx), 1, 1,
                fill=False, edgecolor="#111111", linewidth=1.4, zorder=5,
            )
        )

    ax.set_yticklabels(row_labels, rotation=0, fontsize=10.5)
    ax.set_xticklabels(col_labels, rotation=25, ha="right", fontsize=10.5)
    ax.set_xlabel("")
    ax.set_ylabel("")
    if title:
        ax.set_title(title, fontsize=13, pad=10)

    fig.text(
        0.44, -0.04,
        r"Bold / boxed: lowest (best) average rank per row. $\dagger$: statistically indistinguishable from row best (Holm-adjusted Wilcoxon, $p_{\mathrm{Holm}} \ge 0.05$).",
        ha="center", va="top", fontsize=9.2, color="#333333",
    )

    return fig, ax


def plot_side_by_side_rank_heatmaps(
    left_omnibus_df,
    right_omnibus_df,
    surrogate_order,
    model_order,
    left_title,
    right_title,
    surr_model_names=None,
    model_names=None,
    figsize=(14.5, 4.9),
):
    """Plot two side-by-side average-rank heatmaps sharing the same surrogate
    column order and [1, k] color scale so regime inversions stand out visually.
    """
    surr_names = surr_model_names or {}
    m_names = model_names or {}
    surrogates = list(surrogate_order)
    scopes = [*model_order, "global"]
    k = len(surrogates)
    rank_cols = [f"rank_{s}" for s in surrogates]

    def _extract_ranks(omni_df):
        return (
            omni_df.set_index("scope")
            .reindex(scopes)[rank_cols]
            .rename(columns={f"rank_{s}": s for s in surrogates})
        )

    left_df = _extract_ranks(left_omnibus_df)
    right_df = _extract_ranks(right_omnibus_df)

    row_labels = [
        f"{m_names.get(sc, sc)} ({int(left_omnibus_df.loc[left_omnibus_df['scope'].eq(sc), 'n_datasets'].iloc[0])})"
        if sc != "global"
        else f"Global ({int(left_omnibus_df.loc[left_omnibus_df['scope'].eq('global'), 'n_datasets'].iloc[0])})"
        for sc in scopes
    ]
    col_labels = [surr_names.get(s, s) for s in surrogates]
    decode_start = next((idx for idx, s in enumerate(surrogates) if s.startswith("decode")), None)

    fig, axes = plt.subplots(
        1, 2,
        figsize=figsize,
        sharey=True,
        layout="constrained",
    )

    for panel_idx, (ax, rank_df, panel_title) in enumerate(
        zip(axes, [left_df, right_df], [left_title, right_title])
    ):
        annot = pd.DataFrame("", index=scopes, columns=surrogates, dtype=object)
        best_cells = []
        for r_idx, sc in enumerate(scopes):
            row_vals = rank_df.loc[sc]
            best_surr = row_vals.idxmin()
            best_cells.append((r_idx, surrogates.index(best_surr)))
            for s in surrogates:
                val = float(row_vals[s])
                if s == best_surr:
                    annot.loc[sc, s] = rf"$\mathbf{{{val:.2f}}}$"
                else:
                    annot.loc[sc, s] = rf"${val:.2f}$"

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
            annot_kws={"fontsize": 10.5},
        )

        # Divider above Global summary row
        ax.axhline(len(model_order), color="#222222", linewidth=1.8)
        # Subtle divider separating competitors from DECODE variants
        if decode_start is not None and 0 < decode_start < k:
            ax.axvline(decode_start, color="#222222", linestyle="--", linewidth=1.2)

        # Crisp outline around each row's best-ranked surrogate
        for r_idx, c_idx in best_cells:
            ax.add_patch(
                plt.Rectangle(
                    (c_idx, r_idx), 1, 1,
                    fill=False, edgecolor="#111111", linewidth=1.4, zorder=5,
                )
            )

        ax.set_xticklabels(col_labels, rotation=25, ha="right", fontsize=10.5)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_title(panel_title, fontsize=12.5, pad=10)

        if panel_idx == 1:
            ax.tick_params(axis="y", left=False)

    # Set shared y-tick labels after both heatmaps are drawn so Panel (b) doesn't overwrite them
    axes[0].set_yticklabels(row_labels, rotation=0, fontsize=10.5)

    cbar = fig.colorbar(
        axes[0].collections[0],
        ax=axes,
        shrink=0.92,
        pad=0.02,
    )
    cbar.set_label(rf"Average rank ($1 = \mathrm{{best}},\ {k} = \mathrm{{worst}}$)", fontsize=11.5)

    return fig, axes

if __name__ == '__main__':

    #######################################################
    ##################### LOAD RESULTS ####################
    #######################################################
       
    real_perf_metrics_df = pd.DataFrame()
    real_xai_metrics_df = pd.DataFrame()
    sobol_xai_metrics_df = pd.DataFrame()
    baseline_metrics_df = pd.DataFrame()
    base_results_path = os.path.join(configs.folders.results, 'comparative_testing')

    for seed in SEEDS:
        real_perf_metrics_df_aux = pd.read_csv(os.path.join(base_results_path, f'seed_{seed}', 'real_perf_metrics.csv'))
        real_xai_metrics_df_aux = pd.read_csv(os.path.join(base_results_path, f'seed_{seed}', 'real_xai_metrics.csv'))
        sobol_xai_metrics_df_aux = pd.read_csv(os.path.join(base_results_path, f'seed_{seed}', 'sobol_xai_metrics.csv'))
        baseline_metrics_df_aux = pd.read_csv(os.path.join(configs.folders.results, 'baseline_metrics', f'seed_{seed}', 'baseline_metrics.csv'))
        real_perf_metrics_df_aux['seed'] = seed
        real_xai_metrics_df_aux['seed'] = seed
        baseline_metrics_df_aux['seed'] = seed
        sobol_xai_metrics_df_aux['seed'] = seed
        # concatenating
        real_perf_metrics_df = pd.concat([real_perf_metrics_df, real_perf_metrics_df_aux], axis = 0, ignore_index = True)
        real_xai_metrics_df = pd.concat([real_xai_metrics_df, real_xai_metrics_df_aux], axis = 0, ignore_index = True)
        sobol_xai_metrics_df = pd.concat([sobol_xai_metrics_df, sobol_xai_metrics_df_aux], axis = 0, ignore_index = True)
        baseline_metrics_df = pd.concat([baseline_metrics_df, baseline_metrics_df_aux], axis = 0, ignore_index = True)


    # Filtering results to only get valid comparison results, where for each model-dataset combination, all surrogate models have at least 1 seed of results
    filtered_real_perf_metrics_df, retained_perf_keys, retained_seeds_perf = filter_surrogate_results(
        results_df = real_perf_metrics_df,
        counters_base_path = 'results/comparative_testing',
        seeds = SEEDS,
        selected_surrogates = surr_model_order,
        required_metrics = ['mcc'],
        require_all_seeds = False
    )

    # Aligning the filtered results with the baseline metrics, so that we can compare the surrogate models with the baseline models
    keys = ["dataset", "model", "seed"]
    metrics = ["mcc", "accuracy", "f1_score", "precision", "recall"]
    filtered_baseline_metrics_df = retained_perf_keys.merge(
        baseline_metrics_df[keys + metrics],
        on = keys,
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    # XAI metrics on the real test set
    filtered_real_xai_metrics_df, _, retained_seeds_xai = filter_surrogate_results(
        results_df = real_xai_metrics_df,
        counters_base_path = 'results/comparative_testing',
        seeds = SEEDS,
        selected_surrogates = surr_model_order,
        required_metrics = ['fidelity', 'correctness', 'kappa', 'jaccard'],
        require_all_seeds = False
    )

    # XAI metrics on the Sobol test set
    filtered_sobol_xai_metrics_df, _, retained_seeds_sobol = filter_surrogate_results(
        results_df = sobol_xai_metrics_df,
        counters_base_path = 'results/comparative_testing',
        seeds = SEEDS,
        selected_surrogates = surr_model_order,
        required_metrics = ['fidelity', 'correctness', 'kappa', 'jaccard'],
        require_all_seeds = False
    )

    datasets_per_model_real_perf = {baseline: len(group.dataset.unique()) for baseline, group in filtered_real_perf_metrics_df.groupby("model")}
    for baseline, group in filtered_real_perf_metrics_df.groupby("model"):
        print(f"{baseline}: Number of available datasets for comparison: {len(group.dataset.unique())}")
    datasets_per_model_real_xai = {baseline: len(group.dataset.unique()) for baseline, group in filtered_real_xai_metrics_df.groupby("model")}
    for baseline, group in filtered_real_xai_metrics_df.groupby("model"):
        print(f"{baseline}: Number of available datasets for comparison: {len(group.dataset.unique())}")
    datasets_per_model_xai_sobol = {baseline: len(group.dataset.unique()) for baseline, group in filtered_sobol_xai_metrics_df.groupby("model")}
    for baseline, group in filtered_sobol_xai_metrics_df.groupby("model"):
        print(f"{baseline}: Number of available datasets for comparison: {len(group.dataset.unique())}")

    # Averaging valid results across seeds
    average_filtered_real_perf_metrics_df = filtered_real_perf_metrics_df.groupby(['dataset', 'model', 'surrogate']).agg({'mcc': 'mean', 'accuracy': 'mean', 'f1_score': 'mean', 'precision': 'mean', 'recall': 'mean'}).reset_index()
    average_baseline_metrics_df = filtered_baseline_metrics_df.groupby(['dataset', 'model']).agg({'mcc': 'mean', 'accuracy': 'mean', 'f1_score': 'mean', 'precision': 'mean', 'recall': 'mean'}).reset_index()
    average_baseline_metrics_df['surrogate'] = 'baseline'
    average_filtered_real_xai_metrics_df = filtered_real_xai_metrics_df.groupby(['dataset', 'model', 'surrogate']).agg({'fidelity': 'mean', 'correctness': 'mean', 'kappa': 'mean', 'jaccard': 'mean'}).reset_index()
    average_filtered_sobol_xai_metrics_df = filtered_sobol_xai_metrics_df.groupby(['dataset', 'model', 'surrogate']).agg({'fidelity': 'mean', 'correctness': 'mean', 'kappa': 'mean', 'jaccard': 'mean'}).reset_index()

    # Store results
    average_filtered_real_perf_metrics_df.to_csv(os.path.join(target_results_path, 'average_filtered_real_perf_metrics.csv'), index = False)
    average_filtered_real_xai_metrics_df.to_csv(os.path.join(target_results_path, 'average_filtered_real_xai_metrics.csv'), index = False)
    average_filtered_sobol_xai_metrics_df.to_csv(os.path.join(target_results_path, 'average_filtered_sobol_xai_metrics.csv'), index = False)
    average_baseline_metrics_df.to_csv(os.path.join(target_results_path, 'average_baseline_metrics.csv'), index = False)


    ###################################################################
    ##################### PERFORMANCE ANALYSIS ########################
    ###################################################################
    
    ##### 2.1. PERFORMANCE BOXPLOTS ON REAL TEST SET #####

    # Adding to the plot df the baseline performance metric
    perf_cols = ["dataset", "model", "surrogate", "mcc", "f1_score", "accuracy", "precision", "recall"]
    final_perf_df = pd.concat(
        [
            average_filtered_real_perf_metrics_df[perf_cols],
            average_baseline_metrics_df[perf_cols],
        ],
        ignore_index=True,
    )

    fig, ax = plot_grouped_surrogate_boxplots(
        final_perf_df, metric="mcc",
        model_order = model_order,
        surr_model_order = surr_model_order_reduced,
        surr_hatches = hatch_dict,
        model_names = model_names,
        surr_model_names = surr_model_names,
        surrogate_col = "surrogate",
        baseline_key = "baseline",
        ylabel = "MCC",
        hatch_linewidth = 0.2,
        linewidth = 0.6,
        palette = palettes.custom_palette,
        point_alpha = 0.35,
        figsize = (14, 5),
        datasets_per_model = datasets_per_model_real_perf
    )
    fig.savefig(os.path.join(target_fig_path, 'real_test_set_mcc_boxplot.pdf'), bbox_inches = 'tight', dpi = 300)


    ##### 2.2. AVERAGE PERFORMANCE METRICS TABLE #####

    average_perf_metrics_df = pd.DataFrame()
    for model_name, group in final_perf_df.groupby("model"):
        avg_metrics = group.groupby("surrogate")[["accuracy", "f1_score", "precision", "recall", "mcc"]].mean().reset_index()
        avg_metrics["model"] = model_name
        average_perf_metrics_df = pd.concat([average_perf_metrics_df, avg_metrics], ignore_index=True)
    # Sorting the table according to a predetermined model order
    average_perf_metrics_df["surrogate"] = pd.Categorical(
        average_perf_metrics_df["surrogate"],
        categories = ['baseline'] + surr_model_order,
        ordered = True,
    )
    average_perf_metrics_df = average_perf_metrics_df.sort_values(
        "surrogate"
    ).reset_index(drop=True)
    # storing the results
    average_perf_metrics_df.to_csv(os.path.join(target_results_path, 'average_perf_metrics.csv'), index = False)

    # Table for the paper
    final_perf_table = (
        average_perf_metrics_df.loc[
            average_perf_metrics_df["model"].isin(model_order)
            & average_perf_metrics_df["surrogate"].isin(['baseline'] + surr_model_order)
        ]
        .pivot(index="model", columns="surrogate", values="mcc")
        .reindex(index=model_order, columns= ['baseline'] + surr_model_order)
        .rename(index=model_names, columns = surr_model_names)
        .rename_axis(index="Model", columns=None)
    )
    final_perf_table.round(3).to_csv(os.path.join(target_results_path, 'final_perf_table.csv'), index = True)

    print('================================')
    print('Final performance table (MCC) for the real test set:')
    print(final_perf_table.to_markdown())
    print('================================\n')

    # Focused 8-surrogate MCC table across the 6 baselines + 7th Average row
    reduced_perf_cols = ['baseline'] + surr_model_order_reduced
    final_perf_table_reduced = (
        average_perf_metrics_df.loc[
            average_perf_metrics_df["model"].isin(model_order)
            & average_perf_metrics_df["surrogate"].isin(reduced_perf_cols)
        ]
        .pivot(index="model", columns="surrogate", values="mcc")
        .reindex(index=model_order, columns=reduced_perf_cols)
        .rename(index=model_names, columns={'baseline': 'Baseline', **surr_model_names})
        .rename_axis(index="Model", columns=None)
    )
    final_perf_table_reduced.loc["Average"] = final_perf_table_reduced.mean(axis=0)
    final_perf_table_reduced.round(3).to_csv(
        os.path.join(target_results_path, 'final_perf_table_reduced.csv'),
        index=True,
    )

    print('================================')
    print('Average real-test MCC table (8 target surrogates across 6 baselines + Average row):')
    print(final_perf_table_reduced.round(3).to_markdown(floatfmt=".3f"))
    print('================================\n')


    ##### 2.3. PERFORMANCE DROP ANALYSIS & DATASET-LEVEL UNCERTAINTY (95% CI) #####

    diff_df = final_perf_table.sub(final_perf_table['baseline'], axis = 0)
    diff_df = diff_df.drop(columns = ['baseline'])
    diff_df.round(3).to_csv(os.path.join(target_results_path, 'performance_drop_comparison.csv'), index = True)

    print('================================')
    print('Performance drop table (MCC) compared to baseline for the real test set:')
    print(diff_df.to_markdown())
    print('================================\n')

    # Paired MCC differences from the teacher model & 95% dataset-level bootstrap CIs
    paired_mcc_df, dataset_mean_mcc_gap_df, real_mcc_gap_ci_df = compute_paired_mcc_gap_stats(
        perf_df = average_filtered_real_perf_metrics_df,
        baseline_df = average_baseline_metrics_df,
        surrogates = surr_model_order_reduced,
        model_order = model_order,
        metric = "mcc",
        n_resamples = 10000,
        confidence_level = 0.95,
        seed = 42,
    )
    real_mcc_gap_ci_df.to_csv(
        os.path.join(target_results_path, 'real_mcc_paired_gap_ci.csv'),
        index = False,
    )

    # Paper-ready 7-row x 8-column table: Mean Delta MCC [95% CI] per baseline + Average row
    gap_ci_table_scopes = [*model_order, "global_macro_avg"]
    scope_display_names = {**model_names, "global_macro_avg": "Average"}
    gap_ci_formatted = pd.DataFrame(
        index = [scope_display_names[sc] for sc in gap_ci_table_scopes],
        columns = [surr_model_names[s] for s in surr_model_order_reduced],
        dtype = object,
    )
    gap_ci_formatted.index.name = "Model"
    for sc in gap_ci_table_scopes:
        sc_df = real_mcc_gap_ci_df.loc[real_mcc_gap_ci_df["scope"].eq(sc)].set_index("surrogate")
        for s in surr_model_order_reduced:
            r = sc_df.loc[s]
            gap_ci_formatted.loc[scope_display_names[sc], surr_model_names[s]] = (
                f"{r['mean_gap']:+.3f} [{r['ci_low_95']:+.3f}, {r['ci_high_95']:+.3f}]"
            )
    gap_ci_formatted.to_csv(
        os.path.join(target_results_path, 'real_mcc_gap_ci_table.csv'),
        index = True,
    )

    print('================================')
    print('Mean paired MCC gap (Surrogate - Teacher) with 95% dataset-level bootstrap CI:')
    print(gap_ci_formatted.to_markdown())
    print('================================\n')

    # Concise dataset-level distribution summary across all 70 datasets
    ds_dist_summary = real_mcc_gap_ci_df.loc[
        real_mcc_gap_ci_df["scope"].eq("global_dataset_mean")
    ].copy()
    ds_dist_summary["surrogate"] = ds_dist_summary["surrogate"].map(surr_model_names)
    print('================================')
    print('Dataset-level paired MCC gap distribution summary (N=70 datasets, averaged across teachers):')
    print(
        ds_dist_summary[[
            "surrogate", "n_datasets", "mean_gap", "ci_low_95", "ci_high_95",
            "median_gap", "q25", "q75", "pct_ge_teacher", "pct_within_005",
        ]].to_markdown(index = False, floatfmt = ".3f")
    )
    print('================================\n')

    # Figure 1: 2-panel paired Delta MCC distribution + 95% CI forest plot
    fig, _ = plot_paired_mcc_gap_summary(
        dataset_mean_df = dataset_mean_mcc_gap_df,
        gap_summary_df = real_mcc_gap_ci_df,
        surrogate_order = surr_model_order_reduced,
        model_order = model_order,
        surr_model_names = surr_model_names,
        model_names = model_names,
        model_palette = palettes.custom_palette,
        seed = 42,
        figsize = (14.5, 6.2),
    )
    fig.savefig(
        os.path.join(target_fig_path, 'real_mcc_paired_diff_summary.pdf'),
        bbox_inches = 'tight',
        dpi = 300,
    )

    # Figure 2: Grouped boxplot of paired Delta MCC by teacher model
    fig, _ = plot_grouped_surrogate_boxplots(
        paired_mcc_df,
        metric = "delta",
        model_order = model_order,
        surr_model_order = surr_model_order_reduced,
        surr_hatches = hatch_dict,
        model_names = model_names,
        surr_model_names = surr_model_names,
        surrogate_col = "surrogate",
        baseline_key = None,
        ylabel = r"Paired $\Delta\mathrm{MCC}$ (Surrogate $-$ Teacher)",
        hatch_linewidth = 0.2,
        linewidth = 0.6,
        palette = palettes.custom_palette,
        point_alpha = 0.35,
        figsize = (14, 5),
        datasets_per_model = datasets_per_model_real_perf,
        hline = 0.0,
    )
    fig.savefig(
        os.path.join(target_fig_path, 'real_mcc_paired_diff_by_model_boxplot.pdf'),
        bbox_inches = 'tight',
        dpi = 300,
    )


    ##### 2.4. PERFORMANCE RANKING ANALYSIS #####

    ranking_real_perf_df = final_perf_df.copy()[['dataset', 'model', 'surrogate', 'mcc']]

    real_perf_rank_results = dict()
    real_perf_rank_results['average_rank'] = dict()
    real_perf_rank_results['winners_count'] = dict()
    real_perf_rank_results['retained_datasets'] = dict()

    # Only doing rankings for the 7 competitive (depth-constrained) surrogates
    target_surrogate_ranks = surr_model_order_competitive

    for baseline_model in model_order:
        real_perf_rank_results[baseline_model] = dict()
        # df contains: dataset, model, surrogate, fidelity
        subset = ranking_real_perf_df.loc[ranking_real_perf_df["model"].eq(baseline_model)]
        scores = subset.pivot(
            index="dataset",
            columns="surrogate",
            values="mcc",
        ).reindex(columns = target_surrogate_ranks)
        # Keep datasets where every requested surrogate has a valid result
        complete_scores = scores.dropna(axis=0, how="any")
        ranks = complete_scores.rank(
            axis=1,
            ascending=False,
            method="average",
        )
        # True for every surrogate matching the highest score in its row
        winners = complete_scores.eq(
            complete_scores.max(axis=1),
            axis=0,
        )
        winners = winners.sum(axis = 0)
        winners.name = f"{baseline_model}_winners_count"
        average_ranks = ranks.mean().sort_values()
        average_ranks.name = f"{baseline_model}_average_rank"
        real_perf_rank_results["average_rank"][baseline_model] = average_ranks.to_dict()
        real_perf_rank_results['winners_count'][baseline_model] = winners.to_dict()
        real_perf_rank_results['retained_datasets'][baseline_model] = len(complete_scores)

    real_perf_rankings = pd.DataFrame(real_perf_rank_results["average_rank"]).T.round(3)
    real_perf_wins = pd.DataFrame(real_perf_rank_results["winners_count"]).T.round(3)
    real_perf_rankings.to_csv(os.path.join(target_results_path, 'real_perf_rankings.csv'), index = True)
    real_perf_wins.to_csv(os.path.join(target_results_path, 'real_perf_wins.csv'), index = True)

    print('================================')
    print('Performance rankings for the real test set:')
    print(real_perf_rankings.to_markdown())
    print('================================')
    print('Performance wins for the real test set:')
    print(real_perf_wins.to_markdown())
    print('================================\n')


    ######################################################################
    ##################### EXPLAINABILITY ANALYSIS ########################
    ######################################################################

    ##### 3.1. EXPLAINABILTY INDICATORS BOXPLOTS #####

    y_labels = dict(
        fidelity = "Fidelity",
        correctness = "Correctness",
        kappa = "Cohen's Kappa",
        jaccard = "Jaccard Similarity"
    )

    for metric in ['fidelity', 'correctness', 'kappa', 'jaccard']:
        # Real test set
        fig, ax = plot_grouped_surrogate_boxplots(
            average_filtered_real_xai_metrics_df, metric = metric,
            model_order = model_order,
            surr_model_order = surr_model_order_reduced,
            surr_hatches = hatch_dict,
            model_names = model_names,
            surr_model_names = surr_model_names,
            surrogate_col = "surrogate",
            baseline_key = None,
            ylabel = y_labels[metric],
            hatch_linewidth = 0.2,
            linewidth = 0.6,
            palette = palettes.custom_palette,
            point_alpha = 0.35,
            figsize = (12, 5),
            datasets_per_model = datasets_per_model_real_xai
        )
        fig.savefig(os.path.join(target_fig_path, f'real_test_set_{metric}_boxplot.pdf'), bbox_inches = 'tight', dpi = 300)

        # Sobol test set
        fig, ax = plot_grouped_surrogate_boxplots(
            average_filtered_sobol_xai_metrics_df, metric = metric,
            model_order = model_order,
            surr_model_order = surr_model_order_reduced,
            surr_hatches = hatch_dict,
            model_names = model_names,
            surr_model_names = surr_model_names,
            surrogate_col = "surrogate",
            baseline_key = None,
            ylabel = y_labels[metric],
            hatch_linewidth = 0.2,
            linewidth = 0.6,
            palette = palettes.custom_palette,
            point_alpha = 0.35,
            datasets_per_model = datasets_per_model_xai_sobol,
            figsize = (12, 5)
        )
        fig.savefig(os.path.join(target_fig_path, f'sobol_test_set_{metric}_boxplot.pdf'), bbox_inches = 'tight', dpi = 300)


    ##### 3.2. EXPLAINABILTY INDICATORS AVERAGE VALUES #####

    # Real test set (dataset-level aggregation: mean across retained baselines per dataset, then across datasets)
    dataset_level_real_xai_metrics_df = (
        average_filtered_real_xai_metrics_df
        .groupby(["dataset", "surrogate"], as_index = False)[["fidelity", "correctness", "jaccard", "kappa"]]
        .mean()
    )
    dataset_level_real_xai_metrics_df["surrogate"] = pd.Categorical(
        dataset_level_real_xai_metrics_df["surrogate"],
        categories = surr_model_order,
        ordered = True,
    )
    global_average_real_xai_metrics_df = (
        dataset_level_real_xai_metrics_df
        .groupby("surrogate", observed = False)[["fidelity", "correctness", "jaccard", "kappa"]]
        .mean()
        .reset_index()
    )
    global_average_real_xai_metrics_df['Delta (Fid - Cor)'] = global_average_real_xai_metrics_df['fidelity'] - global_average_real_xai_metrics_df['correctness']
    global_average_real_xai_metrics_df.round(3).to_csv(os.path.join(target_results_path, 'global_average_real_xai_metrics.csv'), index = False)

    print('================================')
    print('Global average XAI metrics for the real test set (dataset-level mean across retained baselines):')
    print(global_average_real_xai_metrics_df.round(3).to_markdown())
    print('================================\n')

    # Sobol test set (dataset-level aggregation: mean across retained baselines per dataset, then across datasets)
    dataset_level_sobol_xai_metrics_df = (
        average_filtered_sobol_xai_metrics_df
        .groupby(["dataset", "surrogate"], as_index = False)[["fidelity", "jaccard", "kappa"]]
        .mean()
    )
    dataset_level_sobol_xai_metrics_df["surrogate"] = pd.Categorical(
        dataset_level_sobol_xai_metrics_df["surrogate"],
        categories = surr_model_order,
        ordered = True,
    )
    global_average_sobol_xai_metrics_df = (
        dataset_level_sobol_xai_metrics_df
        .groupby("surrogate", observed = False)[["fidelity", "jaccard", "kappa"]]
        .mean()
        .reset_index()
    )
    global_average_sobol_xai_metrics_df.round(3).to_csv(os.path.join(target_results_path, 'global_average_sobol_xai_metrics.csv'), index = False)
    
    print('================================')
    print('Global average XAI metrics for the sobol test set (dataset-level mean across retained baselines):')
    print(global_average_sobol_xai_metrics_df.round(3).to_markdown())
    print('================================\n')


    ##### 3.3. COMPARATIVE TABLE WITH MULTIPLE INDICATORS #####

    # Retrieving the average surrogate performance across all models
    global_avg_surr_performance = average_perf_metrics_df.groupby("surrogate")[["mcc"]].mean().reset_index()
    global_avg_surr_performance = global_avg_surr_performance[global_avg_surr_performance["surrogate"].isin(surr_model_order)]
    # Setting the surrogate column as index for all datasets
    global_average_real_xai_metrics_df.set_index("surrogate", inplace=True)
    global_average_sobol_xai_metrics_df.set_index("surrogate", inplace=True)
    global_avg_surr_performance.set_index("surrogate", inplace=True)
    # Renaming columns to avoid confusion when merging
    global_average_real_xai_metrics_df.rename(columns = dict(zip(global_average_real_xai_metrics_df.columns, [f"real_{col}" for col in global_average_real_xai_metrics_df.columns])), inplace = True)
    global_average_sobol_xai_metrics_df.rename(columns = dict(zip(global_average_sobol_xai_metrics_df.columns, [f"sobol_{col}" for col in global_average_sobol_xai_metrics_df.columns])), inplace = True)
    # Final table with all metrics
    global_average_sobol_xai_metrics_df = global_average_sobol_xai_metrics_df
    final_merged_table_xai = pd.concat([global_avg_surr_performance, global_average_real_xai_metrics_df, global_average_sobol_xai_metrics_df, ], axis = 1)
    final_merged_table_xai.round(3).to_csv(os.path.join(target_results_path, 'final_merged_table_xai_metrics.csv'), index = True)
    
    print('================================')
    print('Final merged table with XAI metrics and surrogate performance:')
    print(final_merged_table_xai.round(3).to_markdown(floatfmt = ".3f", missingval = "—"))
    print('================================\n')

    # Paper-ready Table 1 for Explainability Indicators (Real + Sobol + Delta Fidelity)
    xai_table_order = [
        'dt', 'trepan', 'bat', 'alpa',
        'prelim_kde', 'prelim_unif', 'prelim_smote', 'prelim_gmm',
        'decode', 'decode_opt',
        'decode_opt_pruned_3', 'decode_opt_pruned_5', 'decode_opt_pruned_7', 'decode_unl',
    ]
    xai_paper_df = final_merged_table_xai.reindex(xai_table_order)[[
        'real_fidelity', 'real_correctness', 'real_kappa', 'real_jaccard',
        'sobol_fidelity', 'sobol_kappa', 'sobol_jaccard',
    ]].copy()
    xai_paper_df['delta_fidelity_sobol_minus_real'] = (
        xai_paper_df['sobol_fidelity'] - xai_paper_df['real_fidelity']
    )

    xai_paper_csv = xai_paper_df.rename(
        index = surr_model_names,
        columns = {
            'real_fidelity': 'Real Fidelity',
            'real_correctness': 'Real Correctness',
            'real_kappa': 'Real Kappa',
            'real_jaccard': 'Real Jaccard',
            'sobol_fidelity': 'Expanded Fidelity',
            'sobol_kappa': 'Expanded Kappa',
            'sobol_jaccard': 'Expanded Jaccard',
            'delta_fidelity_sobol_minus_real': 'Delta Fidelity (Expanded - Real)',
        },
    ).round(3)
    xai_paper_csv.index.name = 'Surrogate'
    xai_paper_csv.to_csv(
        os.path.join(target_results_path, 'xai_indicators_summary_table.csv'),
        index = True,
    )

    # Identify best depth-constrained surrogate (excluding unconstrained decode_unl) per column for bolding
    constrained_sub = xai_paper_df.drop(index = ['decode_unl'])
    metric_cols_for_bold = [
        'real_fidelity', 'real_correctness', 'real_kappa', 'real_jaccard',
        'sobol_fidelity', 'sobol_kappa', 'sobol_jaccard',
    ]
    best_per_col = {col: round(float(constrained_sub[col].max()), 3) for col in metric_cols_for_bold}

    xai_tex_lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Global explainability indicators across $N=70$ datasets (per-dataset mean across retained baselines) on the empirical (real) and expanded test sets. $\Delta\mathrm{Fidelity} = \mathrm{Fidelity}_{\text{Exp}} - \mathrm{Fidelity}_{\text{Real}}$ highlights the regime shift between in-distribution and expanded-domain evaluation. Best values among depth-constrained surrogates are shown in \textbf{bold}; $^\star$denotes the unconstrained upper-bound reference (DECODE-UNL, $\text{max\_depth}=25$).}",
        r"\label{tab:xai_indicators_summary}",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"& \multicolumn{4}{c}{Real test set} & \multicolumn{3}{c}{Expanded test set} & \\",
        r"\cmidrule(lr){2-5} \cmidrule(lr){6-8}",
        r"Surrogate & Fidelity & Correctness & $\kappa$ & Jaccard & Fidelity & $\kappa$ & Jaccard & $\Delta\mathrm{Fidelity}$ \\",
        r"\midrule",
    ]
    for surr in xai_table_order:
        if surr in ('decode', 'decode_opt_pruned_3'):
            xai_tex_lines.append(r"\midrule")
        row = xai_paper_df.loc[surr]
        label = surr_model_names[surr] + (r"$^\star$" if surr == 'decode_unl' else "")
        cells = []
        for col in metric_cols_for_bold:
            val_r = round(float(row[col]), 3)
            if surr != 'decode_unl' and val_r == best_per_col[col]:
                cells.append(rf"$\mathbf{{{val_r:.3f}}}$")
            else:
                cells.append(f"${val_r:.3f}$")
        delta_val = float(row['delta_fidelity_sobol_minus_real'])
        cells.append(f"${delta_val:+.3f}$")
        xai_tex_lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    xai_tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ])

    with open(
        os.path.join(target_results_path, 'xai_indicators_summary_table.tex'),
        'w', encoding = 'utf-8',
    ) as tex_file:
        tex_file.write("\n".join(xai_tex_lines) + "\n")

    print('================================')
    print('Paper-ready Table 1 — Global XAI Indicators (Real, Sobol, and Delta Fidelity):')
    print(xai_paper_csv.to_markdown(floatfmt = ".3f"))
    print('================================\n')


    ##### 3.4. PAIRWISE ANALYSES #####
    # NOTE: The goal is to see fidelity comparisons between a set of surrogates for the real and the expanded, much more comprehensive sobol set
    
    pairwise_competitors = ['dt', 'trepan', 'bat', 'alpa', 'prelim_kde']
    results = []
    for test_set, df in {"real": average_filtered_real_xai_metrics_df, "sobol": average_filtered_sobol_xai_metrics_df}.items():
        # Per-baseline pairwise comparisons
        for baseline, group in df.groupby("model"):
            scores = group.pivot(
                index="dataset", columns="surrogate", values="fidelity"
            )
            for comparator in scores.columns:
                paired = scores[["decode_opt", comparator]].dropna()
                delta = (paired["decode_opt"] - paired[comparator]).round(12)
                percentual_improv = np.divide(
                    delta,
                    paired[comparator],
                    out=np.zeros_like(delta, dtype=float),
                    where=paired[comparator] != 0,
                )
                results.append({
                    "test_set": test_set,
                    "baseline": baseline,
                    "comparator": comparator,
                    "n_pairs": len(delta),
                    "mean_delta_pp": 100 * (delta.mean()),
                    "median_delta_pp": 100 * (delta.median()),
                    "mean_percentual_improv": 100 * (percentual_improv.mean()),
                    "wins": (delta > 0).sum(),
                    "ties": (delta == 0).sum(),
                    "losses": (delta < 0).sum(),
                })

        # Global dataset-level summary row (averaged across retained baselines per dataset, N=70)
        global_scores = (
            df.groupby(["dataset", "surrogate"])["fidelity"]
            .mean()
            .unstack()
        )
        for comparator in global_scores.columns:
            paired = global_scores[["decode_opt", comparator]].dropna()
            delta = (paired["decode_opt"] - paired[comparator]).round(12)
            percentual_improv = np.divide(
                delta,
                paired[comparator],
                out=np.zeros_like(delta, dtype=float),
                where=paired[comparator] != 0,
            )
            results.append({
                "test_set": test_set,
                "baseline": "global",
                "comparator": comparator,
                "n_pairs": len(delta),
                "mean_delta_pp": 100 * (delta.mean()),
                "median_delta_pp": 100 * (delta.median()),
                "mean_percentual_improv": 100 * (percentual_improv.mean()),
                "wins": (delta > 0).sum(),
                "ties": (delta == 0).sum(),
                "losses": (delta < 0).sum(),
            })

    pairwise_results = pd.DataFrame(results)
    pairwise_results = pairwise_results[pairwise_results['comparator'].isin(pairwise_competitors)]

    print('================================')
    print('Pairwise fidelity comparisons:')
    print(pairwise_results[pairwise_results['test_set'] == 'real'].head().to_markdown())
    print('================================\n')

    # Plotting the results through a heat map (styled to match the ranking heatmaps)
    fig, ax = plot_pairwise_heatmaps(
        pairwise_results,
        baseline_order = model_order,
        surrogate_order = pairwise_competitors,
        renamed_models = model_names,
        surr_renamed_models = surr_model_names,
        value_col = 'mean_delta_pp',
        include_global = True,
        figsize = (12.2, 4.9),
    )
    fig.savefig(os.path.join(target_fig_path, 'pairwise_fidelity_comparison_heatmap.pdf'), bbox_inches = 'tight', dpi = 300)


    ##### 3.5. RANKING COMPARISONS #####

    # getting the ranking dataframes
    ranking_real_xai_df = average_filtered_real_xai_metrics_df.copy()[['dataset', 'model', 'surrogate', 'fidelity']]
    ranking_sobol_xai_df = average_filtered_sobol_xai_metrics_df.copy()[['dataset', 'model', 'surrogate', 'fidelity']]

    real_xai_rank_results = dict()
    real_xai_rank_results['average_rank'] = dict()
    real_xai_rank_results['winners_count'] = dict()
    real_xai_rank_results['retained_datasets'] = dict()

    # Only doing rankings for the 7 competitive (depth-constrained) surrogates
    target_surrogate_ranks = surr_model_order_competitive

    for baseline_model in model_order:

        real_xai_rank_results[baseline_model] = dict()

        # df contains: dataset, model, surrogate, fidelity
        subset = ranking_real_xai_df.loc[ranking_real_xai_df["model"].eq(baseline_model)]

        scores = subset.pivot(
            index="dataset",
            columns="surrogate",
            values="fidelity",
        ).reindex(columns = target_surrogate_ranks)

        # Keep datasets where every requested surrogate has a valid result
        complete_scores = scores.dropna(axis=0, how="any")

        ranks = complete_scores.rank(
            axis=1,
            ascending=False,
            method="average",
        )

        # True for every surrogate matching the highest score in its row
        winners = complete_scores.eq(
            complete_scores.max(axis=1),
            axis=0,
        )
        winners = winners.sum(axis = 0)
        winners.name = f"{baseline_model}_winners_count"

        average_ranks = ranks.mean().sort_values()
        average_ranks.name = f"{baseline_model}_average_rank"

        real_xai_rank_results["average_rank"][baseline_model] = average_ranks.to_dict()
        real_xai_rank_results['winners_count'][baseline_model] = winners.to_dict()
        real_xai_rank_results['retained_datasets'][baseline_model] = len(complete_scores)

    real_xai_rankings = pd.DataFrame(real_xai_rank_results["average_rank"]).T.round(3)
    real_xai_wins = pd.DataFrame(real_xai_rank_results["winners_count"]).T.round(3)
    real_xai_rankings.to_csv(os.path.join(target_results_path, 'real_xai_rankings.csv'), index = True)
    real_xai_wins.to_csv(os.path.join(target_results_path, 'real_xai_wins.csv'), index = True)

    print('================================')
    print('XAI rankings for the real test set:')
    print(real_xai_rankings.to_markdown())
    print('================================')
    print('XAI wins for the real test set:')
    print(real_xai_wins.to_markdown())
    print('================================\n')


    sobol_xai_rank_results = dict()
    sobol_xai_rank_results['average_rank'] = dict()
    sobol_xai_rank_results['winners_count'] = dict()
    sobol_xai_rank_results['retained_datasets'] = dict()

    # Only doing rankings for the 7 competitive (depth-constrained) surrogates
    target_surrogate_ranks = surr_model_order_competitive

    for baseline_model in model_order:

        sobol_xai_rank_results[baseline_model] = dict()

        # df contains: dataset, model, surrogate, fidelity
        subset = ranking_sobol_xai_df.loc[ranking_sobol_xai_df["model"].eq(baseline_model)]

        scores = subset.pivot(
            index="dataset",
            columns="surrogate",
            values="fidelity",
        ).reindex(columns = target_surrogate_ranks)

        # Keep datasets where every requested surrogate has a valid result
        complete_scores = scores.dropna(axis=0, how="any")

        ranks = complete_scores.rank(
            axis=1,
            ascending=False,
            method="average",
        )

        # True for every surrogate matching the highest score in its row
        winners = complete_scores.eq(
            complete_scores.max(axis=1),
            axis=0,
        )
        winners = winners.sum(axis = 0)
        winners.name = f"{baseline_model}_winners_count"

        average_ranks = ranks.mean().sort_values()
        average_ranks.name = f"{baseline_model}_average_rank"

        sobol_xai_rank_results["average_rank"][baseline_model] = average_ranks.to_dict()
        sobol_xai_rank_results['winners_count'][baseline_model] = winners.to_dict()
        sobol_xai_rank_results['retained_datasets'][baseline_model] = len(complete_scores)

    sobol_xai_rankings = pd.DataFrame(sobol_xai_rank_results["average_rank"]).T.round(3)
    sobol_xai_wins = pd.DataFrame(sobol_xai_rank_results["winners_count"]).T.round(3)
    sobol_xai_rankings.to_csv(os.path.join(target_results_path, 'sobol_xai_rankings.csv'), index = True)
    sobol_xai_wins.to_csv(os.path.join(target_results_path, 'sobol_xai_wins.csv'), index = True)

    print('================================')
    print('XAI rankings for the Sobol test set:')
    print(sobol_xai_rankings.to_markdown())
    print('================================')
    print('XAI wins for the Sobol test set:')
    print(sobol_xai_wins.to_markdown())
    print('================================\n')


    ##### 3.6. BAR PLOT WITH RANKING COMPARISONS #####
    
    surrogate_order = surr_model_order_competitive
    surrogate_colors = dict(zip(
        surrogate_order,
        palettes.custom_palette[:len(surrogate_order)],
    ))

    fig, axes = plot_rank_and_wins(
        real_xai_rankings, real_xai_wins,
        model_order=model_order,
        surrogate_order=surrogate_order,
        surrogate_colors=surrogate_colors,
        datasets_per_model=datasets_per_model_real_xai,
        model_names=model_names,
        surr_model_names=surr_model_names,
    )
    fig.savefig(os.path.join(target_fig_path, 'real_test_set_xai_rankings.pdf'), bbox_inches = 'tight', dpi = 300)

    fig, axes = plot_rank_and_wins(
        sobol_xai_rankings, sobol_xai_wins,
        model_order=model_order,
        surrogate_order=surrogate_order,
        surrogate_colors=surrogate_colors,
        datasets_per_model=datasets_per_model_xai_sobol,
        model_names=model_names,
        surr_model_names=surr_model_names,
    )
    fig.savefig(os.path.join(target_fig_path, 'sobol_test_set_xai_rankings.pdf'), bbox_inches = 'tight', dpi = 300)


    ######################################################################
    ################## STATISTICAL SIGNIFICANCE TESTS ####################
    ######################################################################

    target_stats_path = os.path.join(target_results_path, 'statistical_tests')
    os.makedirs(target_stats_path, exist_ok = True)

    stat_surrogates = surr_model_order_competitive
    stat_analyses = [
        ("real_mcc", average_filtered_real_perf_metrics_df, "mcc", "Real test set MCC"),
        ("real_fidelity", average_filtered_real_xai_metrics_df, "fidelity", "Real test set Fidelity"),
        ("sobol_fidelity", average_filtered_sobol_xai_metrics_df, "fidelity", "Expanded test set Fidelity"),
    ]

    all_omnibus_dfs = []
    pairwise_results_by_analysis = {}
    p_matrices_by_analysis = {}

    for analysis_key, df_source, metric_name, label in stat_analyses:
        omnibus_df, pairwise_df, p_matrices = run_friedman_wilcoxon_analysis(
            df = df_source,
            metric = metric_name,
            surrogates = stat_surrogates,
            model_order = model_order,
            higher_is_better = True,
            require_all_models_global = False,
            analysis_name = analysis_key,
        )
        all_omnibus_dfs.append(omnibus_df)
        pairwise_results_by_analysis[analysis_key] = pairwise_df
        p_matrices_by_analysis[analysis_key] = p_matrices

        pairwise_df.to_csv(
            os.path.join(target_stats_path, f'wilcoxon_holm_pairwise_{analysis_key}.csv'),
            index = False,
        )

        # Save readable global Holm-adjusted p-value matrix
        global_p_mat = p_matrices["global"].rename(index = surr_model_names, columns = surr_model_names)
        global_p_mat.to_csv(
            os.path.join(target_stats_path, f'p_holm_matrix_global_{analysis_key}.csv'),
            index = True,
        )

    friedman_omnibus_df = pd.concat(all_omnibus_dfs, ignore_index = True)
    friedman_omnibus_df.to_csv(
        os.path.join(target_stats_path, 'friedman_omnibus_summary.csv'),
        index = False,
    )

    # Baseline vs surrogates on Real MCC (Holm-adjusted Wilcoxon signed-rank per scope;
    # retains DECODE-UNL as unconstrained upper-bound reference alongside the 7 competitive surrogates)
    baseline_vs_surr_mcc_df = run_baseline_vs_surrogates_wilcoxon(
        df = final_perf_df,
        metric = "mcc",
        surrogates = surr_model_order_reduced,
        model_order = model_order,
        baseline_key = "baseline",
        require_all_models_global = False,
    )
    baseline_vs_surr_mcc_df.to_csv(
        os.path.join(target_stats_path, 'wilcoxon_holm_baseline_vs_surrogates_mcc.csv'),
        index = False,
    )

    # Console summary
    omnibus_display_cols = [
        "analysis", "scope", "n_datasets", "friedman_chi2", "friedman_p",
        "iman_davenport_f", "iman_davenport_p", "kendall_w",
        "n_pairs_sig_05", "n_pairs_total",
    ]
    print('================================')
    print(f'Friedman omnibus test summary (competitive surrogate set, k={len(stat_surrogates)}):')
    print(friedman_omnibus_df[omnibus_display_cols].to_markdown(index = False, floatfmt = ".4g"))
    print('================================\n')

    for analysis_key, _, _, label in stat_analyses:
        pairwise_df = pairwise_results_by_analysis[analysis_key]
        global_p_mat = p_matrices_by_analysis[analysis_key]["global"].rename(
            index = surr_model_names, columns = surr_model_names
        )
        print('================================')
        print(f'Global Holm-adjusted Wilcoxon p-value matrix ({label}):')
        print(global_p_mat.to_markdown(floatfmt = ".3g", missingval = "—"))
        print(f'\nPairs statistically indistinguishable from noise (p_holm >= 0.05) — {label}:')
        for scope in ["global", *model_order]:
            scope_label = "Global" if scope == "global" else model_names.get(scope, scope)
            summary = format_indistinguishable_pairs(
                pairwise_df, scope = scope, surr_model_names = surr_model_names, alpha = 0.05
            )
            print(f'  {scope_label}: {summary}')
        print('================================\n')

    print('================================')
    print('Baseline vs Surrogates Holm-adjusted Wilcoxon signed-rank tests (Real MCC, global):')
    base_global = baseline_vs_surr_mcc_df.loc[baseline_vs_surr_mcc_df["scope"].eq("global")].copy()
    base_global["surrogate"] = base_global["surrogate"].map(lambda s: surr_model_names.get(s, s))
    print(
        base_global[[
            "surrogate", "n_datasets", "mean_diff", "median_diff",
            "wins_surrogate", "ties", "losses_surrogate",
            "p_raw", "p_holm", "rank_biserial_r", "significant_holm_05",
        ]].to_markdown(index = False, floatfmt = ".4g")
    )
    print('================================\n')

    # Paper-ready global Baseline vs. Surrogates MCC table (combining Wilcoxon-Holm + 95% BCa CI & IQR)
    global_ci_lookup = real_mcc_gap_ci_df.loc[
        real_mcc_gap_ci_df["scope"].eq("global_dataset_mean")
    ].set_index("surrogate")
    global_wilcoxon_lookup = baseline_vs_surr_mcc_df.loc[
        baseline_vs_surr_mcc_df["scope"].eq("global")
    ].set_index("surrogate")

    def _fmt_p_plain(p):
        return f"{p:.2e}" if p < 0.001 else f"{p:.4f}"

    def _fmt_p_latex(p):
        if p < 0.001:
            mant, exp = f"{p:.2e}".split("e")
            return rf"${mant} \times 10^{{{int(exp)}}}$"
        return f"${p:.4f}$"

    paper_rows = []
    latex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Global paired comparison of real-test MCC between each surrogate and its teacher baseline across $N=70$ datasets (per-dataset mean across retained baselines; $\Delta\mathrm{MCC} = \mathrm{MCC}_{\text{surrogate}} - \mathrm{MCC}_{\text{teacher}}$). Confidence intervals are 95\% dataset-level BCa bootstrap intervals ($B=10{,}000$). Two-sided Wilcoxon signed-rank $p$-values are Holm--Bonferroni adjusted across the eight comparisons; $r_{\mathrm{rb}}$ is the matched-pairs rank-biserial correlation.}",
        r"\label{tab:global_baseline_vs_surrogates_mcc}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Surrogate & Mean $\Delta\mathrm{MCC}$ [95\% BCa CI] & Median $\Delta\mathrm{MCC}$ [IQR] & W / T / L & $r_{\mathrm{rb}}$ & $p_{\mathrm{Holm}}$ \\",
        r"\midrule",
    ]
    for surr in surr_model_order_reduced:
        w_row = global_wilcoxon_lookup.loc[surr]
        c_row = global_ci_lookup.loc[surr]
        name = surr_model_names.get(surr, surr)
        mean_ci = f"{w_row['mean_diff']:+.3f} [{c_row['ci_low_95']:+.3f}, {c_row['ci_high_95']:+.3f}]"
        med_iqr = f"{w_row['median_diff']:+.3f} [{c_row['q25']:+.3f}, {c_row['q75']:+.3f}]"
        wtl = f"{int(w_row['wins_surrogate'])} / {int(w_row['ties'])} / {int(w_row['losses_surrogate'])}"
        paper_rows.append({
            "Surrogate": name,
            "Mean Delta MCC [95% BCa CI]": mean_ci,
            "Median Delta MCC [IQR]": med_iqr,
            "W / T / L": wtl,
            "r_rb": round(float(w_row["rank_biserial_r"]), 3),
            "p_holm": _fmt_p_plain(float(w_row["p_holm"])),
        })
        if surr == "decode":
            latex_lines.append(r"\midrule")
        latex_lines.append(
            f"{name} & ${w_row['mean_diff']:+.3f}$ $[{c_row['ci_low_95']:+.3f}, {c_row['ci_high_95']:+.3f}]$ "
            f"& ${w_row['median_diff']:+.3f}$ $[{c_row['q25']:+.3f}, {c_row['q75']:+.3f}]$ "
            f"& {wtl} & ${w_row['rank_biserial_r']:+.3f}$ & {_fmt_p_latex(float(w_row['p_holm']))} \\\\"
        )
    latex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])

    global_base_vs_surr_paper_df = pd.DataFrame(paper_rows)
    global_base_vs_surr_paper_df.to_csv(
        os.path.join(target_stats_path, 'global_baseline_vs_surrogates_mcc_paper_table.csv'),
        index = False,
    )
    with open(
        os.path.join(target_stats_path, 'global_baseline_vs_surrogates_mcc_table.tex'),
        'w', encoding = 'utf-8',
    ) as tex_file:
        tex_file.write("\n".join(latex_lines) + "\n")

    print('================================')
    print('Paper-ready Global Baseline vs. Surrogates MCC table (N=70 datasets):')
    print(global_base_vs_surr_paper_df.to_markdown(index = False))
    print('================================\n')

    # Average ranking heatmap for Real MCC (6 baselines + Global row, with Holm-Wilcoxon ties to row best)
    real_mcc_omnibus_df = friedman_omnibus_df.loc[
        friedman_omnibus_df["analysis"].eq("real_mcc")
    ]
    fig, _ = plot_average_rank_heatmap(
        omnibus_df = real_mcc_omnibus_df,
        p_matrices = p_matrices_by_analysis["real_mcc"],
        surrogate_order = stat_surrogates,
        model_order = model_order,
        surr_model_names = surr_model_names,
        model_names = model_names,
        alpha = 0.05,
        title = r"Average MCC ranking across baselines (real test set)",
        figsize = (10.5, 4.8),
    )
    fig.savefig(
        os.path.join(target_fig_path, 'real_mcc_average_ranking_heatmap.pdf'),
        bbox_inches = 'tight',
        dpi = 300,
    )

    # Side-by-side Real vs. Sobol Fidelity average-rank heatmaps (clean, no dagger/arrow marks)
    real_fid_omnibus_df = friedman_omnibus_df.loc[
        friedman_omnibus_df["analysis"].eq("real_fidelity")
    ]
    sobol_fid_omnibus_df = friedman_omnibus_df.loc[
        friedman_omnibus_df["analysis"].eq("sobol_fidelity")
    ]
    w_real_fid = float(real_fid_omnibus_df.loc[real_fid_omnibus_df["scope"].eq("global"), "kendall_w"].iloc[0])
    w_sobol_fid = float(sobol_fid_omnibus_df.loc[sobol_fid_omnibus_df["scope"].eq("global"), "kendall_w"].iloc[0])

    fig, _ = plot_side_by_side_rank_heatmaps(
        left_omnibus_df = real_fid_omnibus_df,
        right_omnibus_df = sobol_fid_omnibus_df,
        surrogate_order = stat_surrogates,
        model_order = model_order,
        left_title = rf"(a) Real test set Fidelity (Kendall's $W = {w_real_fid:.2f}$)",
        right_title = rf"(b) Expanded test set Fidelity (Kendall's $W = {w_sobol_fid:.2f}$)",
        surr_model_names = surr_model_names,
        model_names = model_names,
        figsize = (14.5, 4.9),
    )
    fig.savefig(
        os.path.join(target_fig_path, 'real_vs_sobol_fidelity_ranking_heatmap.pdf'),
        bbox_inches = 'tight',
        dpi = 300,
    )

    # Paper-ready dual-regime table: DECODE-OPT vs. every other competitive surrogate
    # on Real Fidelity and Sobol Fidelity (N=70 datasets; p_holm from all-pairs m=21 family)
    decode_opt_comparators = [s for s in stat_surrogates if s != "decode_opt"]
    decode_opt_vs_real_df = compute_reference_vs_comparators_summary(
        df = average_filtered_real_xai_metrics_df,
        metric = "fidelity",
        reference = "decode_opt",
        comparators = decode_opt_comparators,
        all_surrogates = stat_surrogates,
        model_order = model_order,
        pairwise_df = pairwise_results_by_analysis["real_fidelity"],
        scope = "global",
        scale = 100.0,
        n_resamples = 10000,
        confidence_level = 0.95,
        seed = 42,
    ).set_index("comparator")

    decode_opt_vs_sobol_df = compute_reference_vs_comparators_summary(
        df = average_filtered_sobol_xai_metrics_df,
        metric = "fidelity",
        reference = "decode_opt",
        comparators = decode_opt_comparators,
        all_surrogates = stat_surrogates,
        model_order = model_order,
        pairwise_df = pairwise_results_by_analysis["sobol_fidelity"],
        scope = "global",
        scale = 100.0,
        n_resamples = 10000,
        confidence_level = 0.95,
        seed = 42,
    ).set_index("comparator")

    fid_paper_rows = []
    fid_latex_lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Global paired fidelity comparison of DECODE-OPT against every other competitive surrogate on the empirical (real) and expanded test sets across $N=70$ datasets (per-dataset mean across retained baselines; $\Delta = \mathrm{Fidelity}_{\text{DECODE-OPT}} - \mathrm{Fidelity}_{\text{comparator}}$, reported in percentage points, pp). Confidence intervals are 95\% dataset-level BCa bootstrap intervals ($B=10{,}000$). Two-sided Wilcoxon signed-rank $p$-values are Holm--Bonferroni adjusted across all $\binom{7}{2}=21$ competitive pairs per test set; $r_{\mathrm{rb}}$ is the matched-pairs rank-biserial correlation.}",
        r"\label{tab:global_decode_opt_vs_surrogates_fidelity}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"& \multicolumn{4}{c}{Real test set Fidelity ($N=70$)} & \multicolumn{4}{c}{Expanded test set Fidelity ($N=70$)} \\",
        r"\cmidrule(lr){2-5} \cmidrule(lr){6-9}",
        r"Comparator & Mean $\Delta$ pp [95\% BCa CI] & W / T / L & $r_{\mathrm{rb}}$ & $p_{\mathrm{Holm}}$ & Mean $\Delta$ pp [95\% BCa CI] & W / T / L & $r_{\mathrm{rb}}$ & $p_{\mathrm{Holm}}$ \\",
        r"\midrule",
    ]
    for comp in decode_opt_comparators:
        r_row = decode_opt_vs_real_df.loc[comp]
        s_row = decode_opt_vs_sobol_df.loc[comp]
        name = surr_model_names.get(comp, comp)
        r_ci = f"{r_row['mean_diff']:+.2f} [{r_row['ci_low_95']:+.2f}, {r_row['ci_high_95']:+.2f}]"
        s_ci = f"{s_row['mean_diff']:+.2f} [{s_row['ci_low_95']:+.2f}, {s_row['ci_high_95']:+.2f}]"
        r_wtl = f"{int(r_row['wins_ref'])} / {int(r_row['ties'])} / {int(r_row['losses_ref'])}"
        s_wtl = f"{int(s_row['wins_ref'])} / {int(s_row['ties'])} / {int(s_row['losses_ref'])}"

        fid_paper_rows.append({
            "Comparator": name,
            "Real Mean Delta pp [95% BCa CI]": r_ci,
            "Real W/T/L": r_wtl,
            "Real r_rb": round(float(r_row["rank_biserial_r"]), 3),
            "Real p_holm": _fmt_p_plain(float(r_row["p_holm"])),
            "Expanded Mean Delta pp [95% BCa CI]": s_ci,
            "Expanded W/T/L": s_wtl,
            "Expanded r_rb": round(float(s_row["rank_biserial_r"]), 3),
            "Expanded p_holm": _fmt_p_plain(float(s_row["p_holm"])),
        })
        if comp == "decode":
            fid_latex_lines.append(r"\midrule")
        fid_latex_lines.append(
            f"{name} & ${r_row['mean_diff']:+.2f}$ $[{r_row['ci_low_95']:+.2f}, {r_row['ci_high_95']:+.2f}]$ "
            f"& {r_wtl} & ${r_row['rank_biserial_r']:+.3f}$ & {_fmt_p_latex(float(r_row['p_holm']))} "
            f"& ${s_row['mean_diff']:+.2f}$ $[{s_row['ci_low_95']:+.2f}, {s_row['ci_high_95']:+.2f}]$ "
            f"& {s_wtl} & ${s_row['rank_biserial_r']:+.3f}$ & {_fmt_p_latex(float(s_row['p_holm']))} \\\\"
        )
    fid_latex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\end{table*}",
    ])

    global_decode_opt_fid_paper_df = pd.DataFrame(fid_paper_rows)
    global_decode_opt_fid_paper_df.to_csv(
        os.path.join(target_stats_path, 'global_decode_opt_vs_surrogates_fidelity_paper_table.csv'),
        index = False,
    )
    with open(
        os.path.join(target_stats_path, 'global_decode_opt_vs_surrogates_fidelity_table.tex'),
        'w', encoding = 'utf-8',
    ) as tex_file:
        tex_file.write("\n".join(fid_latex_lines) + "\n")

    print('================================')
    print('Paper-ready Global DECODE-OPT vs. Competitive Surrogates Fidelity table (N=70 datasets):')
    print(global_decode_opt_fid_paper_df.to_markdown(index = False))
    print('================================\n')


