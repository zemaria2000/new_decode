"""
    Test that focuses on analysing the complexity of the different surrogates and on comparing them
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt 
import seaborn as sns
from decode_comparison.utils import base_bb_models, load_configs
from munch import Munch
import os
import yaml
from aux_functions import _bootstrap_mean_ci, filter_surrogate_results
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
palettes.extended_palette = [palettes.blue_palette[6], palettes.blue_palette[4], palettes.blue_palette[2] ,palettes.red_palette[6], palettes.red_palette[4], palettes.red_palette[2], palettes.green_palette[6], palettes.green_palette[4], palettes.green_palette[2], palettes.grey_palette[7], palettes.grey_palette[2], palettes.yellow_palette[6], palettes.yellow_palette[4], palettes.yellow_palette[2]]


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
    decode_opt_pruned_7 = 'DECODE-P7',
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

target_fig_path = os.path.join(configs.folders.figures, '06_complexity_test')
target_results_path = os.path.join(configs.folders.results, 'post_processing', '06_complexity_test')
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
        point_size=12, point_alpha=0.55, point_color="#333333", seed=42, palette = None, datasets_per_model = None):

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

    missing_hatches = [s for s in surrogates if s not in surr_hatches]
    if missing_hatches:
        raise ValueError(f"Missing hatches for: {missing_hatches}")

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
                ncol=min(len(methods), 8), frameon=True)

    return fig, ax

def plot_spider_chart(
    radar_df,
    surrogate_order=None,
    surr_renamed_models=None,
    palette=None,
    markers=None,
    figsize=(8, 7),
):
    values_df = radar_df.set_index("surrogate")
    metrics = values_df.columns.tolist()

    order = (
        list(surrogate_order) if surrogate_order is not None
        else values_df.index.tolist()
    )
    order = [method for method in order if method in values_df.index]

    names = surr_renamed_models or {}
    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False)
    closed_angles = np.append(angles, angles[0])

    fig, ax = plt.subplots(
        figsize=figsize,
        subplot_kw={"projection": "polar"},
    )

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    for i, method in enumerate(order):
        values = values_df.loc[method].to_numpy(dtype=float)
        closed_values = np.append(values, values[0])

        if palette is None:
            colour = colours[i % len(colours)]
        else:
            colour = palette[i % len(palette)]

        ax.plot(
            closed_angles,
            closed_values,
            color=colour,
            linewidth=1,
            marker=markers.get(method, "o") if markers else "o",
            markersize=7,
            label=names.get(method, method),
        )
        ax.fill(
            closed_angles,
            closed_values,
            color=colour,
            alpha=0.04,
        )

    ax.set_xticks(angles)
    ax.set_xticklabels(metrics, fontsize=11)
    ax.tick_params(axis="x", pad=15)

    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=9)
    ax.set_rlabel_position(15)
    ax.grid(alpha=0.3)
    ax.spines["polar"].set_alpha(0.3)

    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, -0.05),
        ncol=min(len(order), 4),
        frameon=True,
    )

    # fig.subplots_adjust(left=0.18, right=0.82, top=0.90, bottom=0.23)

    return fig, ax


def plot_complexity_pareto_frontier(
    ds_complexity_df,
    surr_model_names=None,
    markers=None,
    figsize=(14.6, 5.4),
):
    """Plot a 2-panel fidelity-complexity Pareto frontier across N=70 datasets:
      (a) Global Sobol fidelity vs. Total Nodes (log-scale x-axis)
      (b) Decision-boundary fidelity vs. Average Rule Length
    with dataset-level 95% BCa CI crosshairs and directly annotated markers.
    """
    names = surr_model_names or {}
    marker_map = markers or {}

    competitors = ['dt', 'trepan', 'bat', 'alpa', 'prelim_kde', 'prelim_unif']
    decode_frontier_core = ['decode_opt_pruned_3', 'decode_opt_pruned_5', 'decode_opt_pruned_7', 'decode_opt']
    decode_extra = ['decode', 'decode_unl']
    all_shown = [*competitors, *decode_frontier_core, *decode_extra]

    comp_colors = {
        'dt': '#1F77B4',
        'trepan': '#6BAED6',
        'bat': '#D62728',
        'alpa': '#F48A6A',
        'prelim_kde': '#2CA02C',
        'prelim_unif': '#666666',
        'decode': '#5E3C99',
        'decode_opt_pruned_3': '#C8524B',
        'decode_opt_pruned_5': '#B53832',
        'decode_opt_pruned_7': '#8C1D18',
        'decode_opt': '#111111',
        'decode_unl': '#7F7F7F',
    }

    # Precompute dataset-level means and 95% BCa CIs for each shown surrogate
    stats_map = {}
    for surr in all_shown:
        sub = ds_complexity_df.loc[ds_complexity_df["surrogate"].eq(surr)]
        if sub.empty:
            continue
        entry = {}
        for col in ['total_nodes', 'avg_rule_length', 'fidelity', 'boundary_fidelity']:
            vals = sub[col].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            mean_v = float(np.mean(vals))
            lo_v, hi_v = _bootstrap_mean_ci(vals, confidence_level=0.95, n_resamples=5000, seed=42)
            entry[col] = (mean_v, lo_v, hi_v)
        stats_map[surr] = entry

    # Hand-tuned (dx, dy) label offsets in points to guarantee zero collisions
    offsets_a = {
        'dt': (-6, -13),
        'alpa': (7, -11),
        'bat': (-6, 8),
        'trepan': (-10, 9),
        'prelim_kde': (8, -11),
        'prelim_unif': (8, 5),
        'decode_opt_pruned_3': (8, -4),
        'decode_opt_pruned_5': (8, -3),
        'decode_opt_pruned_7': (-6, 9),
        'decode': (8, -9),
        'decode_opt': (0, -14),
        'decode_unl': (-10, -14),
    }
    offsets_b = {
        'dt': (-6, -13),
        'alpa': (7, -11),
        'bat': (-6, 8),
        'trepan': (7, -11),
        'prelim_kde': (8, -11),
        'prelim_unif': (8, 5),
        'decode_opt_pruned_3': (8, -3),
        'decode_opt_pruned_5': (8, -3),
        'decode_opt_pruned_7': (-12, 9),
        'decode': (8, -8),
        'decode_opt': (7, -4),
        'decode_unl': (0, -17),
    }

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=figsize, layout="constrained")

    panel_specs = [
        (ax_a, 'total_nodes', 'fidelity', True, offsets_a,
         "Total number of nodes (log scale)", "Mean expanded fidelity",
         r"(a) Expanded fidelity vs.\ tree size ($N=70$)"),
        (ax_b, 'avg_rule_length', 'boundary_fidelity', False, offsets_b,
         "Average rule length", "Mean decision-boundary fidelity",
         r"(b) Boundary fidelity vs.\ rule length ($N=70$)"),
    ]

    for ax, x_col, y_col, use_log_x, lbl_offsets, xlabel, ylabel, title in panel_specs:
        # Draw DECODE Pareto curve (solid for depth-constrained P3->P5->P7->OPT, dashed to UNL)
        xs_core = [stats_map[s][x_col][0] for s in decode_frontier_core]
        ys_core = [stats_map[s][y_col][0] for s in decode_frontier_core]
        ax.plot(xs_core, ys_core, color="#222222", linewidth=1.8, linestyle="-", zorder=2)

        ax.plot(
            [stats_map['decode_opt'][x_col][0], stats_map['decode_unl'][x_col][0]],
            [stats_map['decode_opt'][y_col][0], stats_map['decode_unl'][y_col][0]],
            color="#666666", linewidth=1.4, linestyle="--", zorder=2,
        )

        for surr in all_shown:
            xm, xlo, xhi = stats_map[surr][x_col]
            ym, ylo, yhi = stats_map[surr][y_col]
            color = comp_colors[surr]
            is_frontier = surr in decode_frontier_core or surr == 'decode'
            is_unl = surr == 'decode_unl'

            ax.errorbar(
                xm, ym,
                xerr=[[max(0.0, xm - xlo)], [max(0.0, xhi - xm)]],
                yerr=[[max(0.0, ym - ylo)], [max(0.0, yhi - ym)]],
                fmt=marker_map.get(surr, "o"),
                color=color,
                markerfacecolor="white" if is_unl else color,
                markeredgecolor="#111111" if is_frontier else color,
                markeredgewidth=1.0 if (is_frontier or is_unl) else 0.7,
                markersize=7.2 if surr == 'decode_opt' else 6.0,
                elinewidth=1.0,
                capsize=2.0,
                alpha=0.92,
                zorder=5 if is_frontier else 4,
            )

            dx, dy = lbl_offsets.get(surr, (6, 4))
            ha = "right" if dx < -2 else ("center" if dx == 0 else "left")
            label_txt = names.get(surr, surr) + (r"$^\star$" if is_unl else "")
            weight = "bold" if surr in ('decode_opt', 'decode_opt_pruned_5', 'decode_opt_pruned_3') else "normal"
            ax.annotate(
                label_txt,
                xy=(xm, ym),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8.6,
                fontweight=weight,
                ha=ha,
                va="center",
                color="#111111" if is_frontier else "#333333",
                zorder=6,
            )

        if use_log_x:
            ax.set_xscale("log")
            ax.set_xlim(9, 6500)
            ax.set_ylim(0.75, 1.00)
        else:
            ax.set_xlim(2.2, 13.5)
            ax.set_ylim(0.53, 0.89)

        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title, fontsize=12.5, pad=10)
        ax.grid(True, which="major", linestyle="--", linewidth=0.6, alpha=0.35)
        ax.set_axisbelow(True)

    legend_handles = [
        Line2D([0], [0], color="#222222", linewidth=1.8, linestyle="-",
               label="DECODE Pareto frontier (depth-constrained)"),
        Line2D([0], [0], color="#666666", linewidth=1.4, linestyle="--", marker="h",
               markerfacecolor="white", markeredgecolor="#7F7F7F", markersize=6,
               label=r"Extension to unconstrained DECODE-UNL$^\star$"),
        Line2D([0], [0], color="#444444", linewidth=1.0,
               label=r"Crosshairs: 95\% dataset-level BCa CIs ($N=70$)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=3,
        frameon=True,
        facecolor="white",
        fontsize=9.2,
    )
    return fig, (ax_a, ax_b)


def plot_teacher_adaptive_complexity(
    full_matched_df,
    teacher_order,
    model_names=None,
    surr_model_names=None,
    markers=None,
    figsize=(14.4, 5.2),
):
    """Plot a 2-panel teacher-adaptive complexity & unconstrained-cost summary:
      (a) Per-teacher mean Total Nodes (with 95% BCa CIs) for DT, PRELIM-KDE,
          DECODE, and DECODE-OPT, showing Optuna's teacher-adaptive sizing.
      (b) Paired fidelity gain (pp, with 95% BCa CIs) of removing the depth cap
          (DECODE-UNL* - DECODE-OPT) for Global Sobol vs. Decision Boundary,
          annotated with the exact node blowup factor (UNL / OPT) per teacher.
    """
    m_names = model_names or {}
    s_names = surr_model_names or {}
    marker_map = markers or {}

    teachers = list(teacher_order)
    y_positions = np.arange(len(teachers), dtype=float)

    panel_a_surrs = ['dt', 'prelim_kde', 'decode', 'decode_opt']
    surr_colors = {
        'dt': '#1F77B4',
        'prelim_kde': '#2CA02C',
        'decode': '#5E3C99',
        'decode_opt': '#111111',
    }
    surr_offsets = {
        'dt': -0.24,
        'prelim_kde': -0.08,
        'decode': +0.08,
        'decode_opt': +0.24,
    }

    # Build formatted teacher labels including dataset count n
    y_labels = []
    for m in teachers:
        n_ds = full_matched_df.loc[
            full_matched_df['model'].eq(m) & full_matched_df['surrogate'].eq('decode_opt'),
            'dataset',
        ].nunique()
        y_labels.append(f"{m_names.get(m, m)} ({n_ds})")

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=figsize, sharey=True, layout="constrained"
    )

    # Subtle alternating row bands linking both panels visually
    for idx in range(len(teachers)):
        if idx % 2 == 1:
            for ax in (ax_a, ax_b):
                ax.axhspan(idx - 0.48, idx + 0.48, color="#F5F5F5", zorder=0)

    # ---- Panel (a): Teacher-adaptive tree size (Total Nodes + 95% BCa CIs) ----
    for surr in panel_a_surrs:
        color = surr_colors[surr]
        dy = surr_offsets[surr]
        is_opt = surr == 'decode_opt'

        for y_idx, m in enumerate(teachers):
            vals = (
                full_matched_df.loc[
                    full_matched_df['model'].eq(m) & full_matched_df['surrogate'].eq(surr),
                    'total_nodes',
                ]
                .to_numpy(dtype=float)
            )
            vals = vals[np.isfinite(vals)]
            mean_v = float(np.mean(vals))
            lo_v, hi_v = _bootstrap_mean_ci(vals, confidence_level=0.95, n_resamples=5000, seed=42)

            ax_a.errorbar(
                mean_v, y_idx + dy,
                xerr=[[max(0.0, mean_v - lo_v)], [max(0.0, hi_v - mean_v)]],
                fmt=marker_map.get(surr, "o"),
                color=color,
                markerfacecolor=color,
                markeredgecolor="#111111" if is_opt else color,
                markeredgewidth=0.9 if is_opt else 0.6,
                markersize=6.8 if is_opt else 5.6,
                elinewidth=1.4 if is_opt else 1.1,
                capsize=2.6,
                zorder=5 if is_opt else 4,
            )

            if is_opt:
                ax_a.annotate(
                    f"{mean_v:.0f}",
                    xy=(hi_v, y_idx + dy),
                    xytext=(5, 0),
                    textcoords="offset points",
                    fontsize=8.6,
                    fontweight="bold",
                    ha="left",
                    va="center",
                    color="#111111",
                    zorder=6,
                )

    ax_a.set_xlim(0, 745)
    ax_a.set_xlabel("Mean total number of nodes (95\\% BCa CI)", fontsize=11.5)
    ax_a.set_title("(a) Teacher-adaptive tree size (depth-constrained)", fontsize=12.0, pad=10)
    ax_a.grid(axis="x", linestyle="--", linewidth=0.6, alpha=0.35)
    ax_a.set_axisbelow(True)

    handles_a = [
        Line2D(
            [0], [0],
            color=surr_colors[s],
            marker=marker_map.get(s, "o"),
            markersize=6.2 if s == 'decode_opt' else 5.5,
            linewidth=1.3,
            label=s_names.get(s, s),
        )
        for s in panel_a_surrs
    ]
    ax_a.legend(
        handles=handles_a,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=4,
        frameon=True,
        facecolor="white",
        fontsize=9.2,
    )

    # ---- Panel (b): Unconstrained cost (DECODE-UNL* - DECODE-OPT) ----
    bar_h = 0.28
    sobol_color = "#2B6CB0"
    bnd_color = "#C53030"

    max_ci_hi = 0.0
    row_annotations = []
    for y_idx, m in enumerate(teachers):
        sub_m = full_matched_df.loc[
            full_matched_df['model'].eq(m) & full_matched_df['surrogate'].isin(['decode_opt', 'decode_unl'])
        ]
        piv_nodes = sub_m.pivot(index='dataset', columns='surrogate', values='total_nodes').dropna()
        piv_sobol = sub_m.pivot(index='dataset', columns='surrogate', values='fidelity').dropna()
        piv_bnd = sub_m.pivot(index='dataset', columns='surrogate', values='boundary_fidelity').dropna()

        ratio_nodes = float(piv_nodes['decode_unl'].mean() / piv_nodes['decode_opt'].mean())
        unl_nodes_k = float(piv_nodes['decode_unl'].mean()) / 1000.0

        d_sobol = 100.0 * (piv_sobol['decode_unl'] - piv_sobol['decode_opt']).to_numpy(dtype=float)
        d_bnd = 100.0 * (piv_bnd['decode_unl'] - piv_bnd['decode_opt']).to_numpy(dtype=float)

        s_mean = float(np.mean(d_sobol))
        s_lo, s_hi = _bootstrap_mean_ci(d_sobol, confidence_level=0.95, n_resamples=5000, seed=42)
        b_mean = float(np.mean(d_bnd))
        b_lo, b_hi = _bootstrap_mean_ci(d_bnd, confidence_level=0.95, n_resamples=5000, seed=42)
        max_ci_hi = max(max_ci_hi, b_hi)

        # Sobol gain bar (upper sub-row)
        ax_b.barh(
            y_idx - 0.16, s_mean, height=bar_h,
            color=sobol_color, edgecolor="#1A365D", linewidth=0.7, alpha=0.88, zorder=3,
        )
        ax_b.errorbar(
            s_mean, y_idx - 0.16,
            xerr=[[max(0.0, s_mean - s_lo)], [max(0.0, s_hi - s_mean)]],
            fmt="none", ecolor="#1A365D", elinewidth=1.2, capsize=2.4, zorder=4,
        )
        ax_b.annotate(
            f"+{s_mean:.2f}",
            xy=(s_hi, y_idx - 0.16),
            xytext=(4, 0),
            textcoords="offset points",
            fontsize=8.2,
            ha="left",
            va="center",
            color="#1A365D",
            zorder=5,
        )

        # Boundary gain bar (lower sub-row)
        ax_b.barh(
            y_idx + 0.16, b_mean, height=bar_h,
            color=bnd_color, edgecolor="#742A2A", linewidth=0.7, alpha=0.85, hatch="///", zorder=3,
        )
        ax_b.errorbar(
            b_mean, y_idx + 0.16,
            xerr=[[max(0.0, b_mean - b_lo)], [max(0.0, b_hi - b_mean)]],
            fmt="none", ecolor="#742A2A", elinewidth=1.2, capsize=2.4, zorder=4,
        )
        ax_b.annotate(
            f"+{b_mean:.2f}",
            xy=(b_hi, y_idx + 0.16),
            xytext=(4, 0),
            textcoords="offset points",
            fontsize=8.2,
            ha="left",
            va="center",
            color="#742A2A",
            zorder=5,
        )

        row_annotations.append((y_idx, ratio_nodes, unl_nodes_k))

    # Place clean right-hand node blowup badges aligned in a vertical column
    badge_x = max(13.2, max_ci_hi + 2.4)
    ax_b.axvline(badge_x - 0.55, color="#CCCCCC", linestyle=":", linewidth=0.9, zorder=2)
    for y_idx, ratio_nodes, unl_nodes_k in row_annotations:
        ax_b.text(
            badge_x, y_idx,
            rf"$\mathbf{{{ratio_nodes:.1f}\times}}$" + f" ({unl_nodes_k:.1f}k)",
            fontsize=8.8,
            ha="left",
            va="center",
            color="#222222",
            zorder=6,
        )
    ax_b.text(
        badge_x, -0.58,
        r"\textbf{Node cost}",
        fontsize=8.6,
        ha="left",
        va="bottom",
        color="#333333",
        zorder=6,
    )

    ax_b.set_xlim(0, badge_x + 3.6)
    ax_b.set_xticks([0, 2, 4, 6, 8, 10, 12])
    ax_b.set_xlabel(r"Paired fidelity gain: DECODE-UNL$^\star$ $-$ DECODE-OPT (pp)", fontsize=11.5)
    ax_b.set_title(r"(b) Cost of removing depth cap (UNL$^\star$ vs.\ OPT)", fontsize=12.0, pad=10)
    ax_b.grid(axis="x", linestyle="--", linewidth=0.6, alpha=0.35)
    ax_b.set_axisbelow(True)

    handles_b = [
        Patch(facecolor=sobol_color, edgecolor="#1A365D", linewidth=0.7, alpha=0.88, label="Expanded-set gain (pp)"),
        Patch(facecolor=bnd_color, edgecolor="#742A2A", linewidth=0.7, alpha=0.85, hatch="///", label="Decision-boundary gain (pp)"),
    ]
    ax_b.legend(
        handles=handles_b,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=2,
        frameon=True,
        facecolor="white",
        fontsize=9.2,
    )

    # Set shared y-axis labels AFTER both panels are drawn (top = simplest, bottom = most complex)
    ax_a.set_yticks(y_positions)
    ax_a.set_yticklabels(y_labels, fontsize=11.0)
    ax_a.set_ylim(len(teachers) - 0.55, -0.78)
    ax_b.tick_params(axis="y", left=False)

    return fig, (ax_a, ax_b)

if __name__ == '__main__':

    #######################################################
    ##################### LOAD RESULTS ####################
    #######################################################

    complexity_df = pd.DataFrame()
    base_results_path = os.path.join(configs.folders.results, 'comparative_testing')

    for seed in SEEDS:
        df_aux = pd.read_csv(os.path.join(base_results_path, f'seed_{seed}', 'complexity_metrics.csv'))
        df_aux['seed'] = seed
        complexity_df = pd.concat([complexity_df, df_aux], ignore_index=True)

    # Filtering the dataframe
    filtered_df, retained_keys, retained_seeds = filter_surrogate_results(
        results_df = complexity_df,
        counters_base_path = base_results_path,
        seeds = SEEDS,
        selected_surrogates = surr_model_order,
        required_metrics = ['n_internal_nodes', 'n_leaves', 'total_nodes', 'max_depth', 'avg_rule_length', 'total_length', 'total_oracle_queries'],
        require_all_seeds = False
    )

    datasets_per_model = {baseline: len(group.dataset.unique()) for baseline, group in filtered_df.groupby("model")}
    for baseline, group in filtered_df.groupby('model'):
        print(f"{baseline}: Number of available datasets for comparison: {len(group.dataset.unique())}")

    # Averaging across seeds
    averaged_df = filtered_df.groupby(['model', 'dataset', 'surrogate']).agg({
        'n_internal_nodes': 'mean',
        'n_leaves': 'mean',
        'total_nodes': 'mean',
        'max_depth': 'mean',
        'avg_rule_length': 'mean',
        'total_length': 'mean',
        'total_oracle_queries': 'mean'
    }).reset_index()
    averaged_df.to_csv(os.path.join(target_results_path, 'averaged_complexity_metrics.csv'), index = False)
    retained_keys.to_csv(os.path.join(target_results_path, 'retained_keys_complexity.csv'), index = False)
    retained_seeds.to_csv(os.path.join(target_results_path, 'retained_seeds_complexity.csv'), index = False)


    #################################################################################
    ######################## BOXPLOT METRIC DISTRIBUTIONS ###########################
    #################################################################################

    # Restore TREPAN (depth-capped via SafeTrepan, max_depth=7) and include PRELIM-UNIF;
    # keep DECODE-UNL out of grouped boxplots because its ~3,800 nodes distort the y-scale.
    target_surr_models_complexity = ['dt', 'trepan', 'bat', 'alpa', 'prelim_kde', 'prelim_unif', 'decode', 'decode_opt']
    metric_dict = dict(
        n_internal_nodes = 'Number of Internal Nodes',
        n_leaves = 'Number of Leaves',
        total_nodes = 'Total Number of Nodes',
        max_depth = 'Maximum Depth',
        avg_rule_length = 'Average Rule Length',
        total_length = 'Total Tree Samples',
        total_oracle_queries = 'Total Oracle Queries'
    )

    for metric in ['n_internal_nodes', 'n_leaves', 'total_nodes', 'max_depth', 'avg_rule_length', 'total_length', 'total_oracle_queries']:
        fig, ax = plot_grouped_surrogate_boxplots(
            averaged_df, metric=metric,
            model_order = model_order,
            surr_model_order = target_surr_models_complexity,
            surr_hatches = hatch_dict,
            model_names = model_names,
            surr_model_names = surr_model_names,
            surrogate_col = "surrogate",
            baseline_key = None,
            ylabel = metric_dict.get(metric, metric),
            seed = 42,
            hatch_linewidth = 0.2,
            linewidth = 0.6,
            palette = palettes.custom_palette,
            point_alpha = 0.35,
            figsize = (14, 5),
            datasets_per_model = datasets_per_model
        )
        fig.savefig(os.path.join(target_fig_path, f'complexity_{metric}_boxplot.pdf'), bbox_inches = 'tight', dpi = 300)


    #################################################################################
    ######################## COMPLEXITY VS. SOBOL FIDELITY ##########################
    #################################################################################

    ##### 3.1. PREPARING THE DATAFRAMES #####

    sobol_xai_metrics_df = pd.DataFrame()
    for seed in SEEDS:
        sobol_xai_metrics_df_aux = pd.read_csv(os.path.join(base_results_path, f'seed_{seed}', 'sobol_xai_metrics.csv'))
        sobol_xai_metrics_df_aux['seed'] = seed
        sobol_xai_metrics_df_aux.rename(columns = {'jaccard': 'jaccard_global'}, inplace = True)  # To match those from the boundary test
        sobol_xai_metrics_df_aux = sobol_xai_metrics_df_aux.drop(columns = ['correctness'])
        sobol_xai_metrics_df = pd.concat([sobol_xai_metrics_df, sobol_xai_metrics_df_aux], ignore_index=True)

    # Filtering the dataframe
    filtered_sobol_df, _, _ = filter_surrogate_results(
            results_df = sobol_xai_metrics_df,
            counters_base_path = base_results_path,
            seeds = SEEDS,
            selected_surrogates = surr_model_order,
            required_metrics = ['fidelity', 'jaccard_global', 'kappa'],
            require_all_seeds = False,
        )

    # Load boundary fidelity alongside Sobol fidelity so complexity trade-offs cover both regimes
    boundary_xai_metrics_df = pd.DataFrame()
    for seed in SEEDS:
        bnd_aux = pd.read_csv(os.path.join(base_results_path, f'seed_{seed}', 'neighbour_fid_metrics.csv'))
        bnd_aux['seed'] = seed
        boundary_xai_metrics_df = pd.concat([boundary_xai_metrics_df, bnd_aux], ignore_index=True)

    filtered_boundary_df, _, _ = filter_surrogate_results(
        results_df = boundary_xai_metrics_df,
        counters_base_path = base_results_path,
        seeds = SEEDS,
        selected_surrogates = surr_model_order,
        required_metrics = ['fidelity', 'jaccard_global', 'kappa'],
        require_all_seeds = False,
    )

    # Ensuring we have the exact same combinations of dataset-model-surrogate-seed in all three dataframes
    keys = ["dataset", "model", "surrogate", "seed"]
    common_keys = (
        filtered_df[keys].drop_duplicates()
        .merge(
            filtered_sobol_df[keys].drop_duplicates(),
            on=keys,
            how="inner",
            validate="one_to_one",
        )
        .merge(
            filtered_boundary_df[keys].drop_duplicates(),
            on=keys,
            how="inner",
            validate="one_to_one",
        )
    )
    # storing these
    common_keys.to_csv(os.path.join(target_results_path, 'common_keys_complexity_sobol.csv'), index = False)

    complexity_matched = filtered_df.merge(
        common_keys, on=keys, validate="many_to_one"
    )
    sobol_matched = filtered_sobol_df.merge(
        common_keys, on=keys, validate="many_to_one"
    )
    boundary_matched = filtered_boundary_df.merge(
        common_keys, on=keys, validate="many_to_one"
    )
    averaged_complexity_matched = complexity_matched.groupby(['model', 'dataset', 'surrogate']).agg({
        'n_internal_nodes': 'mean',
        'n_leaves': 'mean',
        'total_nodes': 'mean',
        'max_depth': 'mean',
        'avg_rule_length': 'mean',
        'total_length': 'mean',
        'total_oracle_queries': 'mean'
    }).reset_index()
    averaged_sobol_matched = sobol_matched.groupby(['model', 'dataset', 'surrogate']).agg({
        'fidelity': 'mean',
        'jaccard_global': 'mean',
        'kappa': 'mean'
    }).reset_index()
    averaged_boundary_matched = boundary_matched.groupby(['model', 'dataset', 'surrogate']).agg(
        boundary_fidelity=('fidelity', 'mean'),
        boundary_kappa=('kappa', 'mean'),
        boundary_jaccard=('jaccard_global', 'mean'),
    ).reset_index()
    # Storing these results for future usage
    averaged_complexity_matched.to_csv(os.path.join(target_results_path, 'averaged_complexity_metrics_matched.csv'), index = False)
    averaged_sobol_matched.to_csv(os.path.join(target_results_path, 'averaged_sobol_metrics_matched.csv'), index = False)

    ##### 3.1b. CONSOLIDATED COMPLEXITY & INTERPRETABILITY TABLE (N=70, CSV + LaTeX) #####

    full_matched_df = (
        averaged_complexity_matched
        .merge(averaged_sobol_matched, on=['model', 'dataset', 'surrogate'], how='inner', validate='one_to_one')
        .merge(averaged_boundary_matched, on=['model', 'dataset', 'surrogate'], how='inner', validate='one_to_one')
    )
    ds_complexity_df = (
        full_matched_df
        .groupby(['dataset', 'surrogate'], as_index=False)
        [['total_nodes', 'n_leaves', 'max_depth', 'avg_rule_length', 'total_oracle_queries',
          'fidelity', 'kappa', 'jaccard_global', 'boundary_fidelity', 'boundary_kappa']]
        .mean()
    )

    complexity_table_order = [
        'dt', 'trepan', 'bat', 'alpa',
        'prelim_kde', 'prelim_unif', 'prelim_smote', 'prelim_gmm',
        'decode', 'decode_opt',
        'decode_opt_pruned_3', 'decode_opt_pruned_5', 'decode_opt_pruned_7', 'decode_unl',
    ]

    comp_table_rows = []
    comp_tex_lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Tree complexity and explainability summary across $N=70$ datasets (per-dataset mean across retained baselines). Nodes are reported as Mean / Median to capture right-skewness; oracle queries are reported in thousands (k). $^\star$denotes the unconstrained reference (DECODE-UNL, $\text{max\_depth}=25$).}",
        r"\label{tab:tree_complexity_summary}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Surrogate & Nodes (Mean / Med) & Leaves & Max Depth & Avg.\ Rule Len. & Queries (k) & Exp.\ Fid. & Bnd.\ Fid. \\",
        r"\midrule",
    ]
    for surr in complexity_table_order:
        if surr in ('decode', 'decode_opt_pruned_3'):
            comp_tex_lines.append(r"\midrule")
        sub = ds_complexity_df.loc[ds_complexity_df['surrogate'].eq(surr)]
        name = surr_model_names[surr]
        tex_name = name + (r"$^\star$" if surr == 'decode_unl' else "")
        n_mean = float(sub['total_nodes'].mean())
        n_med = float(sub['total_nodes'].median())
        leaves = float(sub['n_leaves'].mean())
        depth = float(sub['max_depth'].mean())
        rule_len = float(sub['avg_rule_length'].mean())
        q_k = float(sub['total_oracle_queries'].mean()) / 1000.0
        s_fid = float(sub['fidelity'].mean())
        b_fid = float(sub['boundary_fidelity'].mean())

        comp_table_rows.append({
            'Surrogate': name,
            'Nodes Mean': round(n_mean, 1),
            'Nodes Median': round(n_med, 1),
            'Leaves': round(leaves, 1),
            'Max Depth': round(depth, 2),
            'Avg Rule Length': round(rule_len, 2),
            'Oracle Queries (k)': round(q_k, 1),
            'Expanded Fidelity': round(s_fid, 3),
            'Boundary Fidelity': round(b_fid, 3),
        })
        comp_tex_lines.append(
            f"{tex_name} & ${n_mean:.1f}$ / ${n_med:.1f}$ & ${leaves:.1f}$ & ${depth:.2f}$ "
            f"& ${rule_len:.2f}$ & ${q_k:.1f}$ & ${s_fid:.3f}$ & ${b_fid:.3f}$ \\\\"
        )
    comp_tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ])

    complexity_summary_table_df = pd.DataFrame(comp_table_rows)
    complexity_summary_table_df.to_csv(
        os.path.join(target_results_path, 'complexity_summary_table.csv'),
        index=False,
    )
    with open(
        os.path.join(target_results_path, 'complexity_summary_table.tex'),
        'w', encoding='utf-8',
    ) as tex_file:
        tex_file.write("\n".join(comp_tex_lines) + "\n")

    print('================================')
    print('Consolidated Tree Complexity & Explainability Table (N=70 datasets):')
    print(complexity_summary_table_df.to_markdown(index=False))
    print('================================\n')

    ##### 3.1c. HERO 2-PANEL PARETO FRONTIER FIGURE #####

    fig, _ = plot_complexity_pareto_frontier(
        ds_complexity_df=ds_complexity_df,
        surr_model_names=surr_model_names,
        markers=marker_dict,
        figsize=(14.6, 5.4),
    )
    fig.savefig(
        os.path.join(target_fig_path, 'complexity_pareto_frontier.pdf'),
        bbox_inches='tight',
        dpi=300,
    )

    ##### 3.1d. TEACHER-ADAPTIVE COMPLEXITY & UNCONSTRAINED COST (TABLE + FIGURE) #####

    # Sort teachers from smallest to largest DECODE-OPT mean total_nodes
    teacher_opt_means = (
        full_matched_df.loc[full_matched_df['surrogate'].eq('decode_opt')]
        .groupby('model')['total_nodes']
        .mean()
    )
    teacher_order_adaptive = [
        m for m in teacher_opt_means.sort_values().index.tolist() if m in model_order
    ]

    adaptive_rows = []
    adaptive_tex_lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Per-teacher tree complexity reported as Mean Nodes (Mean Max Depth) for DECODE, DECODE-OPT, and unconstrained DECODE-UNL$^\star$ ($\text{max\_depth}=25$), together with the size blowup ratio (UNL$^\star$/OPT) and paired expanded-set and decision-boundary fidelity gains from removing the depth cap. The Average row aggregates independent dataset-level means ($N=70$) for consistency with Table~\ref{tab:tree_complexity_summary}.}",
        r"\label{tab:teacher_adaptive_complexity}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Teacher ($n$) & DECODE & DECODE-OPT & DECODE-UNL$^\star$ & Size Ratio & $\Delta$ Exp. & $\Delta$ Bnd. \\",
        r" & Nodes (Depth) & Nodes (Depth) & Nodes (Depth) & (UNL$^\star$/OPT) & (pp) & (pp) \\",
        r"\midrule",
    ]

    for m in teacher_order_adaptive:
        sub_m = full_matched_df.loc[full_matched_df['model'].eq(m)]
        piv_nodes = sub_m.pivot(index='dataset', columns='surrogate', values='total_nodes').dropna(
            subset=['decode', 'decode_opt', 'decode_unl']
        )
        piv_depth = sub_m.pivot(index='dataset', columns='surrogate', values='max_depth').dropna(
            subset=['decode', 'decode_opt', 'decode_unl']
        )
        piv_sobol = sub_m.pivot(index='dataset', columns='surrogate', values='fidelity').dropna(
            subset=['decode_opt', 'decode_unl']
        )
        piv_bnd = sub_m.pivot(index='dataset', columns='surrogate', values='boundary_fidelity').dropna(
            subset=['decode_opt', 'decode_unl']
        )

        n_ds = len(piv_nodes)
        dec_nodes = float(piv_nodes['decode'].mean())
        dec_depth = float(piv_depth['decode'].mean())
        opt_nodes_arr = piv_nodes['decode_opt'].to_numpy(dtype=float)
        opt_nodes = float(np.mean(opt_nodes_arr))
        opt_lo, opt_hi = _bootstrap_mean_ci(opt_nodes_arr, confidence_level=0.95, n_resamples=10000, seed=42)
        opt_depth = float(piv_depth['decode_opt'].mean())
        unl_nodes = float(piv_nodes['decode_unl'].mean())
        unl_depth = float(piv_depth['decode_unl'].mean())
        size_ratio = unl_nodes / opt_nodes

        d_sobol_arr = 100.0 * (piv_sobol['decode_unl'] - piv_sobol['decode_opt']).to_numpy(dtype=float)
        d_sobol = float(np.mean(d_sobol_arr))
        ds_lo, ds_hi = _bootstrap_mean_ci(d_sobol_arr, confidence_level=0.95, n_resamples=10000, seed=42)

        d_bnd_arr = 100.0 * (piv_bnd['decode_unl'] - piv_bnd['decode_opt']).to_numpy(dtype=float)
        d_bnd = float(np.mean(d_bnd_arr))
        db_lo, db_hi = _bootstrap_mean_ci(d_bnd_arr, confidence_level=0.95, n_resamples=10000, seed=42)

        t_label = f"{model_names[m]} ({n_ds})"
        adaptive_rows.append({
            'Teacher': t_label,
            'DECODE Nodes (Depth)': f"{dec_nodes:.1f} ({dec_depth:.2f})",
            'DECODE-OPT Nodes (Depth)': f"{opt_nodes:.1f} ({opt_depth:.2f})",
            'DECODE-UNL Nodes (Depth)': f"{unl_nodes:,.1f} ({unl_depth:.2f})",
            'Size Ratio (UNL/OPT)': f"{size_ratio:.1f}x",
            'Delta Expanded (pp)': f"{d_sobol:+.2f}",
            'Delta Boundary (pp)': f"{d_bnd:+.2f}",
            'DECODE-OPT Nodes 95% CI': f"[{opt_lo:.1f}, {opt_hi:.1f}]",
            'Delta Expanded 95% CI': f"[{ds_lo:+.2f}, {ds_hi:+.2f}]",
            'Delta Boundary 95% CI': f"[{db_lo:+.2f}, {db_hi:+.2f}]",
        })
        unl_nodes_tex = f"{unl_nodes:,.1f}".replace(",", "{,}")
        adaptive_tex_lines.append(
            f"{t_label} & ${dec_nodes:.1f}$ (${dec_depth:.2f}$) "
            f"& ${opt_nodes:.1f}$ (${opt_depth:.2f}$) "
            f"& ${unl_nodes_tex}$ (${unl_depth:.2f}$) "
            f"& ${size_ratio:.1f}\\times$ & ${d_sobol:+.2f}$ & ${d_bnd:+.2f}$ \\\\"
        )

    # Dataset-level Average row (N=70)
    ds_piv_nodes = ds_complexity_df.pivot(index='dataset', columns='surrogate', values='total_nodes').dropna(
        subset=['decode', 'decode_opt', 'decode_unl']
    )
    ds_piv_depth = ds_complexity_df.pivot(index='dataset', columns='surrogate', values='max_depth').dropna(
        subset=['decode', 'decode_opt', 'decode_unl']
    )
    ds_piv_sobol = ds_complexity_df.pivot(index='dataset', columns='surrogate', values='fidelity').dropna(
        subset=['decode_opt', 'decode_unl']
    )
    ds_piv_bnd = ds_complexity_df.pivot(index='dataset', columns='surrogate', values='boundary_fidelity').dropna(
        subset=['decode_opt', 'decode_unl']
    )

    avg_n = len(ds_piv_nodes)
    avg_dec = float(ds_piv_nodes['decode'].mean())
    avg_dec_depth = float(ds_piv_depth['decode'].mean())
    avg_opt_arr = ds_piv_nodes['decode_opt'].to_numpy(dtype=float)
    avg_opt = float(np.mean(avg_opt_arr))
    avg_opt_lo, avg_opt_hi = _bootstrap_mean_ci(avg_opt_arr, confidence_level=0.95, n_resamples=10000, seed=42)
    avg_opt_depth = float(ds_piv_depth['decode_opt'].mean())
    avg_unl = float(ds_piv_nodes['decode_unl'].mean())
    avg_unl_depth = float(ds_piv_depth['decode_unl'].mean())
    avg_ratio = avg_unl / avg_opt

    avg_ds_arr = 100.0 * (ds_piv_sobol['decode_unl'] - ds_piv_sobol['decode_opt']).to_numpy(dtype=float)
    avg_ds = float(np.mean(avg_ds_arr))
    avg_ds_lo, avg_ds_hi = _bootstrap_mean_ci(avg_ds_arr, confidence_level=0.95, n_resamples=10000, seed=42)

    avg_db_arr = 100.0 * (ds_piv_bnd['decode_unl'] - ds_piv_bnd['decode_opt']).to_numpy(dtype=float)
    avg_db = float(np.mean(avg_db_arr))
    avg_db_lo, avg_db_hi = _bootstrap_mean_ci(avg_db_arr, confidence_level=0.95, n_resamples=10000, seed=42)

    adaptive_rows.append({
        'Teacher': f"Average ({avg_n})",
        'DECODE Nodes (Depth)': f"{avg_dec:.1f} ({avg_dec_depth:.2f})",
        'DECODE-OPT Nodes (Depth)': f"{avg_opt:.1f} ({avg_opt_depth:.2f})",
        'DECODE-UNL Nodes (Depth)': f"{avg_unl:,.1f} ({avg_unl_depth:.2f})",
        'Size Ratio (UNL/OPT)': f"{avg_ratio:.1f}x",
        'Delta Expanded (pp)': f"{avg_ds:+.2f}",
        'Delta Boundary (pp)': f"{avg_db:+.2f}",
        'DECODE-OPT Nodes 95% CI': f"[{avg_opt_lo:.1f}, {avg_opt_hi:.1f}]",
        'Delta Expanded 95% CI': f"[{avg_ds_lo:+.2f}, {avg_ds_hi:+.2f}]",
        'Delta Boundary 95% CI': f"[{avg_db_lo:+.2f}, {avg_db_hi:+.2f}]",
    })
    avg_unl_tex = f"{avg_unl:,.1f}".replace(",", "{,}")
    adaptive_tex_lines.extend([
        r"\midrule",
        (
            f"\\textbf{{Average ({avg_n})}} "
            f"& $\\mathbf{{{avg_dec:.1f}}}$ ($\\mathbf{{{avg_dec_depth:.2f}}}$) "
            f"& $\\mathbf{{{avg_opt:.1f}}}$ ($\\mathbf{{{avg_opt_depth:.2f}}}$) "
            f"& $\\mathbf{{{avg_unl_tex}}}$ ($\\mathbf{{{avg_unl_depth:.2f}}}$) "
            f"& $\\mathbf{{{avg_ratio:.1f}\\times}}$ & $\\mathbf{{{avg_ds:+.2f}}}$ "
            f"& $\\mathbf{{{avg_db:+.2f}}}$ \\\\"
        ),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ])

    teacher_adaptive_df = pd.DataFrame(adaptive_rows)
    teacher_adaptive_df.to_csv(
        os.path.join(target_results_path, 'teacher_adaptive_complexity_table.csv'),
        index=False,
    )
    with open(
        os.path.join(target_results_path, 'teacher_adaptive_complexity_table.tex'),
        'w', encoding='utf-8',
    ) as tex_file:
        tex_file.write("\n".join(adaptive_tex_lines) + "\n")

    print('================================')
    print('Teacher-Adaptive Complexity & Unconstrained Cost Table:')
    print(teacher_adaptive_df.to_markdown(index=False))
    print('================================\n')

    fig, _ = plot_teacher_adaptive_complexity(
        full_matched_df=full_matched_df,
        teacher_order=teacher_order_adaptive,
        model_names=model_names,
        surr_model_names=surr_model_names,
        markers=marker_dict,
        figsize=(14.4, 5.2),
    )
    fig.savefig(
        os.path.join(target_fig_path, 'teacher_adaptive_complexity.pdf'),
        bbox_inches='tight',
        dpi=300,
    )


    ##### 3.2. SCATTER PLOTS #####

    # Combining some important metrics into a single dataframe for plotting
    combined_df_comp = averaged_complexity_matched.copy()
    # averaging across datasets
    combined_df_comp = combined_df_comp.groupby(['model', 'surrogate']).agg({
        'n_internal_nodes': 'mean',
        'n_leaves': 'mean',
        'total_nodes': 'mean',
        'max_depth': 'mean',
        'avg_rule_length': 'mean',
        'total_length': 'mean',
        'total_oracle_queries': 'mean'
        }).reset_index()
    # Doing the same for the fidelity metrics
    combined_df_sobol = averaged_sobol_matched.copy()
    combined_df_sobol = combined_df_sobol.groupby(['model', 'surrogate']).agg({
        'fidelity': 'mean',
        'jaccard_global': 'mean',
        'kappa': 'mean'
        }).reset_index()
    scatter_df_sobol = pd.merge(combined_df_comp, combined_df_sobol, on=['model', 'surrogate'], how='inner')

    new_surr_model_order = [s for s in surr_model_order if s != 'decode_unl']  # Restoring TREPAN (capped at depth 7); excluding decode_unl
    for var in ['n_internal_nodes', 'n_leaves', 'total_nodes', 'avg_rule_length', 'total_length', 'total_oracle_queries']:
        fig, ax = plt.subplots(figsize = (10, 5))
        for i, surr_model_name in enumerate(new_surr_model_order):
            aux_df = scatter_df_sobol[scatter_df_sobol['surrogate'] == surr_model_name]
            for j, (_, row) in enumerate(aux_df.iterrows()):
                ax.scatter(row[var], row['fidelity'], color=palettes.extended_palette[i%len(palettes.extended_palette)], marker = marker_dict[surr_model_name], label = surr_model_names.get(surr_model_name, surr_model_name) if j == 0 else "")
            ax.set_xlabel(metric_dict.get(var, var))
            ax.set_ylabel('Fidelity')
        legend_entries = {}
        handles, labels = ax.get_legend_handles_labels()
        for handle, label in zip(handles, labels):
            legend_entries.setdefault(label, handle)
        fig.legend(
            handles=list(legend_entries.values()),
            labels=list(legend_entries),
            loc="lower center",
            bbox_to_anchor=(0.5, -0.1),
            ncol=min(len(legend_entries), 6),
            frameon=True,
            fontsize = 8
        )
        fig.savefig(os.path.join(target_fig_path, f'complexity_{var}_vs_fidelity_scatter.pdf'), bbox_inches = 'tight', dpi = 300)

    ##### 3.3. SPIDER CHART GRAPHS #####

    # Preparing data for the spider chart (keeping spider chart & restoring TREPAN)
    target_surr_models_spider = ['dt', 'trepan', 'bat', 'alpa', 'prelim_kde', 'decode_opt_pruned_3', 'decode_opt_pruned_5', 'decode_opt_pruned_7', 'decode_opt']

    keys = ["dataset", "model", "surrogate"]
    xai_cols = ["fidelity", "jaccard_global"]
    complexity_cols = ["avg_rule_length", "total_nodes", "max_depth"]
    metrics = xai_cols + complexity_cols
    spider_chart_aux_df = averaged_sobol_matched[averaged_sobol_matched['surrogate'].isin(target_surr_models_spider)]
    # Align metrics for the same fitted trees.
    paired = (
        spider_chart_aux_df[keys + xai_cols]
        .merge(
            averaged_complexity_matched[keys + complexity_cols],
            on=keys,
            how="inner",
            validate="one_to_one",
        )
        .replace([np.inf, -np.inf], np.nan)
        .dropna(subset=metrics)
    )
    paired = paired.loc[paired["surrogate"].ne("decode_unl")]
    # Average across classifiers within each dataset, then across datasets.
    # Each dataset receives equal weight.
    averages = (
        paired.groupby(["dataset", "surrogate"])[metrics].mean()
        .groupby("surrogate").mean()
    )
    normalised = averages.copy()
    # Higher values indicate lower complexity.
    for metric in complexity_cols:
        minimum = averages[metric].min()
        maximum = averages[metric].max()

        normalised[metric] = (
            1 - (averages[metric] - minimum) / (maximum - minimum)
            if maximum > minimum
            else 1.0
        )
    labels = {
        "fidelity": "Expanded fidelity",
        "jaccard_global": "Global Jaccard",
        "avg_rule_length": "Rule-length simplicity",
        "total_nodes": "Node-count simplicity",
        "max_depth": "Depth simplicity",
        "total_oracle_queries": "Oracle-query simplicity",
    }

    radar_df = normalised.rename(columns=labels).reset_index()
    raw_summary = averages.reset_index()
    raw_summary.to_csv(os.path.join(target_results_path, 'spider_chart_raw_summary.csv'), index = False)

    fig, ax = plot_spider_chart(
        radar_df,
        surrogate_order=target_surr_models_spider,
        surr_renamed_models=surr_model_names,
        palette=palettes.extended_palette[:len(target_surr_models_spider)],
        markers=marker_dict,
    )
    fig.savefig(os.path.join(target_fig_path, f'complexity_spider_chart.pdf'), bbox_inches = 'tight', dpi = 300)


    #########################################################################
    ######################## PRUNED TREES ANALYSIS ##########################
    #########################################################################

    # NOTE: by chatgpt

    parent_method = "decode_opt"

    pruned_methods = [
        "decode_opt_pruned_3",
        "decode_opt_pruned_5",
        # Add depth 7 here only after including it in the earlier filtering.
        "decode_opt_pruned_7",
    ]

    methods = [parent_method, *pruned_methods]
    case_keys = ["dataset", "model", "seed"]
    tree_keys = case_keys + ["surrogate"]

    # Match complexity, Sobol fidelity, and boundary fidelity for the same fitted trees.
    pruning_data = (
        complexity_matched.loc[
            complexity_matched["surrogate"].isin(methods),
            tree_keys + ["total_nodes"],
        ]
        .merge(
            sobol_matched.loc[
                sobol_matched["surrogate"].isin(methods),
                tree_keys + ["fidelity"],
            ],
            on=tree_keys,
            how="inner",
            validate="one_to_one",
        )
        .merge(
            boundary_matched.loc[
                boundary_matched["surrogate"].isin(methods),
                tree_keys + ["fidelity"],
            ].rename(columns={"fidelity": "boundary_fidelity"}),
            on=tree_keys,
            how="inner",
            validate="one_to_one",
        )
    )

    # Require valid values and a positive node count.
    numeric_cols = ["total_nodes", "fidelity", "boundary_fidelity"]
    pruning_data[numeric_cols] = pruning_data[numeric_cols].apply(
        pd.to_numeric, errors="coerce"
    )

    valid = (
        np.isfinite(pruning_data[numeric_cols].to_numpy(dtype=float)).all(axis=1)
        & pruning_data["total_nodes"].ge(1)
        & pruning_data["fidelity"].between(0, 1)
        & pruning_data["boundary_fidelity"].between(0, 1)
    )

    pruning_data = pruning_data.loc[valid].copy()

    # Use the same cases and seeds for every pruning level.
    counts = pruning_data.groupby(case_keys)["surrogate"].nunique()

    complete_cases = (
        counts.loc[counts.eq(len(methods))]
        .reset_index()[case_keys]
    )

    pruning_data = pruning_data.merge(
        complete_cases,
        on=case_keys,
        validate="many_to_one",
    )

    if pruning_data.empty:
        raise ValueError("No complete parent–pruned comparisons are available.")

    # Parent measurements, one row per dataset–teacher–seed.
    parent = (
        pruning_data.loc[
            pruning_data["surrogate"].eq(parent_method),
            case_keys + numeric_cols,
        ]
        .rename(columns={
            "total_nodes": "parent_nodes",
            "fidelity": "parent_fidelity",
            "boundary_fidelity": "parent_boundary_fidelity",
        })
    )

    # Attach the corresponding parent to each pruned tree.
    pruning_pairs = (
        pruning_data.loc[
            pruning_data["surrogate"].isin(pruned_methods)
        ]
        .rename(columns={
            "total_nodes": "pruned_nodes",
            "fidelity": "pruned_fidelity",
            "boundary_fidelity": "pruned_boundary_fidelity",
        })
        .merge(
            parent,
            on=case_keys,
            validate="many_to_one",
        )
    )

    # Negative fidelity change = fidelity lost through pruning.
    pruning_pairs["fidelity_delta_pp"] = 100 * (
        pruning_pairs["pruned_fidelity"]
        - pruning_pairs["parent_fidelity"]
    )
    pruning_pairs["boundary_fidelity_delta_pp"] = 100 * (
        pruning_pairs["pruned_boundary_fidelity"]
        - pruning_pairs["parent_boundary_fidelity"]
    )

    # Positive reduction = fewer nodes after pruning.
    pruning_pairs["node_reduction_pct"] = 100 * (
        pruning_pairs["parent_nodes"] - pruning_pairs["pruned_nodes"]
    ) / pruning_pairs["parent_nodes"]

    paired_metrics = [
        "parent_fidelity",
        "pruned_fidelity",
        "parent_boundary_fidelity",
        "pruned_boundary_fidelity",
        "parent_nodes",
        "pruned_nodes",
        "fidelity_delta_pp",
        "boundary_fidelity_delta_pp",
        "node_reduction_pct",
    ]

    pruning_per_dataset = (
        pruning_pairs
        .groupby(["dataset", "model", "surrogate"], as_index=False)
        .agg(
            **{metric: (metric, "mean") for metric in paired_metrics},
            n_seeds=("seed", "nunique"),
        )
    )

    pruning_ds_level = (
        pruning_per_dataset
        .groupby(["dataset", "surrogate"], as_index=False)
        [paired_metrics]
        .mean()
    )

    pruning_ds_rows = []
    for pm in pruned_methods:
        sub = pruning_ds_level.loc[pruning_ds_level["surrogate"].eq(pm)]
        s_lo, s_hi = _bootstrap_mean_ci(sub["fidelity_delta_pp"].to_numpy(), seed=42)
        b_lo, b_hi = _bootstrap_mean_ci(sub["boundary_fidelity_delta_pp"].to_numpy(), seed=42)
        n_lo, n_hi = _bootstrap_mean_ci(sub["node_reduction_pct"].to_numpy(), seed=42)
        pruning_ds_rows.append({
            "surrogate": surr_model_names[pm],
            "n_datasets": len(sub),
            "mean_pruned_nodes": round(float(sub["pruned_nodes"].mean()), 1),
            "node_reduction_pct": f"{sub['node_reduction_pct'].mean():.1f} [{n_lo:.1f}, {n_hi:.1f}]",
            "median_node_reduction_pct": round(float(sub["node_reduction_pct"].median()), 1),
            "expanded_delta_pp": f"{sub['fidelity_delta_pp'].mean():+.2f} [{s_lo:+.2f}, {s_hi:+.2f}]",
            "boundary_delta_pp": f"{sub['boundary_fidelity_delta_pp'].mean():+.2f} [{b_lo:+.2f}, {b_hi:+.2f}]",
        })
    pruning_ds_summary_df = pd.DataFrame(pruning_ds_rows)
    pruning_ds_summary_df.to_csv(
        os.path.join(target_results_path, 'pruning_summary_dataset_level.csv'),
        index=False,
    )
    print('================================')
    print('Dataset-level Pruning Trade-off Summary vs. DECODE-OPT (N=70 datasets):')
    print(pruning_ds_summary_df.to_markdown(index=False))
    print('================================\n')

    def plot_pruning_boxplots(
        df,
        pruned_order,
        surr_model_names=None,
        palette=None,
        figsize=(12.2, 4.6),
        fontsize=11.5,
        linewidth=0.8,
        point_size=12,
        point_alpha=0.40,
        seed=42,
    ):
        order = list(pruned_order)
        names = surr_model_names or {}
        positions = np.arange(1, len(order) + 1, dtype=float)
        labels = [names.get(method, method) for method in order]
        rng = np.random.default_rng(seed)

        with plt.rc_context({"font.size": fontsize, "hatch.linewidth": 0.4}):
            fig, (ax_fid, ax_red) = plt.subplots(1, 2, figsize=figsize, layout="constrained")

            # Panel (a): Paired Sobol vs. Boundary fidelity change (pp) side-by-side per pruning depth
            offset = 0.17
            box_w = 0.28
            for i, (pos, method) in enumerate(zip(positions, order)):
                sub = df.loc[df["surrogate"].eq(method)]
                col_c = palette[i] if palette is not None else "#333333"
                for metric_col, dx, hatch, face in [
                    ("fidelity_delta_pp", -offset, None, "white"),
                    ("boundary_fidelity_delta_pp", +offset, "////", "#F0F0F0"),
                ]:
                    vals = sub[metric_col].to_numpy(dtype=float)
                    vals = vals[np.isfinite(vals)]
                    if not vals.size:
                        continue
                    ax_fid.boxplot(
                        [vals],
                        positions=[pos + dx],
                        widths=box_w,
                        manage_ticks=False,
                        patch_artist=True,
                        showfliers=False,
                        boxprops={"facecolor": face, "edgecolor": "black", "linewidth": linewidth, "hatch": hatch},
                        medianprops={"color": "darkred", "linewidth": 1.6, "zorder": 4},
                        whiskerprops={"color": "black", "linewidth": linewidth},
                        capprops={"color": "black", "linewidth": linewidth},
                    )
                    x_pts = (pos + dx) + rng.uniform(-0.28 * box_w, 0.28 * box_w, size=vals.size)
                    ax_fid.scatter(x_pts, vals, s=point_size, color=col_c, alpha=point_alpha, edgecolors="none", zorder=3)

            ax_fid.axhline(0.0, color="#444444", linestyle="--", linewidth=0.9, zorder=1)
            ax_fid.set_xticks(positions, labels=labels)
            ax_fid.set_xlim(0.45, len(order) + 0.55)
            ax_fid.set_ylabel("Fidelity change vs.\\ DECODE-OPT (pp)")
            ax_fid.set_title(r"(a) Fidelity loss: Expanded vs.\ Boundary ($N=70$)", fontsize=12, pad=8)
            ax_fid.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.3)
            ax_fid.set_axisbelow(True)
            ax_fid.legend(
                handles=[
                    Patch(facecolor="white", edgecolor="black", linewidth=linewidth, label="Expanded test set"),
                    Patch(facecolor="#F0F0F0", edgecolor="black", hatch="////", linewidth=linewidth, label="Decision boundary"),
                ],
                loc="lower right", frameon=True, facecolor="white", fontsize=9.2,
            )

            # Panel (b): Node reduction (%)
            box_w_r = 0.40
            for i, (pos, method) in enumerate(zip(positions, order)):
                vals = df.loc[df["surrogate"].eq(method), "node_reduction_pct"].to_numpy(dtype=float)
                vals = vals[np.isfinite(vals)]
                if not vals.size:
                    continue
                col_c = palette[i] if palette is not None else "#333333"
                ax_red.boxplot(
                    [vals],
                    positions=[pos],
                    widths=box_w_r,
                    manage_ticks=False,
                    patch_artist=True,
                    showfliers=False,
                    boxprops={"facecolor": "white", "edgecolor": "black", "linewidth": linewidth},
                    medianprops={"color": "darkred", "linewidth": 1.6, "zorder": 4},
                    whiskerprops={"color": "black", "linewidth": linewidth},
                    capprops={"color": "black", "linewidth": linewidth},
                )
                x_pts = pos + rng.uniform(-0.28 * box_w_r, 0.28 * box_w_r, size=vals.size)
                ax_red.scatter(x_pts, vals, s=point_size, color=col_c, alpha=point_alpha, edgecolors="none", zorder=3)

            ax_red.set_xticks(positions, labels=labels)
            ax_red.set_xlim(0.5, len(order) + 0.5)
            ax_red.set_ylim(0, 103)
            ax_red.set_ylabel(r"Node reduction vs.\ DECODE-OPT (\%)")
            ax_red.set_title(r"(b) Tree size compression ($N=70$)", fontsize=12, pad=8)
            ax_red.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.3)
            ax_red.set_axisbelow(True)

        return fig, (ax_fid, ax_red)

    fig, axes = plot_pruning_boxplots(
        df=pruning_ds_level,
        pruned_order=pruned_methods,
        surr_model_names=dict(
            decode_opt_pruned_3="DECODE-P3",
            decode_opt_pruned_5="DECODE-P5",
            decode_opt_pruned_7="DECODE-P7",
        ),
        palette=[palettes.blue_palette[5], palettes.red_palette[5], palettes.green_palette[5]],
        linewidth=0.75,
        point_alpha=0.38,
        point_size=12,
        figsize=(12.2, 4.6),
    )
    fig.savefig(os.path.join(target_fig_path, 'pruned_trees_boxplots.pdf'), bbox_inches='tight', dpi=300)




