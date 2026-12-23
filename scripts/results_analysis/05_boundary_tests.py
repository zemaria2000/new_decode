"""
    Boundary fidelity analysis for surrogate models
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
    _bootstrap_mean_ci,
    compute_reference_vs_comparators_summary,
    filter_surrogate_results,
    format_indistinguishable_pairs,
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

target_fig_path = os.path.join(configs.folders.figures, '05_boundary_test')
target_results_path = os.path.join(configs.folders.results, 'post_processing', '05_boundary_test')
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
                fontsize=10,
                ncol=min(len(methods), 8), frameon=True)

    return fig, ax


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
        wins_ylabel = r"Wins (\%)"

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


def plot_boundary_fidelity_summary(
    boundary_by_model_df,
    ds_summary_df,
    surrogate_order,
    model_order,
    datasets_per_model,
    n_global_datasets,
    surr_model_names=None,
    model_names=None,
    reference_surrogate="prelim_unif",
    palette=None,
    markers=None,
    figsize=(15.0, 5.2),
):
    """Plot a 2-panel boundary fidelity summary figure:
      (a) Per-baseline Boundary Fidelity heatmap (6 baselines + Global row x
          7 competitive surrogates), matching Sections 3 & 4 heatmap styling.
      (b) Global Sobol -> Boundary fidelity dumbbell plot (N=70 datasets),
          showing both the universal ~20 pp boundary drop and absolute landing levels.
    """
    surr_names = surr_model_names or {}
    m_names = model_names or {}
    surrs = list(surrogate_order)
    scopes = [*model_order, "global"]
    marker_map = markers or {}

    if palette is None:
        colors = dict(zip(surrs, sns.color_palette("tab10", len(surrs))))
    elif isinstance(palette, Mapping):
        colors = dict(palette)
    else:
        colors = dict(zip(surrs, palette))

    fig, (ax_hm, ax_db) = plt.subplots(
        1, 2,
        figsize=figsize,
        gridspec_kw={"width_ratios": [1.30, 1.0]},
    )

    # --- Panel (a): Per-baseline Boundary Fidelity heatmap ---
    matrix = boundary_by_model_df.reindex(index=scopes, columns=surrs).astype(float)
    row_labels = [
        f"{m_names.get(sc, sc)} ({int(datasets_per_model[sc])})"
        if sc != "global"
        else f"Global ({int(n_global_datasets)})"
        for sc in scopes
    ]
    col_labels = [surr_names.get(s, s) for s in surrs]
    decode_start = next((idx for idx, s in enumerate(surrs) if s.startswith("decode")), None)

    annot = pd.DataFrame("", index=scopes, columns=surrs, dtype=object)
    best_cells = []
    for r_idx, sc in enumerate(scopes):
        row_vals = matrix.loc[sc]
        best_surr = row_vals.idxmax()
        best_cells.append((r_idx, surrs.index(best_surr)))
        for s in surrs:
            v = float(row_vals[s])
            annot.loc[sc, s] = rf"$\mathbf{{{v:.2f}}}$" if s == best_surr else rf"${v:.2f}$"

    sns.heatmap(
        matrix,
        ax=ax_hm,
        annot=annot,
        fmt="",
        cmap="RdBu",
        vmin=0.50,
        vmax=0.90,
        center=0.70,
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"label": "Mean boundary fidelity", "shrink": 0.92, "pad": 0.02},
        annot_kws={"fontsize": 10.0},
    )
    ax_hm.axhline(len(model_order), color="#222222", linewidth=1.8)
    if decode_start is not None and 0 < decode_start < len(surrs):
        ax_hm.axvline(decode_start, color="#222222", linestyle="--", linewidth=1.2)
    for r_idx, c_idx in best_cells:
        ax_hm.add_patch(
            plt.Rectangle(
                (c_idx, r_idx), 1, 1,
                fill=False, edgecolor="#111111", linewidth=1.4, zorder=5,
            )
        )

    ax_hm.set_yticklabels(row_labels, rotation=0, fontsize=10.2)
    ax_hm.set_xticklabels(col_labels, rotation=25, ha="right", fontsize=10.2)
    ax_hm.set_xlabel("")
    ax_hm.set_ylabel("")
    ax_hm.set_title(r"(a) Mean boundary fidelity across baselines", fontsize=12.5, pad=10)

    # --- Panel (b): Global Sobol -> Boundary dumbbell plot (N=70 datasets) ---
    panel_b_surrs = [*surrs]
    has_ref = (
        reference_surrogate is not None
        and reference_surrogate not in surrs
        and ds_summary_df["surrogate"].eq(reference_surrogate).any()
    )
    if has_ref:
        dec_idx = next((idx for idx, s in enumerate(panel_b_surrs) if s.startswith("decode")), len(panel_b_surrs))
        panel_b_surrs.insert(dec_idx, reference_surrogate)

    summary_idx = ds_summary_df.set_index("surrogate")
    n_rows = len(panel_b_surrs)
    y_pos = np.arange(n_rows, dtype=float)
    decode_start_b = next((idx for idx, s in enumerate(panel_b_surrs) if s.startswith("decode")), None)

    for i in range(n_rows):
        if i % 2 == 1:
            ax_db.axhspan(i - 0.48, i + 0.48, color="#F4F5F7", zorder=0)
    if decode_start_b is not None and 0 < decode_start_b < n_rows:
        ax_db.axhline(decode_start_b - 0.5, color="#888888", linestyle=":", linewidth=1.0, zorder=1)
    ax_db.grid(axis="x", linestyle="--", linewidth=0.6, alpha=0.35, zorder=0)
    ax_db.set_axisbelow(True)

    for i, surr in enumerate(panel_b_surrs):
        is_ref = surr == reference_surrogate
        color = "#666666" if is_ref else colors[surr]
        marker = marker_map.get(surr, "o")
        row = summary_idx.loc[surr]
        sobol_f = float(row["sobol_fidelity"])
        bnd_f = float(row["boundary_fidelity"])
        delta_pp = float(row["mean_delta_pp"])

        # Connecting line from Sobol to Boundary
        ax_db.plot(
            [bnd_f, sobol_f], [i, i],
            color=color, linewidth=2.2 if not is_ref else 1.6,
            linestyle="--" if is_ref else "-",
            alpha=0.85, zorder=3,
        )
        # Global Sobol endpoint (open marker)
        ax_db.scatter(
            [sobol_f], [i],
            s=52, marker="o", facecolor="white", edgecolor=color,
            linewidth=1.7, zorder=4,
        )
        # Boundary endpoint (filled marker)
        ax_db.scatter(
            [bnd_f], [i],
            s=58, marker=marker, facecolor=color, edgecolor="#111111",
            linewidth=0.7, zorder=5,
        )
        # Crisp delta label centered slightly above connector
        ax_db.text(
            0.5 * (bnd_f + sobol_f), i - 0.16,
            rf"${delta_pp:+.1f}\ \mathrm{{pp}}$",
            ha="center", va="bottom", fontsize=8.4, color="#222222",
        )

    y_labels_b = [
        f"{surr_names.get(s, s)} (ref.)" if s == reference_surrogate else surr_names.get(s, s)
        for s in panel_b_surrs
    ]
    ax_db.set_yticks(y_pos)
    ax_db.set_yticklabels(y_labels_b, fontsize=10.2)
    ax_db.set_ylim(n_rows - 0.5, -0.55)
    ax_db.set_xlim(0.50, 1.01)
    ax_db.set_xlabel("Mean fidelity ($N=70$ datasets)", fontsize=12)
    ax_db.set_title(r"(b) Expanded $\rightarrow$ Boundary drop", fontsize=12.5, pad=10)

    db_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
               markeredgecolor="#333333", markeredgewidth=1.6, markersize=6.5,
               label="Expanded test set fidelity"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#333333",
               markeredgecolor="#111111", markeredgewidth=0.7, markersize=6.5,
               label="Decision-boundary fidelity"),
    ]
    ax_db.legend(
        handles=db_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=2,
        frameon=True,
        facecolor="white",
        fontsize=9.2,
    )

    fig.tight_layout(w_pad=2.2)
    return fig, (ax_hm, ax_db)
    

if __name__ == '__main__':

    #######################################################
    ##################### LOAD RESULTS ####################
    #######################################################

    boundary_df = pd.DataFrame()
    base_results_path = os.path.join(configs.folders.results, 'comparative_testing')

    for seed in SEEDS:
        df_aux = pd.read_csv(os.path.join(base_results_path, f'seed_{seed}', 'neighbour_fid_metrics.csv'))
        df_aux['seed'] = seed
        boundary_df = pd.concat([boundary_df, df_aux], ignore_index=True)

    # Filtering to retain the combinations where at least for on seed, the combination dataset-model-all surrogates is available
    filtered_df, retained_keys, retained_seeds = filter_surrogate_results(
        results_df = boundary_df,
        counters_base_path = base_results_path,
        seeds = SEEDS,
        selected_surrogates = surr_model_order,
        required_metrics = ['fidelity', 'jaccard_global'],
        require_all_seeds = False
    )

    datasets_per_model = {baseline: len(group.dataset.unique()) for baseline, group in filtered_df.groupby("model")}
    for baseline, group in filtered_df.groupby('model'):
        print(f"{baseline}: Number of available datasets for comparison: {len(group.dataset.unique())}")

    # Averaging across seeds
    average_df = filtered_df.groupby(['model', 'dataset', 'surrogate']).agg(
        fidelity=('fidelity', 'mean'),
        fidelity_std=('fidelity', 'std'),
        jaccard_global=('jaccard_global', 'mean'),
        jaccard_global_std=('jaccard_global', 'std'),
        kappa=('kappa', 'mean'),
        kappa_std=('kappa', 'std')).reset_index()

    average_df.to_csv(os.path.join(target_results_path, 'averaged_boundary_fid_metrics.csv'), index = False)
    retained_keys.to_csv(os.path.join(target_results_path, 'retained_keys_boundary.csv'), index = False)
    retained_seeds.to_csv(os.path.join(target_results_path, 'retained_seeds_boundary.csv'), index = False)


    #################################################################################
    ######################## BOXPLOT METRIC DISTRIBUTIONS ###########################
    #################################################################################

    metric_labelling = dict(
        fidelity = "Fidelity",
        kappa = "Cohen's Kappa",
        jaccard_global = "Jaccard Similarity"
    )

    boxplot_surrogates = ['dt', 'trepan', 'bat', 'alpa', 'prelim_kde', 'prelim_unif', 'decode', 'decode_opt']
    for metric in ["fidelity", "kappa", "jaccard_global"]:

        fig, ax = plot_grouped_surrogate_boxplots(
            average_df, metric = metric,
            model_order = model_order,
            surr_model_order = boxplot_surrogates,
            surr_hatches = hatch_dict,
            model_names = model_names,
            surr_model_names = surr_model_names,
            surrogate_col = "surrogate",
            baseline_key = None,
            ylabel = metric_labelling.get(metric, metric),
            seed = 42,
            hatch_linewidth = 0.2,
            linewidth = 0.6,
            palette = palettes.custom_palette,
            point_alpha = 0.35,
            figsize = (14, 5),
            datasets_per_model = datasets_per_model
        )
        fig.savefig(os.path.join(target_fig_path, f'boundary_fid_boxplots_{metric}.pdf'), bbox_inches = 'tight', dpi = 300)

    
    #################################################################################
    ######################## GLOBAL Vs. BOUNDARY FIDELITY ###########################
    #################################################################################

    # 3.1. Loading the sobol metrics for the global fidelity rankings

    sobol_xai_metrics_df = pd.DataFrame()

    for seed in SEEDS:
        sobol_xai_metrics_df_aux = pd.read_csv(os.path.join(base_results_path, f'seed_{seed}', 'sobol_xai_metrics.csv'))
        sobol_xai_metrics_df_aux['seed'] = seed
        sobol_xai_metrics_df_aux.rename(columns = {'jaccard': 'jaccard_global'}, inplace = True)  # To match those from the boundary test
        sobol_xai_metrics_df_aux = sobol_xai_metrics_df_aux.drop(columns = ['correctness'])
        sobol_xai_metrics_df = pd.concat([sobol_xai_metrics_df, sobol_xai_metrics_df_aux], ignore_index=True)

    
    # 3.2. Ensuring that we have all matching cases where the combinations of model, dataset, surrogate and seed are present in both the boundary and sobol_xai metrics dataframes
    
    keys = ["dataset", "model", "seed"]
    metrics = ["fidelity", "jaccard_global", "kappa"]
    comparison_surrogates = surr_model_order

    filtered = {}
    for name, frame in {
        "boundary": boundary_df,
        "global": sobol_xai_metrics_df,
    }.items():
        filtered[name], _, _ = filter_surrogate_results(
            results_df = frame,
            counters_base_path = base_results_path,
            seeds = SEEDS,
            selected_surrogates = comparison_surrogates,
            required_metrics = metrics,
            require_all_seeds = False,
        )

    # Both evaluations must contain valid results for every selected surrogate.
    common_keys = (
        filtered["boundary"][keys].drop_duplicates()
        .merge(
            filtered["global"][keys].drop_duplicates(),
            on=keys,
            how="inner",
            validate="one_to_one",
        )
    )
    common_keys = common_keys.sort_values(keys).reset_index(drop=True)
    common_keys.to_csv(os.path.join(target_results_path, 'common_keys_boundary_global.csv'), index = False)

    boundary_matched = filtered["boundary"].merge(
        common_keys, on=keys, validate="many_to_one"
    )
    global_matched = filtered["global"].merge(
        common_keys, on=keys, validate="many_to_one"
    )
    # Match individual surrogate results before calculating differences.
    paired_results = boundary_matched[keys + ["surrogate"] + metrics].merge(
        global_matched[keys + ["surrogate"] + metrics],
        on=keys + ["surrogate"],
        suffixes=("_boundary", "_global"),
        validate="one_to_one",
    )

    # 3.3. Averaging across seeds 
    
    paired_results["fidelity_delta_pp"] = 100 * (
        paired_results["fidelity_boundary"]
        - paired_results["fidelity_global"]
    )
    score_columns = [
        f"{metric}_{evaluation}"
        for metric in metrics
        for evaluation in ["boundary", "global"]
    ]
    # One observation per dataset–teacher–surrogate.
    averaged_boundary_comparison = (
        paired_results
        .groupby(["dataset", "model", "surrogate"], as_index=False)
        [score_columns + ["fidelity_delta_pp"]]
        .mean()
    )

    overall_boundary_summary = (
        averaged_boundary_comparison
        .groupby("surrogate")
        .agg(
            n_pairs = ("fidelity_delta_pp", "count"),
            mean_global_fidelity = ("fidelity_global", "mean"),
            mean_boundary_fidelity = ("fidelity_boundary", "mean"),
            mean_delta_pp = ("fidelity_delta_pp", "mean"),
            median_delta_pp = ("fidelity_delta_pp", "median"),
        )
        .reindex(comparison_surrogates)
        .reset_index()
    )

    overall_boundary_summary.to_csv(os.path.join(target_results_path, 'overall_boundary_fid_summary.csv'), index = False)

    print('====================')
    print('Overall boundary fidelity summary:')
    print(overall_boundary_summary.to_markdown(index=False, floatfmt=".3f"))
    print('====================\n')

    # 3.4. Dataset-level Boundary vs. Sobol Summary Table (N=70 independent datasets, CSV + LaTeX)
    target_stats_path = os.path.join(target_results_path, 'statistical_tests')
    os.makedirs(target_stats_path, exist_ok = True)

    ds_boundary_df = (
        averaged_boundary_comparison
        .groupby(["dataset", "surrogate"], as_index = False)
        [score_columns + ["fidelity_delta_pp"]]
        .mean()
    )

    boundary_table_order = [
        'dt', 'trepan', 'bat', 'alpa',
        'prelim_kde', 'prelim_unif', 'prelim_smote', 'prelim_gmm',
        'decode', 'decode_opt',
        'decode_opt_pruned_3', 'decode_opt_pruned_5', 'decode_opt_pruned_7', 'decode_unl',
    ]
    ds_summary_rows = []
    for surr in boundary_table_order:
        sub = ds_boundary_df.loc[ds_boundary_df["surrogate"].eq(surr)]
        deltas = sub["fidelity_delta_pp"].to_numpy(dtype = float)
        ci_lo, ci_hi = _bootstrap_mean_ci(deltas, confidence_level = 0.95, n_resamples = 10000, seed = 42)
        ds_summary_rows.append({
            "surrogate": surr,
            "n_datasets": int(len(sub)),
            "sobol_fidelity": float(sub["fidelity_global"].mean()),
            "boundary_fidelity": float(sub["fidelity_boundary"].mean()),
            "mean_delta_pp": float(np.mean(deltas)),
            "ci_low_95_pp": ci_lo,
            "ci_high_95_pp": ci_hi,
            "median_delta_pp": float(np.median(deltas)),
            "sobol_kappa": float(sub["kappa_global"].mean()),
            "boundary_kappa": float(sub["kappa_boundary"].mean()),
            "sobol_jaccard": float(sub["jaccard_global_global"].mean()),
            "boundary_jaccard": float(sub["jaccard_global_boundary"].mean()),
        })
    ds_boundary_summary_df = pd.DataFrame(ds_summary_rows)
    ds_boundary_summary_df.to_csv(
        os.path.join(target_results_path, 'boundary_fidelity_dataset_level_summary.csv'),
        index = False,
    )

    constrained_bnd = ds_boundary_summary_df.loc[ds_boundary_summary_df["surrogate"].ne("decode_unl")]
    best_sobol_f = round(float(constrained_bnd["sobol_fidelity"].max()), 3)
    best_bnd_f = round(float(constrained_bnd["boundary_fidelity"].max()), 3)
    best_bnd_k = round(float(constrained_bnd["boundary_kappa"].max()), 3)
    best_bnd_j = round(float(constrained_bnd["boundary_jaccard"].max()), 3)

    bnd_paper_rows = []
    bnd_tex_lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Expanded vs.\ decision-boundary explainability indicators across $N=70$ datasets (per-dataset mean across retained baselines). $\Delta(\text{Bnd}-\text{Exp})$ reports the paired fidelity drop in percentage points (pp) with 95\% dataset-level BCa bootstrap intervals ($B=10{,}000$). Best values among depth-constrained surrogates are shown in \textbf{bold}; $^\star$denotes the unconstrained upper-bound reference (DECODE-UNL).}",
        r"\label{tab:boundary_fidelity_summary}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Surrogate & Expanded Fid. & Boundary Fid. & $\Delta(\text{Bnd}-\text{Exp})$ pp [95\% BCa CI] & Boundary $\kappa$ & Boundary Jaccard \\",
        r"\midrule",
    ]
    for r in ds_boundary_summary_df.itertuples(index = False):
        if r.surrogate in ('decode', 'decode_opt_pruned_3'):
            bnd_tex_lines.append(r"\midrule")
        name = surr_model_names[r.surrogate]
        tex_name = name + (r"$^\star$" if r.surrogate == 'decode_unl' else "")
        sf = round(float(r.sobol_fidelity), 3)
        bf = round(float(r.boundary_fidelity), 3)
        bk = round(float(r.boundary_kappa), 3)
        bj = round(float(r.boundary_jaccard), 3)
        d_ci = f"{r.mean_delta_pp:+.2f} [{r.ci_low_95_pp:+.2f}, {r.ci_high_95_pp:+.2f}]"

        bnd_paper_rows.append({
            "Surrogate": name,
            "Expanded Fidelity": sf,
            "Boundary Fidelity": bf,
            "Delta (Bnd - Exp) pp [95% BCa CI]": d_ci,
            "Boundary Kappa": bk,
            "Boundary Jaccard": bj,
        })

        sf_tex = rf"$\mathbf{{{sf:.3f}}}$" if r.surrogate != 'decode_unl' and sf == best_sobol_f else f"${sf:.3f}$"
        bf_tex = rf"$\mathbf{{{bf:.3f}}}$" if r.surrogate != 'decode_unl' and bf == best_bnd_f else f"${bf:.3f}$"
        bk_tex = rf"$\mathbf{{{bk:.3f}}}$" if r.surrogate != 'decode_unl' and bk == best_bnd_k else f"${bk:.3f}$"
        bj_tex = rf"$\mathbf{{{bj:.3f}}}$" if r.surrogate != 'decode_unl' and bj == best_bnd_j else f"${bj:.3f}$"
        bnd_tex_lines.append(
            f"{tex_name} & {sf_tex} & {bf_tex} "
            f"& ${r.mean_delta_pp:+.2f}$ $[{r.ci_low_95_pp:+.2f}, {r.ci_high_95_pp:+.2f}]$ "
            f"& {bk_tex} & {bj_tex} \\\\"
        )
    bnd_tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ])

    bnd_paper_df = pd.DataFrame(bnd_paper_rows)
    bnd_paper_df.to_csv(
        os.path.join(target_results_path, 'boundary_fidelity_summary_table.csv'),
        index = False,
    )
    with open(
        os.path.join(target_results_path, 'boundary_fidelity_summary_table.tex'),
        'w', encoding = 'utf-8',
    ) as tex_file:
        tex_file.write("\n".join(bnd_tex_lines) + "\n")

    print('====================')
    print('Dataset-level Boundary Fidelity Summary Table (N=70 datasets):')
    print(bnd_paper_df.to_markdown(index = False))
    print('====================\n')


    #################################################################################
    ######################## SURROGATE RANKINGS AND WINS ############################
    #################################################################################

    rank_surrogates = surr_model_order_competitive

    average_ranks = {}
    win_counts = {}
    ranking_dataset_counts = {}

    for model in model_order:
        scores = (
            averaged_boundary_comparison.loc[
                averaged_boundary_comparison["model"].eq(model)
            ]
            .pivot(
                index="dataset",
                columns="surrogate",
                values="fidelity_boundary",
            )
            .reindex(columns=rank_surrogates)
            .dropna()
        )

        if scores.empty:
            raise ValueError(f"No complete boundary ranking cases for {model!r}.")

        ranks = scores.rank(axis=1, ascending=False, method="average")
        winners = scores.eq(scores.max(axis=1), axis=0)

        average_ranks[model] = ranks.mean()
        win_counts[model] = winners.sum()
        ranking_dataset_counts[model] = len(scores)

    boundary_ranks = pd.DataFrame(average_ranks).T
    boundary_wins = pd.DataFrame(win_counts).T

    surrogate_colors = dict(zip(
        rank_surrogates,
        palettes.custom_palette[:len(rank_surrogates)],
    ))

    fig, axes = plot_rank_and_wins(
        ranks_df=boundary_ranks,
        wins_df=boundary_wins,
        model_order=model_order,
        surrogate_order=rank_surrogates,
        surrogate_colors=surrogate_colors,
        datasets_per_model=ranking_dataset_counts,
        model_names=model_names,
        surr_model_names=surr_model_names,
    )
    fig.savefig(os.path.join(target_fig_path, 'boundary_fid_ranks_and_wins.pdf'), bbox_inches = 'tight', dpi = 300)

    print('================================')
    print("Average ranks for each combination of baseline model and surrogate (k=7 competitive):")
    print(boundary_ranks.round(3).to_markdown())
    print('================================\n')

    print('================================')
    print("Number of wins for each combination of baseline model and surrogate (k=7 competitive):")
    print(boundary_wins.round(3).to_markdown())
    print('================================\n')


    #################################################################################
    ################## STATISTICAL TESTS & HERO 2-PANEL FIGURE ######################
    #################################################################################

    bnd_omnibus_df, bnd_pairwise_df, bnd_p_matrices = run_friedman_wilcoxon_analysis(
        df = averaged_boundary_comparison,
        metric = "fidelity_boundary",
        surrogates = surr_model_order_competitive,
        model_order = model_order,
        higher_is_better = True,
        require_all_models_global = False,
        analysis_name = "boundary_fidelity",
    )
    bnd_omnibus_df.to_csv(
        os.path.join(target_stats_path, 'friedman_omnibus_boundary_fidelity.csv'),
        index = False,
    )
    bnd_pairwise_df.to_csv(
        os.path.join(target_stats_path, 'wilcoxon_holm_pairwise_boundary_fidelity.csv'),
        index = False,
    )
    bnd_p_matrices["global"].rename(index = surr_model_names, columns = surr_model_names).to_csv(
        os.path.join(target_stats_path, 'p_holm_matrix_global_boundary_fidelity.csv'),
        index = True,
    )

    # Paired DECODE-OPT vs. other competitive surrogates on Boundary Fidelity (m=21 Holm family)
    decode_opt_bnd_df = compute_reference_vs_comparators_summary(
        df = averaged_boundary_comparison,
        metric = "fidelity_boundary",
        reference = "decode_opt",
        comparators = [s for s in surr_model_order_competitive if s != "decode_opt"],
        all_surrogates = surr_model_order_competitive,
        model_order = model_order,
        pairwise_df = bnd_pairwise_df,
        scope = "global",
        scale = 100.0,
        n_resamples = 10000,
        confidence_level = 0.95,
        seed = 42,
    )
    decode_opt_bnd_df.to_csv(
        os.path.join(target_stats_path, 'global_decode_opt_vs_surrogates_boundary_fidelity.csv'),
        index = False,
    )

    print('================================')
    print('Friedman omnibus test summary — Boundary Fidelity (k=7 competitive):')
    print(
        bnd_omnibus_df[[
            "scope", "n_datasets", "friedman_chi2", "friedman_p",
            "iman_davenport_f", "kendall_w", "n_pairs_sig_05", "n_pairs_total",
        ]].to_markdown(index = False, floatfmt = ".4g")
    )
    print('\nPairs statistically indistinguishable from noise (p_holm >= 0.05) — Boundary Fidelity:')
    for sc in ["global", *model_order]:
        sc_label = "Global" if sc == "global" else model_names.get(sc, sc)
        print(f"  {sc_label}: {format_indistinguishable_pairs(bnd_pairwise_df, sc, surr_model_names, alpha=0.05)}")
    print('================================\n')

    print('================================')
    print('Global paired DECODE-OPT vs. competitive surrogates — Boundary Fidelity (N=70):')
    print(
        decode_opt_bnd_df[[
            "comparator", "mean_diff", "ci_low_95", "ci_high_95",
            "wins_ref", "ties", "losses_ref", "rank_biserial_r", "p_holm",
        ]].to_markdown(index = False, floatfmt = ".3g")
    )
    print('================================\n')

    # Hero 2-panel boundary figure: (a) per-baseline Boundary Fidelity heatmap, (b) Sobol -> Boundary dumbbell
    boundary_by_model = (
        averaged_boundary_comparison.loc[
            averaged_boundary_comparison["surrogate"].isin(surr_model_order_competitive)
        ]
        .groupby(["model", "surrogate"])["fidelity_boundary"]
        .mean()
        .unstack()
        .reindex(index = model_order, columns = surr_model_order_competitive)
    )
    boundary_by_model.loc["global"] = (
        ds_boundary_summary_df.set_index("surrogate")
        .reindex(surr_model_order_competitive)["boundary_fidelity"]
    )

    fig, _ = plot_boundary_fidelity_summary(
        boundary_by_model_df = boundary_by_model,
        ds_summary_df = ds_boundary_summary_df,
        surrogate_order = surr_model_order_competitive,
        model_order = model_order,
        datasets_per_model = ranking_dataset_counts,
        n_global_datasets = int(ds_boundary_summary_df["n_datasets"].iloc[0]),
        surr_model_names = surr_model_names,
        model_names = model_names,
        reference_surrogate = "prelim_unif",
        palette = palettes.custom_palette[:len(surr_model_order_competitive)],
        markers = marker_dict,
        figsize = (15.0, 5.2),
    )
    fig.savefig(
        os.path.join(target_fig_path, 'boundary_fidelity_summary.pdf'),
        bbox_inches = 'tight',
        dpi = 300,
    )


