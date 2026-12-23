import numpy as np
import pandas as pd
import matplotlib.pyplot as plt 
import seaborn as sns
from decode_comparison.utils import base_bb_models, load_configs
from munch import Munch
import os
import yaml

# %%
# some base plotting configs
# Set the style for the plots and some base configurations
import seaborn as sns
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
model_order = ['logreg', 'gaussian', 'rf', 'svm', 'knn', 'mlp']

target_fig_path = os.path.join(configs.folders.figures, '02_baseline_performance')
target_results_path = os.path.join(configs.folders.results, 'post_processing', '02_baseline_performance')
os.makedirs(target_fig_path, exist_ok = True)
os.makedirs(target_results_path, exist_ok = True)


#######################################################
#################### PLOT FUNCTIONS ###################
#######################################################

def plot_baseline_boxplots(df, metric="mcc", model_names=None,
                           model_order=None, box_colors=None,
                           scatter_colors=None, figsize=(9, 5),
                           fontsize=12, jitter=0.12, point_size=24,
                           point_alpha=0.65, seed=42, ax=None):
    metric_labels = {
        "mcc": "MCC",
        "f1": "F1-score",
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
    }
    # if metric not in metric_labels:
    #     raise ValueError(f"metric must be one of {list(metric_labels)}")

    model_names = model_names or {}
    box_colors = box_colors or {}
    scatter_colors = scatter_colors or {}
    if model_order is None:
        model_order = df["model"].dropna().unique().tolist()

    values = [
        df.loc[df["model"].eq(model), metric].dropna().to_numpy()
        for model in model_order
    ]
    if any(len(v) == 0 for v in values):
        raise ValueError("At least one selected model has no valid metric values.")

    positions = np.arange(1, len(model_order) + 1)
    rng = np.random.default_rng(seed)

    with plt.rc_context({"font.size": fontsize}):
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize, layout="constrained")
        else:
            fig = ax.get_figure()

        boxes = ax.boxplot(
            values, positions=positions, widths=0.35,
            patch_artist=True, showfliers=False,
            boxprops={"edgecolor": "black", "linewidth": 1.2},
            medianprops={"color": "darkred", "linewidth": 2.0},
            whiskerprops={"color": "black", "linewidth": 1.2},
            capprops={"color": "black", "linewidth": 1.2},
        )

        for i, (position, model, data, box) in enumerate(zip(
                positions, model_order, values, boxes["boxes"])):
            box.set_facecolor(box_colors.get(model, "#FFFFFF"))

            x = position + rng.uniform(-jitter, jitter, size=len(data))
            ax.scatter(
                x, data, s=point_size,
                color=scatter_colors[i % len(scatter_colors)],
                alpha=point_alpha, edgecolors="none", zorder=3,
            )

        ax.set_xticks(positions)
        ax.set_xticklabels([model_names.get(m, m) for m in model_order])
        ax.tick_params(axis="both", labelsize=fontsize)
        ax.set_ylabel(metric_labels[metric] if metric in metric_labels.keys() else metric)

        ax.set_axisbelow(True)
        ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.35)
        # ax.spines[["top", "right"]].set_visible(False)

    return fig, ax


if __name__ == '__main__':

    #######################################################
    ##################### LOAD RESULTS ####################
    #######################################################

    base_results_path = os.path.join(configs.folders.results, 'baseline_metrics')
    baseline_perf_df = pd.DataFrame()
    for seed in SEEDS:
        seed_perf_df = pd.read_csv(os.path.join(base_results_path, f'seed_{seed}', 'baseline_metrics.csv'))
        seed_perf_df['seed'] = seed
        baseline_perf_df = pd.concat([baseline_perf_df, seed_perf_df], ignore_index=True)
    print(baseline_perf_df.head().to_markdown())

    #######################################################
    ##################### ANALYSIS ########################
    #######################################################

    # Averaging across seeds, and getting the std as well
    new_df = baseline_perf_df.groupby(['dataset', 'model']).agg(
        {'mcc': ['mean', 'std'],
        'accuracy': ['mean', 'std'],
        'f1_score': ['mean', 'std'],
        'precision': ['mean', 'std'],
        'recall': ['mean', 'std']
        }).reset_index()
    new_df.columns = ['dataset', 'model', 'mcc_mean', 'mcc_std', 'accuracy_mean', 'accuracy_std', 'f1_score_mean', 'f1_score_std', 'precision_mean', 'precision_std', 'recall_mean', 'recall_std']
    new_df.to_csv(os.path.join(target_results_path, 'aggregated_baseline_metrics.csv'), index=False)
    # Averaging across datasets, and getting the std as well
    new_df2 = baseline_perf_df.groupby(['model']).agg(
        {'mcc': ['mean', 'std'],
        'accuracy': ['mean', 'std'],
        'f1_score': ['mean', 'std'],
        'precision': ['mean', 'std'],
        'recall': ['mean', 'std']
        }).reset_index()
    new_df2.columns = ['model', 'mcc_mean', 'mcc_std', 'accuracy_mean', 'accuracy_std', 'f1_score_mean', 'f1_score_std', 'precision_mean', 'precision_std', 'recall_mean', 'recall_std']
    new_df2.to_csv(os.path.join(target_results_path, 'aggregated_baseline_metrics_across_datasets.csv'), index=False)
    print(new_df2.head().to_markdown())

    #######################################################
    #################### PERF. BOXPLOTS ###################
    #######################################################

    for metric in ['mcc_mean', 'mcc_std']:
        fig, ax = plot_baseline_boxplots(
            new_df,
            metric = metric,
            figsize = (8, 4),
            model_names = model_names,
            model_order = model_order,
            scatter_colors = palettes.custom_palette,
            point_alpha = 0.45
        )
        ax.set_ylim([-0.05, 1.05])
        if metric == 'mcc_mean':
            ax.set_ylabel('MCC Mean (across seeds)')
        else:
            ax.set_ylabel('MCC Std (across seeds)')
        fig.savefig(os.path.join(target_fig_path, f'baseline_{metric}_boxplot.pdf'), bbox_inches = 'tight', dpi = 300)

    # Combined 1x2 figure for the paper with (a) and (b) titles above each subplot
    n_ds = new_df['dataset'].nunique()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    plot_baseline_boxplots(
        new_df,
        metric='mcc_mean',
        model_names=model_names,
        model_order=model_order,
        scatter_colors=palettes.custom_palette,
        point_alpha=0.45,
        ax=axes[0],
    )
    plot_baseline_boxplots(
        new_df,
        metric='mcc_std',
        model_names=model_names,
        model_order=model_order,
        scatter_colors=palettes.custom_palette,
        point_alpha=0.45,
        ax=axes[1],
    )
    axes[0].set_ylim([-0.05, 1.05])
    axes[1].set_ylim([-0.05, 1.05])
    axes[0].set_ylabel('MCC Mean (across seeds)')
    axes[1].set_ylabel('MCC Std (across seeds)')
    axes[0].set_title(rf"(a) Mean MCC per baseline ($N={n_ds}$)", fontsize=12.5, pad=10)
    axes[1].set_title(rf"(b) MCC standard deviation per baseline ($N={n_ds}$)", fontsize=12.5, pad=10)
    fig.savefig(os.path.join(target_fig_path, 'combined_baseline_mcc_mean_and_std.pdf'), bbox_inches='tight', dpi=300)


