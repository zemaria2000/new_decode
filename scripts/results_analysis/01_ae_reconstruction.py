import numpy as np
import pandas as pd
import matplotlib.pyplot as plt 
import seaborn as sns
from decode_comparison.utils import base_bb_models, load_configs, load_ds_info
from munch import Munch
import os
import yaml
import seaborn as sns
from scipy.stats import pearsonr, spearmanr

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

target_fig_path = os.path.join(configs.folders.figures, '01_ae_reconstruction_tests')
target_results_path = os.path.join(configs.folders.results, 'post_processing', '01_ae_reconstruction_tests')
os.makedirs(target_fig_path, exist_ok = True)
os.makedirs(target_results_path, exist_ok = True)


#######################################################
#################### PLOT FUNCTIONS ###################
#######################################################

def plot_fidelity_boxplots(
    df, metric="reconstructed_fidelity", model_names=None,
    model_order=None, box_colors=None, scatter_colors=None,
    figsize=(9, 5), fontsize=12, jitter=0.12, point_size=24,
    point_alpha=0.65, seed=42, ax=None,
):
    model_names = model_names or {}
    box_colors = box_colors or {}
    if scatter_colors is None or len(scatter_colors) == 0:
        scatter_colors = ("#333333",)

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

        for i, (position, model, data, box) in enumerate(
            zip(positions, model_order, values, boxes["boxes"])
        ):
            box.set_facecolor(box_colors.get(model, "#FFFFFF"))
            x = position + rng.uniform(-jitter, jitter, size=len(data))
            ax.scatter(
                x, data, s=point_size,
                color=scatter_colors[i % len(scatter_colors)],
                alpha=point_alpha, edgecolors="none", zorder=3,
            )

        ax.set_xticks(positions)
        ax.set_xticklabels([model_names.get(model, model) for model in model_order])
        ax.tick_params(axis="both", labelsize=fontsize)
        ax.set_axisbelow(True)
        ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.35)

    return fig, ax


if __name__ == '__main__':

    #######################################################
    ##################### LOAD RESULTS ####################
    #######################################################

    base_results_path = os.path.join(configs.folders.results, 'ae_reconstruction_tests')

    reconstruction_df = pd.DataFrame()
    fidelity_df = pd.DataFrame()
    for seed in SEEDS:
        results_path = os.path.join(base_results_path, f'seed_{seed}')
        reconstruction_df_aux = pd.read_csv(os.path.join(results_path, 'ae_metrics.csv'))
        fidelity_df_aux = pd.read_csv(os.path.join(results_path, 'clf_fidelity_metrics.csv'))
        reconstruction_df_aux['seed'] = seed
        fidelity_df_aux['seed'] = seed
        # Concatenate the dataframes
        reconstruction_df = pd.concat([reconstruction_df, reconstruction_df_aux], axis = 0, ignore_index = True)
        fidelity_df = pd.concat([fidelity_df, fidelity_df_aux], axis = 0, ignore_index = True)

    # fidelity_df.to_csv(os.path.join('fidelity_metrics_all_seeds.csv'), index = False)
    # reconstruction_df.to_csv(os.path.join('reconstruction_metrics_all_seeds.csv'), index = False)

    #######################################################
    ##################### ANALYSIS ########################
    #######################################################

    # 2. Creating a new set of pooled metrics across seeds, for each dataset–model pair, to obtain a more robust estimate of the fidelity metrics
    
    # 2.1. mean and std across the seeds, for each dataset-model pair = average results across seeds
    overall_results = fidelity_df.groupby(['dataset', 'model']).agg(
        correctness = ('reconstructed_accuracy', 'mean'),
        fidelity = ('reconstructed_fidelity', 'mean'),
        correctness_std = ('reconstructed_accuracy', 'std'),
        fidelity_std = ('reconstructed_fidelity', 'std')
    ).reset_index()
    # 2.2. pooled metrics across seeds, for each dataset-model pair = average across datasets, but for each individual seed
    pooled_fidelity_metrics = fidelity_df.groupby(['seed', 'model']).agg(
        macro_correctness = ('reconstructed_accuracy', 'mean'),
        macro_fidelity = ('reconstructed_fidelity', 'mean'),
        pooled_n_total_preds = ('np_preds', 'sum'),
        pooled_n_correct_preds = ('n_correct_preds', 'sum'),
        pooled_n_clf_aligned_preds = ('n_clf_aligned_preds', 'sum')
    ).reset_index()
    # 2.3. overall pooled metrics across seeds, for each dataset-model pair = per-model average of the metrics across seeds (1 row per model)
    overall_pooled_fidelity_metrics = pooled_fidelity_metrics.groupby('model').agg(
        overall_macro_correctness = ('macro_correctness', 'mean'),
        overall_macro_correctness_std = ('macro_correctness', 'std'),
        overall_macro_fidelity = ('macro_fidelity', 'mean'),
        overall_macro_fidelity_std = ('macro_fidelity', 'std'),
        overall_macro_fidelity_median = ('macro_fidelity', 'median')
    ).reset_index()
    # 2.4. overall pooled metrics across seeds, for each dataset-model pair, but also including the total number of predictions, correct predictions and aligned predictions
    added_pooled_fidelity_metrics = pooled_fidelity_metrics.groupby('model').agg(
        pooled_n_total_preds = ('pooled_n_total_preds', 'sum'),
        pooled_n_correct_preds = ('pooled_n_correct_preds', 'sum'),
        pooled_n_clf_aligned_preds = ('pooled_n_clf_aligned_preds', 'sum')
    ).reset_index()
    added_pooled_fidelity_metrics['pooled_micro_correctness'] = added_pooled_fidelity_metrics['pooled_n_correct_preds'] / added_pooled_fidelity_metrics['pooled_n_total_preds']
    added_pooled_fidelity_metrics['pooled_micro_fidelity'] = added_pooled_fidelity_metrics['pooled_n_clf_aligned_preds'] / added_pooled_fidelity_metrics['pooled_n_total_preds']

    print('================================')
    print('Overall pooled fidelity metrics:')
    print(added_pooled_fidelity_metrics.to_markdown())
    print('================================\n')

    # Storing results
    overall_results.to_csv(os.path.join(base_results_path, 'avg_fidelity_metrics.csv'), index = False)
    overall_pooled_fidelity_metrics.to_csv(os.path.join(base_results_path, 'macro_avg_fidelity_metrics.csv'), index = False)
    added_pooled_fidelity_metrics.to_csv(os.path.join(base_results_path, 'total_pooled_fidelity_metrics.csv'), index = False)

    # 2.5. Fidelity table with summary over datasets (each row is a model), for paper purposes
    fid_table = overall_pooled_fidelity_metrics.copy()
    fid_table = fid_table.rename(columns = {
        'model': 'Model',
        'overall_macro_fidelity': 'Mean fidelity',
        'overall_macro_fidelity_median': 'Median fidelity',
        'overall_macro_fidelity_std': 'Std fidelity'
    })
    fid_table = fid_table[['Model', 'Mean fidelity', 'Median fidelity', 'Std fidelity']]
    # Adding a row that takes into account the number of datasets where, on average across seeds, fidelity is above 0.8
    fid_table['perc_over_0.8'] = overall_results.groupby('model').apply(lambda x: (x['fidelity'] > 0.8).mean()).values
    fid_table.round(3).to_csv(os.path.join(target_results_path, 'fidelity_summary_table.csv'), index = False)

    print('===============================')
    print('Fidelity summary table:')
    print(fid_table.to_markdown())
    print('===============================\n')



    #######################################################
    ####################### BOXPLOTS ######################
    #######################################################
    # 3. Fidelity and correctness boxplots for the classifier models, across all datasets and seeds
    
    metric_dict = {
        'fidelity': 'Fidelity',
        'correctness': 'Correctness',
        'fidelity_std': 'Fidelity std',
        'correctness_std': 'Correctness std'
    }
    for metric in ['fidelity', 'correctness', 'fidelity_std', 'correctness_std']:
        fig, ax = plot_fidelity_boxplots(
            df = overall_results,
            metric = metric,
            figsize = (8, 4),
            model_names = model_names,
            model_order = model_order,
            scatter_colors = palettes.custom_palette,
            point_alpha = 0.55
        )
        ax.set_ylabel(metric_dict[metric])
        ax.set_xlabel(' ')
        ax.set_ylim([-0.05, 1.05])
        fig.savefig(os.path.join(target_fig_path, f'{metric}_boxplot.pdf'), bbox_inches = 'tight', dpi = 300)


    #######################################################################
    ################## 4. AE RECONSTRUCTION VS. FIDELITY ##################
    #######################################################################
    # Test Sassessing the relation between fidelity to the black-box classifier and the number of features + the reconstruction MSE from the autoencoder

    # 4.1. loading info only for 1 seed -- it is equal across seeds
    # NOTE: we only need info on one of the seeds, given that the datasets are exactly the same (at least, the original) across seeds
    info_df_path = os.path.join(target_results_path, 'dataset_info.csv')
    ds_list = fidelity_df['dataset'].dropna().unique().tolist()
    info_df = pd.DataFrame()
    for ds_name in ds_list:
        ds_info = load_ds_info(ds_name = ds_name, seed = 5, data_path = configs.folders.data)
        # extract relevant info
        n_features = len(ds_info.feature_types)
        n_cat_features = sum(1 for feat_type in ds_info.feature_types if feat_type == 'C')
        # Defining some labels for the datasets
        cat_fraction = n_cat_features/n_features
        if 'C' not in ds_info.feature_types:
            ds_type = 'Numerical'
        else:
            if cat_fraction >= 0.8:
                ds_type = 'Categorical-dominated'
            elif 0.2 < cat_fraction < 0.8:
                ds_type = 'Mixed'
            elif cat_fraction <= 0.2:
                ds_type = 'Numerical-dominated'
        n_samples = ds_info.n_samples
        aux_dict = dict(
            dataset = ds_name,
            n_features = n_features,
            n_cat_features = n_cat_features,
            cat_fraction = np.round(cat_fraction, 3),
            ds_type = ds_type,
            n_samples = n_samples
        )
        info_df = pd.concat([info_df, pd.DataFrame([aux_dict])], ignore_index = True)
    info_df.to_csv(info_df_path, index = False)

    # Computing averages across all models per dataset
    avg_fid_per_dataset = overall_results.groupby('dataset').agg({'fidelity': ['mean', 'median', 'std']}).reset_index()
    avg_fid_per_dataset.columns = ['dataset', 'mean_fidelity', 'median_fidelity', 'std_fidelity']
    avg_reconstruction_per_dataset = reconstruction_df.groupby('dataset').agg({'mae': ['mean', 'median', 'std']}).reset_index()
    avg_reconstruction_per_dataset.columns = ['dataset', 'mean_mae', 'median_mae', 'std_reconstruction_mae']
    target_df = pd.merge(avg_fid_per_dataset, avg_reconstruction_per_dataset, on = 'dataset', how = 'left')
    target_df = pd.merge(target_df, info_df, on = 'dataset', how = 'left')


    # 4.2. Fidelity Vs. MAE

    fig, ax = plt.subplots(figsize = (8, 4))
    scatter = sns.scatterplot(
        data = target_df,
        x = 'mean_mae',
        y = 'mean_fidelity',
        hue = 'ds_type',
        style = 'ds_type',
        palette = [palettes.blue_palette[5], palettes.red_palette[5], palettes.green_palette[5], palettes.grey_palette[5]],
        markers = ['o', 's', 'D', '^'],
        ax = ax
    )
    ax.set_xlabel('Mean MAE')
    ax.set_ylabel('Mean fidelity')
    handles, _ = ax.get_legend_handles_labels()
    # Provide new labels matching the order (or slice if there's a title handle)
    ax.legend(
        handles=handles, 
        title='Dataset types',
        fontsize = 8,
        title_fontsize = 10,
        loc = 'lower right'
    )
    # ax.set_xlim([-0.05, 2.0])  # NOTE: I am hiding outlier datasets - glass2, tokyo1, where MAE > 2.0
    fig.savefig(os.path.join(target_fig_path, f'mae_vs_fidelity_scatter.pdf'), bbox_inches = 'tight', dpi = 300)
    
    # 4.3. Fidelity Vs. Number of features
    # Scatter plot of dataset dimension vs fidelity
    fig, ax = plt.subplots(figsize = (8, 4))
    scatter = sns.scatterplot(
        data = target_df,
        x = 'n_features',
        y = 'mean_fidelity',
        hue = 'ds_type',
        style = 'ds_type',
        palette = [palettes.blue_palette[5], palettes.red_palette[5], palettes.green_palette[5], palettes.grey_palette[5]],
        markers = ['o', 's', 'D', '^'],
        ax = ax
    )
    ax.set_xlabel('Number of features')
    ax.set_ylabel('Mean fidelity')
    handles, _ = ax.get_legend_handles_labels()
    # Provide new labels matching the order (or slice if there's a title handle)
    ax.legend(
        handles=handles, 
        title='Dataset types',
        fontsize = 8,
        title_fontsize = 10,
        loc = 'lower right'
    )
    fig.savefig(os.path.join(target_fig_path, f'n_features_vs_fidelity_scatter.pdf'), bbox_inches = 'tight', dpi = 300)


    # 4.3. Analysing datasets with low fidelity indicators (< 0.8)

    low_fid_df = target_df[target_df['mean_fidelity'] < 0.8]
    low_fid_df.sort_values(by = 'mean_fidelity', ascending = True, inplace = True)

    low_fid_df.to_csv(os.path.join(target_results_path, 'low_fidelity_datasets.csv'), index = False)
    
    # Correlation analysis betweeen fidelity - n_features - n_samples
    columns = ["mean_fidelity", "n_features", "n_samples", "mean_mae"]
    # Use the same complete dataset subset for every comparison.
    data = (
        target_df[columns]
        .apply(pd.to_numeric, errors="coerce")
        .replace([float("inf"), -float("inf")], float("nan"))
        .dropna()
    )
    if len(data) < 3:
        raise ValueError("At least three complete dataset rows are required.")
    if (data.nunique() < 2).any():
        raise ValueError("Correlation requires non-constant variables.")

    # Pairwise coefficients and p-values
    results = []
    for x, y in [
        ("mean_fidelity", "n_features"),
        ("mean_fidelity", "n_samples"),
        ("mean_fidelity", "mean_mae"),
        ("n_features", "n_samples"),
        ("n_features", "mean_mae"),
        ("n_samples", "mean_mae")
    ]:
        for method, function in [
            ("Spearman", spearmanr),
            ("Pearson", pearsonr),
        ]:
            coefficient, p_value = function(data[x], data[y])

            results.append({
                "variable_1": x,
                "variable_2": y,
                "method": method,
                "n_datasets": len(data),
                "correlation": coefficient,
                "p_value": p_value,
            })
    correlation_results = pd.DataFrame(results)
    correlation_results.to_csv(os.path.join(target_results_path, 'correlation_analysis.csv'), index = False)

    print('===============================')
    print('Correlation analysis results:')
    print(correlation_results.to_markdown())
    print('===============================\n')

    # 4.4. Graphical analysis of the relation between fidelity and reconstruction metrics for the AE across classifiers
    
    for reconstruction_metric in ["mae", "mse", "rmse", "r2"]:

        # Match reconstruction and fidelity results for the same dataset and seed.
        if fidelity_df.duplicated(["dataset", "model", "seed"]).any():
            raise ValueError("Duplicate dataset–model–seed fidelity results.")
        paired_df = fidelity_df.merge(
            reconstruction_df[["dataset", "seed", reconstruction_metric]],
            on=["dataset", "seed"],
            how="left",
            validate="many_to_one",
            indicator=True,
        )
        if paired_df["_merge"].ne("both").any():
            raise ValueError("Some fidelity results have no matching reconstruction results.")
        paired_df = paired_df.drop(columns="_merge")
        paired_df = paired_df.replace([np.inf, -np.inf], np.nan)
        if paired_df[
            ["reconstructed_fidelity", reconstruction_metric]
        ].isna().any().any():
            raise ValueError("Missing or non-finite reconstruction/fidelity values.")
        # Average across seeds within each dataset–teacher combination.
        analysis_df = (
            paired_df
            .groupby(["dataset", "model"], as_index=False)
            .agg(
                reconstruction_value=(reconstruction_metric, "mean"),
                mean_fidelity=("reconstructed_fidelity", "mean"),
                n_seeds=("seed", "nunique"),
            )
        )
        # These files should contain five seeds for every dataset–teacher pair.
        if analysis_df["n_seeds"].ne(5).any():
            raise ValueError("Some dataset–teacher combinations do not contain five seeds.")
        # 3. Plot and calculate dataset-level Spearman correlations.
        fig, axes = plt.subplots(
            2, 3,
            figsize=(12, 7),
            sharex=True,
            sharey=True,
            layout="constrained",
        )
        correlation_rows = []
        for ax, model in zip(axes.flat, model_order):
            subset = analysis_df.loc[analysis_df["model"].eq(model)]
            if (
                len(subset) < 3
                or subset["reconstruction_value"].nunique() < 2
                or subset["mean_fidelity"].nunique() < 2
            ):
                raise ValueError(f"Insufficient variation for correlation: {model}")
            rho, _ = spearmanr(
                subset["reconstruction_value"],
                subset["mean_fidelity"],
            )
            correlation_rows.append({
                "model": model_names[model],
                "n_datasets": len(subset),
                "spearman_rho": rho,
            })
            sns.scatterplot(
                data=subset,
                x="reconstruction_value",
                y="mean_fidelity",
                color=palettes.blue_palette[-2],
                s=40,
                alpha=0.75,
                edgecolor="none",
                ax=ax,
            )

            # Linear trend line
            x = subset["reconstruction_value"]
            y = subset["mean_fidelity"]
            coeffs = np.polyfit(x, y, 1)
            # Fit linear regression line + plot
            x_fit = np.linspace(x.min(), x.max(), 300)
            y_fit = np.polyval(coeffs, x_fit)
            ax.plot(x_fit, y_fit, color = palettes.red_palette[-2])
            ax.set_title(model_names[model])
            ax.set_ylim(-0.02, 1.02)
            ax.grid(alpha=0.2)
            ax.text(
                0.96, 0.06,
                rf"$\rho_s = {rho:.3f}$",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                # fontsize=11,
            )
        fig.supxlabel(
            f"Mean reconstruction {reconstruction_metric.upper()} across seeds"
        )
        fig.supylabel("Mean reconstruction fidelity across seeds")
        fig.savefig(os.path.join(target_fig_path, f"reconstruction_{reconstruction_metric}_vs_fidelity_scatter.pdf"), bbox_inches = "tight", dpi = 300,
        )

        per_model_correlation_results = pd.DataFrame(correlation_rows)
        per_model_correlation_results.to_csv(os.path.join(target_results_path, f'per_model_correlation_analysis_{reconstruction_metric}.csv'), index = False)


    ############################
    #### Auxiliary subplot that includes both the fidelity boxplot and fidelity vs. MAE scatter plot, for the paper
    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 4),
        # sharey=True,
        layout="constrained",
    )
    # Fidelity boxplot
    plot_fidelity_boxplots(
        df = overall_results,
        metric = 'fidelity',
        # figsize = (6, 4),
        model_names = model_names,
        model_order = model_order,
        scatter_colors = palettes.custom_palette,
        point_alpha = 0.35,
        ax = axes[0]
    )
    # Fidelity vs. MAE scatter plot
    scatter = sns.scatterplot(
        data = target_df,
        x = 'mean_mae',
        y = 'mean_fidelity',
        hue = 'ds_type',
        style = 'ds_type',
        palette = [palettes.blue_palette[5], palettes.red_palette[5], palettes.green_palette[5], palettes.grey_palette[5]],
        markers = ['o', 's', 'D', '^'],
        ax = axes[1]
    )
    axes[0].set_ylabel('Mean fidelity')
    axes[1].set_xlabel('Mean MAE')
    axes[1].set_ylabel('Mean fidelity')
    handles, _ = axes[1].get_legend_handles_labels()
    # Provide new labels matching the order (or slice if there's a title handle)
    axes[1].legend(
        handles=handles, 
        fontsize = 10,
        loc = 'lower right'
    )
    # Subplot titles with (a) and (b) indicators above each panel
    n_ds = target_df['dataset'].nunique()
    axes[0].set_title(
        rf"(a) Reconstruction fidelity per baseline ($N={n_ds}$)",
        fontsize=12.5,
        pad=10,
    )
    axes[1].set_title(
        rf"(b) Reconstruction MAE vs.\ fidelity ($N={n_ds}$)",
        fontsize=12.5,
        pad=10,
    )
    fig.savefig(os.path.join(target_fig_path, f'combined_fidelity_boxplot_and_mae_scatter.pdf'), bbox_inches = 'tight', dpi = 300)