import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import bootstrap
from scipy.stats import f as f_dist
from scipy.stats import friedmanchisquare, rankdata, t as t_dist, wilcoxon


def filter_surrogate_results(
    results_df,
    counters_base_path,
    seeds,
    selected_surrogates,
    required_metrics,
    require_all_seeds = False,
):
    """
    Expects counters at:
        counters_base_path / seed_{seed} / counters.json

    results_df must contain:
        dataset, model, surrogate, seed, and required_metrics.

    Select one evaluation set (e.g. empirical or Sobol) beforehand.

    Returns:
        filtered_df: retained surrogate results
        complete_keys: retained dataset–model–seed cases
        retained_seeds: retained seed count per dataset–model pair
    """
    keys = ["dataset", "model", "seed"]
    pair_keys = ["dataset", "model"]
    seeds = list(seeds)
    surrogates = list(selected_surrogates)
    metrics = list(required_metrics)

    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Provide a non-empty list of unique seeds.")
    if not surrogates or len(surrogates) != len(set(surrogates)):
        raise ValueError("Provide a non-empty list of unique surrogates.")
    if not metrics:
        raise ValueError("Provide at least one required metric.")
    if set(metrics) & set(keys + ["surrogate"]):
        raise ValueError("Metrics must differ from identifier columns.")

    missing = set(keys + ["surrogate"] + metrics) - set(results_df.columns)
    if missing:
        raise ValueError(f"Missing result columns: {sorted(missing)}")

    # 1. Load counters and identify cases with any selected surrogate failure.
    failed_cases = set()

    for seed in seeds:
        counter_path = (
            Path(counters_base_path) / f"seed_{seed}" / "counters.json"
        )

        with counter_path.open(encoding="utf-8") as file:
            counters = json.load(file)

        for failure_type in ["timeout", "error"]:
            for model, surrogate_details in counters["details"][failure_type].items():
                for surrogate in surrogates:
                    # Fail explicitly if a selected method is absent from the log.
                    if surrogate not in surrogate_details:
                        raise ValueError(
                            f"{surrogate!r} missing from {failure_type} "
                            f"details for {model!r} in {counter_path}"
                        )

                    failed_cases.update(
                        (dataset, model, seed)
                        for dataset in surrogate_details[surrogate]
                    )

    # 2. Select the comparison methods and seeds.
    df = results_df.loc[
        results_df["surrogate"].isin(surrogates)
        & results_df["seed"].isin(seeds)
    ].copy()

    if df[keys].isna().any().any():
        raise ValueError("Missing dataset, model, or seed identifiers.")

    if df.duplicated(keys + ["surrogate"]).any():
        raise ValueError(
            "Duplicate dataset–model–seed–surrogate rows. "
            "Select one evaluation set before filtering."
        )

    # Remove all surrogate rows for each failed comparison case.
    case_index = pd.MultiIndex.from_frame(df[keys])
    failed_mask = case_index.isin(list(failed_cases)) if failed_cases else (
        np.zeros(len(df), dtype=bool)
    )
    df = df.loc[~failed_mask].copy()

    # 3. Require valid values for every requested metric.
    df[metrics] = df[metrics].apply(pd.to_numeric, errors="coerce")

    valid_mask = np.isfinite(
        df[metrics].to_numpy(dtype=float, na_value=np.nan)
    ).all(axis=1)

    valid_df = df.loc[valid_mask].copy()

    # 4. Require every selected surrogate within each case.
    counts = valid_df.groupby(keys)["surrogate"].nunique()

    complete_keys = (
        counts.loc[counts.eq(len(surrogates))]
        .reset_index()[keys]
    )

    # 5. Optionally require all specified seeds per dataset–model pair.
    if require_all_seeds:
        seed_counts = complete_keys.groupby(pair_keys)["seed"].nunique()

        complete_pairs = (
            seed_counts.loc[seed_counts.eq(len(seeds))]
            .reset_index()[pair_keys]
        )

        complete_keys = complete_keys.merge(
            complete_pairs,
            on=pair_keys,
            how="inner",
            validate="many_to_one",
        )

    filtered_df = valid_df.merge(
        complete_keys,
        on=keys,
        how="inner",
        validate="many_to_one",
    )

    retained_seeds = (
        complete_keys.groupby(pair_keys, as_index=False)
        .agg(n_seeds=("seed", "nunique"))
    )

    return filtered_df, complete_keys, retained_seeds


def holm_bonferroni_adjust(p_values):
    """Apply Holm-Bonferroni step-down adjustment to a sequence of p-values."""
    p_arr = np.asarray(p_values, dtype=float)
    adjusted = np.full_like(p_arr, np.nan, dtype=float)
    finite_mask = np.isfinite(p_arr)
    finite_p = p_arr[finite_mask]

    m = finite_p.size
    if m == 0:
        return adjusted

    order = np.argsort(finite_p, kind="mergesort")
    sorted_p = finite_p[order]
    multipliers = m - np.arange(m, dtype=float)
    step_down = np.maximum.accumulate(sorted_p * multipliers)
    step_down = np.clip(step_down, 0.0, 1.0)

    restored = np.empty(m, dtype=float)
    restored[order] = step_down
    adjusted[finite_mask] = restored
    return adjusted


def _wilcoxon_pair_stats(values_a, values_b, round_decimals=12):
    """Compute paired two-sided Wilcoxon signed-rank stats and rank-biserial r."""
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    valid = np.isfinite(a) & np.isfinite(b)
    a = a[valid]
    b = b[valid]

    diff = np.round(a - b, round_decimals)
    n_pairs = int(diff.size)
    wins_a = int(np.sum(diff > 0))
    ties = int(np.sum(diff == 0))
    wins_b = int(np.sum(diff < 0))
    mean_a = float(np.mean(a)) if n_pairs > 0 else np.nan
    mean_b = float(np.mean(b)) if n_pairs > 0 else np.nan
    mean_diff = float(np.mean(diff)) if n_pairs > 0 else np.nan
    median_diff = float(np.median(diff)) if n_pairs > 0 else np.nan

    non_zero = diff[diff != 0]
    if non_zero.size == 0:
        stat = 0.0
        p_raw = 1.0
        rank_biserial_r = 0.0
    else:
        res = wilcoxon(non_zero, zero_method="wilcox", alternative="two-sided")
        stat = float(res.statistic)
        p_raw = float(res.pvalue)
        abs_ranks = rankdata(np.abs(non_zero), method="average")
        w_pos = float(np.sum(abs_ranks[non_zero > 0]))
        w_neg = float(np.sum(abs_ranks[non_zero < 0]))
        rank_biserial_r = (w_pos - w_neg) / (w_pos + w_neg)

    return {
        "n_datasets": n_pairs,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_diff": mean_diff,
        "median_diff": median_diff,
        "wins_a": wins_a,
        "ties": ties,
        "wins_b": wins_b,
        "wilcoxon_stat": stat,
        "p_raw": p_raw,
        "rank_biserial_r": float(rank_biserial_r),
    }


def _build_complete_block_matrix(
    df,
    metric,
    methods,
    model_order=None,
    scope="global",
    require_all_models=False,
):
    """Build a complete dataset-by-method score matrix for paired non-parametric tests.

    For ``scope == 'global'``, scores are averaged across black-box models per
    dataset after restricting to complete (dataset, model) blocks where every
    requested method has a finite score, preserving strict within-dataset
    pairing and independent dataset blocks.
    """
    methods = list(methods)
    sub = df.loc[df["surrogate"].isin(methods), ["dataset", "model", "surrogate", metric]].copy()
    sub[metric] = pd.to_numeric(sub[metric], errors="coerce")
    sub = sub.loc[np.isfinite(sub[metric])]

    if model_order is not None:
        sub = sub.loc[sub["model"].isin(model_order)]

    if scope != "global":
        sub = sub.loc[sub["model"].eq(scope)]
        matrix = (
            sub.pivot(index="dataset", columns="surrogate", values=metric)
            .reindex(columns=methods)
            .dropna(axis=0, how="any")
        )
        return matrix

    # Keep only (dataset, model) blocks where all methods are present so that
    # dataset-level averages always combine the exact same models for every method.
    method_counts = sub.groupby(["dataset", "model"])["surrogate"].nunique()
    complete_blocks = method_counts.loc[method_counts.eq(len(methods))].reset_index()[["dataset", "model"]]
    sub = sub.merge(complete_blocks, on=["dataset", "model"], how="inner")

    if require_all_models and model_order is not None:
        model_counts = complete_blocks.groupby("dataset")["model"].nunique()
        valid_datasets = model_counts.loc[model_counts.eq(len(model_order))].index
        sub = sub.loc[sub["dataset"].isin(valid_datasets)]

    agg = sub.groupby(["dataset", "surrogate"], as_index=False)[metric].mean()
    matrix = (
        agg.pivot(index="dataset", columns="surrogate", values=metric)
        .reindex(columns=methods)
        .dropna(axis=0, how="any")
    )
    return matrix


def run_friedman_wilcoxon_analysis(
    df,
    metric,
    surrogates,
    model_order,
    higher_is_better=True,
    require_all_models_global=False,
    analysis_name=None,
):
    """Run Friedman omnibus tests (with Iman-Davenport F and Kendall's W) and
    Holm-adjusted two-sided Wilcoxon signed-rank pairwise tests.

    Evaluates both globally (averaged across models per dataset to keep blocks
    independent) and per black-box model.
    """
    surrogates = list(surrogates)
    model_order = list(model_order)
    analysis_label = analysis_name or metric
    scopes = ["global", *model_order]

    omnibus_rows = []
    pairwise_rows = []
    p_matrices = {}

    for scope in scopes:
        scores = _build_complete_block_matrix(
            df=df,
            metric=metric,
            methods=surrogates,
            model_order=model_order,
            scope=scope,
            require_all_models=require_all_models_global,
        )
        n_datasets, k_methods = scores.shape
        if n_datasets < 2 or k_methods < 2:
            continue

        ranks = scores.rank(
            axis=1,
            ascending=not higher_is_better,
            method="average",
        )
        avg_ranks = ranks.mean(axis=0)

        chi2_stat, friedman_p = friedmanchisquare(
            *[scores[s].to_numpy(dtype=float) for s in surrogates]
        )
        chi2_stat = float(chi2_stat)
        friedman_p = float(friedman_p)

        denom = n_datasets * (k_methods - 1) - chi2_stat
        if denom <= 0:
            iman_davenport_f = float("inf")
            iman_davenport_p = 0.0
        else:
            iman_davenport_f = float(((n_datasets - 1) * chi2_stat) / denom)
            df1 = k_methods - 1
            df2 = (k_methods - 1) * (n_datasets - 1)
            iman_davenport_p = float(f_dist.sf(iman_davenport_f, df1, df2))

        kendall_w = float(chi2_stat / (n_datasets * (k_methods - 1)))

        scope_pairs = []
        for method_a, method_b in itertools.combinations(surrogates, 2):
            pair_stats = _wilcoxon_pair_stats(
                scores[method_a].to_numpy(dtype=float),
                scores[method_b].to_numpy(dtype=float),
            )
            scope_pairs.append({
                "analysis": analysis_label,
                "metric": metric,
                "scope": scope,
                "method_a": method_a,
                "method_b": method_b,
                "mean_rank_a": float(avg_ranks[method_a]),
                "mean_rank_b": float(avg_ranks[method_b]),
                **pair_stats,
            })

        raw_ps = [row["p_raw"] for row in scope_pairs]
        adj_ps = holm_bonferroni_adjust(raw_ps)

        p_mat = pd.DataFrame(np.nan, index=surrogates, columns=surrogates, dtype=float)
        n_sig_05 = 0
        n_sig_01 = 0
        for row, p_holm in zip(scope_pairs, adj_ps):
            p_holm = float(p_holm)
            sig_05 = bool(p_holm < 0.05)
            sig_01 = bool(p_holm < 0.01)
            row["p_holm"] = p_holm
            row["significant_holm_05"] = sig_05
            row["significant_holm_01"] = sig_01
            row["indistinguishable_05"] = not sig_05
            row["omnibus_significant_05"] = bool(friedman_p < 0.05)
            pairwise_rows.append(row)

            p_mat.loc[row["method_a"], row["method_b"]] = p_holm
            p_mat.loc[row["method_b"], row["method_a"]] = p_holm
            if sig_05:
                n_sig_05 += 1
            if sig_01:
                n_sig_01 += 1

        p_matrices[scope] = p_mat

        omnibus_row = {
            "analysis": analysis_label,
            "metric": metric,
            "scope": scope,
            "n_datasets": n_datasets,
            "k_methods": k_methods,
            "friedman_chi2": chi2_stat,
            "friedman_p": friedman_p,
            "iman_davenport_f": iman_davenport_f,
            "iman_davenport_p": iman_davenport_p,
            "kendall_w": kendall_w,
            "significant_05": bool(friedman_p < 0.05),
            "significant_01": bool(friedman_p < 0.01),
            "n_pairs_total": len(scope_pairs),
            "n_pairs_sig_05": n_sig_05,
            "n_pairs_sig_01": n_sig_01,
            "n_pairs_indistinguishable_05": len(scope_pairs) - n_sig_05,
        }
        for s in surrogates:
            omnibus_row[f"rank_{s}"] = float(avg_ranks[s])
        omnibus_rows.append(omnibus_row)

    omnibus_df = pd.DataFrame(omnibus_rows)
    pairwise_df = pd.DataFrame(pairwise_rows)
    return omnibus_df, pairwise_df, p_matrices


def run_baseline_vs_surrogates_wilcoxon(
    df,
    metric,
    surrogates,
    model_order,
    baseline_key="baseline",
    require_all_models_global=False,
):
    """Compare each surrogate against the baseline black-box model via two-sided
    Wilcoxon signed-rank tests with Holm-Bonferroni correction per scope.

    Differences are computed as ``surrogate - baseline`` (negative indicates a
    performance drop relative to the baseline).
    """
    surrogates = list(surrogates)
    model_order = list(model_order)
    methods = [baseline_key, *surrogates]
    scopes = ["global", *model_order]
    rows = []

    for scope in scopes:
        scores = _build_complete_block_matrix(
            df=df,
            metric=metric,
            methods=methods,
            model_order=model_order,
            scope=scope,
            require_all_models=require_all_models_global,
        )
        if len(scores) < 2:
            continue

        scope_rows = []
        base_vals = scores[baseline_key].to_numpy(dtype=float)
        for surrogate in surrogates:
            surr_vals = scores[surrogate].to_numpy(dtype=float)
            stats = _wilcoxon_pair_stats(surr_vals, base_vals)
            scope_rows.append({
                "metric": metric,
                "scope": scope,
                "baseline": baseline_key,
                "surrogate": surrogate,
                "n_datasets": stats["n_datasets"],
                "mean_baseline": stats["mean_b"],
                "mean_surrogate": stats["mean_a"],
                "mean_diff": stats["mean_diff"],
                "median_diff": stats["median_diff"],
                "wins_surrogate": stats["wins_a"],
                "ties": stats["ties"],
                "losses_surrogate": stats["wins_b"],
                "wilcoxon_stat": stats["wilcoxon_stat"],
                "p_raw": stats["p_raw"],
                "rank_biserial_r": stats["rank_biserial_r"],
            })

        adj_ps = holm_bonferroni_adjust([r["p_raw"] for r in scope_rows])
        for row, p_holm in zip(scope_rows, adj_ps):
            p_holm = float(p_holm)
            row["p_holm"] = p_holm
            row["significant_holm_05"] = bool(p_holm < 0.05)
            row["significant_holm_01"] = bool(p_holm < 0.01)
            row["indistinguishable_05"] = not bool(p_holm < 0.05)
            rows.append(row)

    return pd.DataFrame(rows)


def format_indistinguishable_pairs(
    pairwise_df,
    scope,
    surr_model_names=None,
    alpha=0.05,
):
    """Return a readable string listing pairs with p_holm >= alpha for a scope."""
    names = surr_model_names or {}
    sub = pairwise_df.loc[
        pairwise_df["scope"].eq(scope) & pairwise_df["p_holm"].ge(alpha)
    ].sort_values("p_holm", ascending=False)

    if sub.empty:
        return "None (all pairs statistically distinguishable)"

    parts = [
        f"{names.get(r.method_a, r.method_a)} vs {names.get(r.method_b, r.method_b)} (p_holm={r.p_holm:.3f})"
        for r in sub.itertuples(index=False)
    ]
    return "; ".join(parts)


def _bootstrap_mean_ci(values, confidence_level=0.95, n_resamples=10000, seed=42):
    """Compute a dataset-level BCa bootstrap 95% CI for the mean (with percentile fallback)."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n == 0:
        return np.nan, np.nan
    if n == 1 or np.all(arr == arr[0]):
        val = float(arr[0])
        return val, val

    try:
        res = bootstrap(
            (arr,),
            np.mean,
            n_resamples=n_resamples,
            confidence_level=confidence_level,
            method="BCa",
            random_state=seed,
        )
        low = float(res.confidence_interval.low)
        high = float(res.confidence_interval.high)
        if np.isfinite(low) and np.isfinite(high):
            return low, high
    except Exception:
        pass

    res = bootstrap(
        (arr,),
        np.mean,
        n_resamples=n_resamples,
        confidence_level=confidence_level,
        method="percentile",
        random_state=seed,
    )
    return float(res.confidence_interval.low), float(res.confidence_interval.high)


def compute_paired_mcc_gap_stats(
    perf_df,
    baseline_df,
    surrogates,
    model_order,
    metric="mcc",
    n_resamples=10000,
    confidence_level=0.95,
    seed=42,
):
    """Compute paired MCC differences (surrogate - teacher) and dataset-level 95% CIs.

    Returns:
        paired_df: long DataFrame of paired differences per (dataset, model, surrogate)
        dataset_mean_df: dataset-level average paired gap across retained teachers (N=70)
        summary_df: tidy summary statistics and 95% bootstrap/t CIs for each teacher
            model, for ``global_dataset_mean`` (per-dataset mean across teachers),
            and for ``global_macro_avg`` (equal-weight mean across the 6 teacher
            models with dataset-cluster bootstrap 95% CI).
    """
    surrogates = list(surrogates)
    model_order = list(model_order)

    surr_sub = perf_df.loc[
        perf_df["surrogate"].isin(surrogates) & perf_df["model"].isin(model_order),
        ["dataset", "model", "surrogate", metric],
    ].copy()
    base_sub = baseline_df.loc[
        baseline_df["model"].isin(model_order),
        ["dataset", "model", metric],
    ].rename(columns={metric: f"baseline_{metric}"})

    paired_df = surr_sub.merge(
        base_sub,
        on=["dataset", "model"],
        how="inner",
        validate="many_to_one",
    )
    paired_df[metric] = pd.to_numeric(paired_df[metric], errors="coerce")
    paired_df[f"baseline_{metric}"] = pd.to_numeric(paired_df[f"baseline_{metric}"], errors="coerce")
    paired_df = paired_df.loc[
        np.isfinite(paired_df[metric]) & np.isfinite(paired_df[f"baseline_{metric}"])
    ].copy()
    paired_df["delta"] = paired_df[metric] - paired_df[f"baseline_{metric}"]

    # Restrict to complete (dataset, model) blocks where all target surrogates exist
    counts = paired_df.groupby(["dataset", "model"])["surrogate"].nunique()
    complete_blocks = counts.loc[counts.eq(len(surrogates))].reset_index()[["dataset", "model"]]
    paired_df = paired_df.merge(complete_blocks, on=["dataset", "model"], how="inner")

    dataset_mean_df = (
        paired_df.groupby(["dataset", "surrogate"], as_index=False)
        .agg(
            delta=("delta", "mean"),
            n_models=("model", "nunique"),
        )
    )

    def _summarize_1d(scope_name, surrogate_name, vals, ci_method="BCa"):
        arr = np.asarray(vals, dtype=float)
        arr = arr[np.isfinite(arr)]
        n = int(arr.size)
        mean_val = float(np.mean(arr))
        std_val = float(np.std(arr, ddof=1)) if n > 1 else 0.0
        se_val = std_val / np.sqrt(n) if n > 1 else 0.0
        t_crit = float(t_dist.ppf(0.5 + confidence_level / 2.0, df=n - 1)) if n > 1 else np.nan
        ci_t_low = mean_val - t_crit * se_val if n > 1 else mean_val
        ci_t_high = mean_val + t_crit * se_val if n > 1 else mean_val
        ci_low, ci_high = _bootstrap_mean_ci(
            arr,
            confidence_level=confidence_level,
            n_resamples=n_resamples,
            seed=seed,
        )
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        return {
            "scope": scope_name,
            "surrogate": surrogate_name,
            "n_datasets": n,
            "mean_gap": mean_val,
            "ci_low_95": ci_low,
            "ci_high_95": ci_high,
            "ci_method": ci_method,
            "se": se_val,
            "std": std_val,
            "ci_t_low_95": ci_t_low,
            "ci_t_high_95": ci_t_high,
            "median_gap": float(med),
            "q25": float(q25),
            "q75": float(q75),
            "iqr": float(q75 - q25),
            "min_gap": float(np.min(arr)),
            "max_gap": float(np.max(arr)),
            "pct_ge_teacher": float(100.0 * np.mean(np.round(arr, 12) >= 0.0)),
            "pct_within_005": float(100.0 * np.mean(np.round(arr, 12) >= -0.05)),
            "ci_crosses_zero": bool(ci_low <= 0.0 <= ci_high),
        }

    summary_rows = []

    # 1. Per teacher model
    for model_name in model_order:
        m_df = paired_df.loc[paired_df["model"].eq(model_name)]
        for surrogate in surrogates:
            vals = m_df.loc[m_df["surrogate"].eq(surrogate), "delta"].to_numpy(dtype=float)
            summary_rows.append(_summarize_1d(model_name, surrogate, vals, ci_method="BCa_dataset"))

    # 2. Global dataset-level average (N=70 independent datasets)
    for surrogate in surrogates:
        vals = dataset_mean_df.loc[dataset_mean_df["surrogate"].eq(surrogate), "delta"].to_numpy(dtype=float)
        summary_rows.append(_summarize_1d("global_dataset_mean", surrogate, vals, ci_method="BCa_dataset"))

    # 3. Global macro-average across the 6 teacher rows (cluster bootstrap over datasets)
    all_datasets = sorted(paired_df["dataset"].unique())
    n_ds = len(all_datasets)
    rng = np.random.default_rng(seed)
    boot_indices = rng.integers(0, n_ds, size=(n_resamples, n_ds))
    alpha_tail = 100.0 * (1.0 - confidence_level) / 2.0

    for surrogate in surrogates:
        sub = paired_df.loc[paired_df["surrogate"].eq(surrogate)]
        piv = (
            sub.pivot(index="dataset", columns="model", values="delta")
            .reindex(index=all_datasets, columns=model_order)
            .to_numpy(dtype=float)
        )
        macro_mean = float(np.nanmean(np.nanmean(piv, axis=0)))
        boot_means = np.empty(n_resamples, dtype=float)
        for b in range(n_resamples):
            sample = piv[boot_indices[b]]
            boot_means[b] = np.nanmean(np.nanmean(sample, axis=0))
        ci_low, ci_high = np.percentile(boot_means, [alpha_tail, 100.0 - alpha_tail])
        ds_vals = dataset_mean_df.loc[dataset_mean_df["surrogate"].eq(surrogate), "delta"].to_numpy(dtype=float)
        q25, med, q75 = np.percentile(ds_vals, [25, 50, 75])
        boot_se = float(np.std(boot_means, ddof=1))

        summary_rows.append({
            "scope": "global_macro_avg",
            "surrogate": surrogate,
            "n_datasets": n_ds,
            "mean_gap": macro_mean,
            "ci_low_95": float(ci_low),
            "ci_high_95": float(ci_high),
            "ci_method": "cluster_bootstrap_dataset",
            "se": boot_se,
            "std": float(np.std(ds_vals, ddof=1)),
            "ci_t_low_95": float(macro_mean - 1.96 * boot_se),
            "ci_t_high_95": float(macro_mean + 1.96 * boot_se),
            "median_gap": float(med),
            "q25": float(q25),
            "q75": float(q75),
            "iqr": float(q75 - q25),
            "min_gap": float(np.min(ds_vals)),
            "max_gap": float(np.max(ds_vals)),
            "pct_ge_teacher": float(100.0 * np.mean(np.round(ds_vals, 12) >= 0.0)),
            "pct_within_005": float(100.0 * np.mean(np.round(ds_vals, 12) >= -0.05)),
            "ci_crosses_zero": bool(ci_low <= 0.0 <= ci_high),
        })

    summary_df = pd.DataFrame(summary_rows)
    return paired_df, dataset_mean_df, summary_df


def compute_reference_vs_comparators_summary(
    df,
    metric,
    reference,
    comparators,
    all_surrogates,
    model_order,
    pairwise_df,
    scope="global",
    scale=100.0,
    n_resamples=10000,
    confidence_level=0.95,
    seed=42,
):
    """Build a paired comparison summary of ``reference - comparator`` with
    dataset-level BCa bootstrap 95% CIs and Holm-adjusted p-values pulled from
    the full all-pairs ``pairwise_df`` family.
    """
    scores = _build_complete_block_matrix(
        df=df,
        metric=metric,
        methods=list(all_surrogates),
        model_order=model_order,
        scope=scope,
        require_all_models=False,
    )
    pw_scope = pairwise_df.loc[pairwise_df["scope"].eq(scope)]
    ref_vals = scores[reference].to_numpy(dtype=float)

    rows = []
    for comp in comparators:
        comp_vals = scores[comp].to_numpy(dtype=float)
        stats = _wilcoxon_pair_stats(ref_vals, comp_vals)
        diffs = np.round(ref_vals - comp_vals, 12)
        ci_low, ci_high = _bootstrap_mean_ci(
            diffs,
            confidence_level=confidence_level,
            n_resamples=n_resamples,
            seed=seed,
        )

        # Pull exact Holm-adjusted p-value from the full pairwise test family
        match = pw_scope.loc[
            (pw_scope["method_a"].eq(reference) & pw_scope["method_b"].eq(comp))
            | (pw_scope["method_a"].eq(comp) & pw_scope["method_b"].eq(reference))
        ]
        p_holm = float(match["p_holm"].iloc[0]) if not match.empty else float(stats["p_raw"])

        rows.append({
            "scope": scope,
            "metric": metric,
            "reference": reference,
            "comparator": comp,
            "n_datasets": stats["n_datasets"],
            "mean_diff": stats["mean_diff"] * scale,
            "ci_low_95": ci_low * scale,
            "ci_high_95": ci_high * scale,
            "median_diff": stats["median_diff"] * scale,
            "wins_ref": stats["wins_a"],
            "ties": stats["ties"],
            "losses_ref": stats["wins_b"],
            "rank_biserial_r": stats["rank_biserial_r"],
            "p_raw": stats["p_raw"],
            "p_holm": p_holm,
            "significant_holm_05": bool(p_holm < 0.05),
        })

    return pd.DataFrame(rows)


def compute_zone_degradation_stats(
    zone_df,
    surrogates,
    model_order,
    n_resamples=10000,
    confidence_level=0.95,
    seed=42,
):
    """Compute dataset-level zone fidelity means, 95% BCa CIs per zone, and
    paired Zone 4 - Zone 0 shift statistics (Wilcoxon signed-rank + Holm).

    Scores are first averaged across retained black-box models per dataset
    (restricting to complete (dataset, model) blocks across ``surrogates``)
    so that each dataset forms one independent block (N=70).
    """
    zones = [f"zone_{i}" for i in range(5)]
    surrogates = list(surrogates)
    model_order = list(model_order)

    sub = zone_df.loc[
        zone_df["surrogate"].isin(surrogates) & zone_df["model"].isin(model_order),
        ["dataset", "model", "surrogate", *zones],
    ].copy()
    for z in zones:
        sub[z] = pd.to_numeric(sub[z], errors="coerce")
    sub = sub.loc[np.isfinite(sub[zones].to_numpy(dtype=float)).all(axis=1)].copy()

    # Keep complete (dataset, model) blocks where all surrogates exist
    counts = sub.groupby(["dataset", "model"])["surrogate"].nunique()
    complete_blocks = counts.loc[counts.eq(len(surrogates))].reset_index()[["dataset", "model"]]
    sub = sub.merge(complete_blocks, on=["dataset", "model"], how="inner")

    # Dataset-level average across retained baselines (independent blocks)
    ds_zone_df = sub.groupby(["dataset", "surrogate"], as_index=False)[zones].mean()
    ds_zone_df["delta_z4_z0_pp"] = 100.0 * (ds_zone_df["zone_4"] - ds_zone_df["zone_0"])

    # Per-zone dataset-level mean + 95% BCa CI for plotting trajectories
    curve_rows = []
    for surr in surrogates:
        s_df = ds_zone_df.loc[ds_zone_df["surrogate"].eq(surr)]
        for z_idx, z_col in enumerate(zones):
            vals = s_df[z_col].to_numpy(dtype=float)
            ci_lo, ci_hi = _bootstrap_mean_ci(
                vals, confidence_level=confidence_level, n_resamples=n_resamples, seed=seed
            )
            curve_rows.append({
                "surrogate": surr,
                "zone": z_idx,
                "n_datasets": int(vals.size),
                "mean": float(np.mean(vals)),
                "ci_low_95": ci_lo,
                "ci_high_95": ci_hi,
                "median": float(np.median(vals)),
                "q25": float(np.percentile(vals, 25)),
                "q75": float(np.percentile(vals, 75)),
            })
    zone_curve_df = pd.DataFrame(curve_rows)

    # Paired Zone 4 - Zone 0 shift summary per surrogate
    summary_rows = []
    for surr in surrogates:
        s_df = ds_zone_df.loc[ds_zone_df["surrogate"].eq(surr)]
        z0 = s_df["zone_0"].to_numpy(dtype=float)
        z4 = s_df["zone_4"].to_numpy(dtype=float)
        stats = _wilcoxon_pair_stats(z4, z0)
        delta_pp = 100.0 * np.round(z4 - z0, 12)
        ci_lo, ci_hi = _bootstrap_mean_ci(
            delta_pp, confidence_level=confidence_level, n_resamples=n_resamples, seed=seed
        )
        summary_rows.append({
            "surrogate": surr,
            "n_datasets": stats["n_datasets"],
            "zone_0_mean": float(np.mean(z0)),
            "zone_1_mean": float(s_df["zone_1"].mean()),
            "zone_2_mean": float(s_df["zone_2"].mean()),
            "zone_3_mean": float(s_df["zone_3"].mean()),
            "zone_4_mean": float(np.mean(z4)),
            "mean_delta_pp": 100.0 * stats["mean_diff"],
            "ci_low_95_pp": ci_lo,
            "ci_high_95_pp": ci_hi,
            "median_delta_pp": 100.0 * stats["median_diff"],
            "pct_degraded": float(100.0 * np.mean(delta_pp < 0.0)),
            "pct_improved": float(100.0 * np.mean(delta_pp > 0.0)),
            "wins_z4": stats["wins_a"],
            "ties": stats["ties"],
            "losses_z4": stats["wins_b"],
            "rank_biserial_r": stats["rank_biserial_r"],
            "p_raw": stats["p_raw"],
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df["p_holm"] = holm_bonferroni_adjust(summary_df["p_raw"].to_numpy())
    summary_df["significant_holm_05"] = summary_df["p_holm"] < 0.05

    # Per-model Zone 4 - Zone 0 mean delta (pp) matrix + global row
    sub["delta_z4_z0_pp"] = 100.0 * (sub["zone_4"] - sub["zone_0"])
    per_model_drop_df = (
        sub.groupby(["model", "surrogate"])["delta_z4_z0_pp"]
        .mean()
        .unstack()
        .reindex(index=model_order, columns=surrogates)
    )
    per_model_drop_df.loc["global"] = (
        summary_df.set_index("surrogate").reindex(surrogates)["mean_delta_pp"]
    )

    return ds_zone_df, zone_curve_df, summary_df, per_model_drop_df



