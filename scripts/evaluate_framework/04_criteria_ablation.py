"""
    Controlled splitting-criterion ablation study for DECODE (ClassificationTreeNumba).

    Compares all 10 canonical OptDECODE impurity criteria (2 Hard, 5 Soft, 3 Hybrid)
    under strictly identical fixed neutral tree-building constraints across datasets,
    seeds, and black-box teacher models, plus post-hoc depth-pruned trees (depths 3 and 5).

    Evaluation suites (skipping zone fidelity to minimize I/O):
        - real_perf_metrics.csv   (real test performance & fit_time)
        - real_xai_metrics.csv    (real test fidelity, correctness, kappa, jaccard)
        - sobol_xai_metrics.csv   (Sobol domain fidelity, kappa, jaccard)
        - neighbour_fid_metrics.csv (decision-boundary neighbourhood fidelity, kappa, jaccard)
        - complexity_metrics.csv  (internal nodes, leaves, total nodes, max depth, avg rule length)
        - counters.json           (timeout/error tracking compatible with aux_functions.py)
        - run_config.yaml         (exact fixed constraints recorded for reproducibility)

    Examples:
        python scripts/evaluate_framework/04_criteria_ablation.py -s 5 -d iris -m rf
        python scripts/evaluate_framework/04_criteria_ablation.py -s 5 -d all --skip-existing
        python scripts/evaluate_framework/04_criteria_ablation.py -s 5 -d iris --max-depth 10 --output-dir results/criteria_ablation_d10
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tqdm
import yaml
from munch import Munch

from decode import ClassificationTreeNumba
from decode_comparison.eval import (
    compute_boundary_indices,
    neighbour_fidelity_test,
    performance_test,
    xai_test,
)
from decode_comparison.tree_surrogates.fit_surrogates import extract_complexity_info
from decode_comparison.utils import (
    batch_predict,
    file_lock,
    get_logger,
    get_or_predict,
    handle_args,
    load_bb_model,
    load_configs,
    load_ds_info,
    load_processed_data,
    load_scaler,
    record_pipeline_failure,
    reset_csv,
    safe_makedirs,
    scale_data,
    set_global_seed,
    transform_synth_datasets,
    upsert_csv_rows,
)

warnings.filterwarnings("ignore", module="sklearn")

###############################################################################
######################## CANONICAL SPLITTING CRITERIA #########################
###############################################################################

# Matches OptDECODE.generate_hyperparams in src/decode_comparison/opt/decode_opt.py
CRITERIA_REGISTRY: dict[str, dict[str, Any]] = {
    # Hard-label criteria (2)
    "gini": {"value": "gini", "family": "hard"},
    "log_loss": {"value": "log_loss", "family": "hard"},
    # Soft-label criteria (5)
    "soft_gini": {"value": "soft_gini", "family": "soft"},
    "soft_log_loss": {"value": "soft_log_loss", "family": "soft"},
    "mutual_info": {"value": "mutual_info", "family": "soft"},
    "js": {"value": "js", "family": "soft"},
    "brier": {"value": "brier", "family": "soft"},
    # Hybrid hard+soft criteria (3)
    "gini+js": {"value": ("gini", "js"), "family": "hybrid"},
    "gini+mutual_info": {"value": ("gini", "mutual_info"), "family": "hybrid"},
    "gini+brier": {"value": ("gini", "brier"), "family": "hybrid"},
}

CANONICAL_CRITERIA_ORDER: list[str] = list(CRITERIA_REGISTRY.keys())


def variant_name(crit_key: str, prune_depth: int | None = None) -> str:
    """Return canonical surrogate identifier for CSVs and counters.json."""
    if prune_depth is None:
        return crit_key
    return f"{crit_key}__pruned_{prune_depth}"


def all_variants_for_criteria(criteria_keys: list[str], prune_depths: list[int]) -> list[str]:
    """Expand criteria list into full + pruned surrogate variant identifiers."""
    variants = []
    for crit_key in criteria_keys:
        variants.append(variant_name(crit_key, None))
        for d in prune_depths:
            variants.append(variant_name(crit_key, d))
    return variants


###############################################################################
############################ CLI ARGUMENT PARSING #############################
###############################################################################


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Controlled DECODE splitting-criterion ablation with fixed neutral building constraints."
    )
    parser.add_argument("-s", "--seed", type=int, required=True, help="Seed for reproducibility")
    parser.add_argument(
        "-d", "--dataset", nargs="+", default=["all"], type=str,
        help="Dataset name(s) or 'all' (default: all)",
    )
    parser.add_argument(
        "-m", "--model", nargs="+", default=["all"], type=str,
        help="Black-box model name(s) or 'all' (default: all)",
    )
    parser.add_argument(
        "-c", "--criteria", nargs="+", default=["all"], type=str,
        help=f"Criteria key(s) or 'all'. Valid keys: {', '.join(CANONICAL_CRITERIA_ORDER)}",
    )
    # Fixed neutral building constraints
    parser.add_argument("--max-depth", type=int, default=7, help="Fixed max_depth for parent trees (default: 7)")
    parser.add_argument(
        "--prune-depths", nargs="*", type=int, default=[3, 5],
        help="Post-hoc pruning depths to evaluate on each fitted tree (default: 3 5)",
    )
    parser.add_argument("--imp-threshold", type=float, default=1e-5, help="Fixed imp_threshold (default: 1e-5)")
    parser.add_argument(
        "--min-impurity-decrease", type=float, default=1e-5,
        help="Fixed min_impurity_decrease (default: 1e-5)",
    )
    parser.add_argument("--min-samples-split", type=int, default=2, help="Fixed min_samples_split (default: 2)")
    parser.add_argument(
        "--alpha", type=float, default=0.5,
        help="Fixed weighting alpha for hybrid criteria (default: 0.5)",
    )
    parser.add_argument(
        "--no-adaptive", action="store_true",
        help="Disable adaptive quantile refinement (default: adaptive=True across all criteria)",
    )
    parser.add_argument(
        "--n-steps", type=str, default="auto",
        help="Candidate split step count passed to DECODE (default: 'auto')",
    )
    # Execution, I/O, and resumability
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Base output directory (default: <results>/criteria_ablation)",
    )
    parser.add_argument(
        "--timeout", type=int, default=0,
        help="Optional per-fit subprocess timeout in seconds (0 = fast in-process fitting, default: 0)",
    )
    parser.add_argument(
        "-o", "--overwrite", action="store_true",
        help="Overwrite existing ablation CSVs and counters for this seed",
    )
    parser.add_argument(
        "--skip-existing", action="store_true",
        help="Skip (dataset, model, criterium) combinations already present in real_perf_metrics.csv",
    )
    return parser.parse_args()


def resolve_criteria(raw_criteria: list[str]) -> list[str]:
    if raw_criteria == ["all"]:
        return list(CANONICAL_CRITERIA_ORDER)
    resolved = []
    for key in raw_criteria:
        if key not in CRITERIA_REGISTRY:
            raise ValueError(
                f"Unknown criterion {key!r}. Valid options: {CANONICAL_CRITERIA_ORDER}"
            )
        if key not in resolved:
            resolved.append(key)
    return resolved


###############################################################################
######################## CONCURRENCY-SAFE COUNTERS I/O ########################
###############################################################################


def save_counters(counters: dict, json_path: str) -> None:
    """Atomically persist counters to disk (caller holds file_lock)."""
    safe_makedirs(os.path.dirname(os.path.abspath(json_path)))
    tmp_path = f"{json_path}.{os.getpid()}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(counters, f, indent=4)
    os.replace(tmp_path, json_path)


def _ensure_counter_schema(counters: dict, models: list[str], variants: list[str]) -> dict:
    counters.setdefault("details", {})
    for counter_type in ("timeout", "error"):
        counters.setdefault(counter_type, {})
        counters["details"].setdefault(counter_type, {})
        for model in models:
            counters[counter_type].setdefault(model, {})
            counters["details"][counter_type].setdefault(model, {})
            for surr in variants:
                counters[counter_type][model].setdefault(surr, 0)
                tracked = counters["details"][counter_type][model].setdefault(surr, [])
                counters["details"][counter_type][model][surr] = sorted(set(tracked))
    return counters


def handle_counters(
    json_path: str,
    overwrite_flag: bool,
    models: list[str],
    variants: list[str],
    logger,
) -> dict:
    """Load existing counters or initialize fresh schema under a process-safe file lock."""
    with file_lock(f"{json_path}.lock"):
        if not overwrite_flag and os.path.exists(json_path):
            logger.info(f"Loading existing counters from {json_path}.")
            with open(json_path, "r", encoding="utf-8") as f:
                counters = json.load(f)
        else:
            logger.info(f"Creating new counters at {json_path}.")
            counters = {
                "timeout": {},
                "error": {},
                "details": {"timeout": {}, "error": {}},
            }
        counters = _ensure_counter_schema(counters, models=models, variants=variants)
        save_counters(counters, json_path)
    return counters


def update_counters(
    counters: dict,
    json_path: str,
    dataset: str,
    model: str,
    surrogates: list[str],
    status: str,
) -> None:
    """Concurrency-safe update of timeout/error counters for (dataset, model, surrogates)."""
    if status not in ("success", "timeout", "error"):
        raise ValueError(f"Unsupported counter status: {status}")

    with file_lock(f"{json_path}.lock"):
        if os.path.exists(json_path):
            with open(json_path, "r", encoding="utf-8") as f:
                disk_counters = json.load(f)
        else:
            disk_counters = counters

        disk_counters.setdefault("details", {})
        for counter_type in ("timeout", "error"):
            disk_counters.setdefault(counter_type, {}).setdefault(model, {})
            disk_counters["details"].setdefault(counter_type, {}).setdefault(model, {})

        for surr in surrogates:
            for counter_type in ("timeout", "error"):
                disk_counters[counter_type][model].setdefault(surr, 0)
                tracked = disk_counters["details"][counter_type][model].setdefault(surr, [])
                was_present = dataset in tracked
                should_be_present = status == counter_type

                if should_be_present and not was_present:
                    tracked.append(dataset)
                    tracked.sort()
                    disk_counters[counter_type][model][surr] += 1
                elif was_present and not should_be_present:
                    tracked.remove(dataset)
                    disk_counters[counter_type][model][surr] = max(
                        0, disk_counters[counter_type][model][surr] - 1
                    )

        save_counters(disk_counters, json_path)
        counters.clear()
        counters.update(disk_counters)


def load_existing_done_set(csv_path: str, dataset: str) -> set[tuple[str, str]]:
    """
    Read existing (model, surrogate) pairs for a specific `dataset` once under lock.
    Safe when parallel workers process disjoint datasets concurrently.
    """
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        return set()
    try:
        with file_lock(f"{csv_path}.lock"):
            if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
                return set()
            df = pd.read_csv(csv_path, usecols=["dataset", "model", "surrogate"])
    except Exception:
        return set()

    if df.empty:
        return set()
    sub = df.loc[df["dataset"].astype(str) == str(dataset)]
    return set(zip(sub["model"].astype(str), sub["surrogate"].astype(str)))


def persist_run_config(results_path: str, config_payload: dict) -> None:
    """Persist fixed ablation constraints once per seed directory (lock-protected)."""
    cfg_path = os.path.join(results_path, "run_config.yaml")
    with file_lock(f"{cfg_path}.lock"):
        tmp_path = f"{cfg_path}.{os.getpid()}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(config_payload, f, sort_keys=False)
        os.replace(tmp_path, cfg_path)


###############################################################################
######################## FITTING & OPTIONAL TIMEOUT ###########################
###############################################################################


def _fit_decode_single(
    bb_model,
    trainX: np.ndarray,
    bb_preds: np.ndarray,
    bb_probs: np.ndarray,
    scaler,
    ds_info,
    seed: int,
    fit_kwargs: dict[str, Any],
) -> tuple[ClassificationTreeNumba, float]:
    """Instantiate and fit a fresh ClassificationTreeNumba with the given kwargs."""
    t0 = time.perf_counter()
    tree = ClassificationTreeNumba(
        model=bb_model,
        scalerX=scaler,
        dataset=trainX,
        targets=bb_preds,
        target_probs=bb_probs,
        feature_types=ds_info.feature_types,
        feature_names=ds_info.feature_names,
        seed=seed,
        use_logging=False,
    )
    tree.fit(**fit_kwargs)
    fit_time = time.perf_counter() - t0
    return tree, fit_time


def _subprocess_worker(args, kwargs, connection) -> None:
    try:
        result = _fit_decode_single(*args, **kwargs)
        connection.send(("success", result))
    except Exception:
        connection.send(("error", traceback.format_exc()))
    finally:
        connection.close()


def fit_decode_with_optional_timeout(
    timeout: int,
    **kwargs,
) -> tuple[str, Any]:
    """Fit DECODE in-process (when timeout <= 0) or inside a spawned timeout process."""
    if timeout <= 0:
        try:
            return "success", _fit_decode_single(**kwargs)
        except Exception:
            return "error", traceback.format_exc()

    context = mp.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    process = context.Process(target=_subprocess_worker, args=((), kwargs, child))
    process.start()
    child.close()

    try:
        if parent.poll(timeout):
            try:
                status, value = parent.recv()
            except EOFError:
                process.join(timeout=1)
                return "error", f"Worker closed pipe unexpectedly (exitcode={process.exitcode})"
            process.join()
            return status, value

        process.terminate()
        process.join(timeout=5)
        if process.is_alive():
            process.kill()
            process.join()
        return "timeout", None
    finally:
        parent.close()


def warmup_numba_kernels(
    bb_model,
    ess_X: np.ndarray,
    ess_preds: np.ndarray,
    ess_probs: np.ndarray,
    scaler,
    ds_info,
    seed: int,
    criteria_keys: list[str],
    adaptive: bool,
    alpha: float,
    logger,
) -> bool:
    """
    Trigger Numba JIT compilation once per worker process on a tiny <=64-row subset
    so recorded `fit_time` reflects true tree construction rather than 1st-call JIT.
    Returns True if warmup succeeded.
    """
    unique_classes = np.unique(ess_preds)
    if len(unique_classes) < 2 or len(ess_X) < 4:
        return False

    # Select up to 64 balanced samples across classes
    per_class = max(2, 64 // len(unique_classes))
    idx_parts = []
    for cls in unique_classes:
        cls_idx = np.flatnonzero(ess_preds == cls)
        idx_parts.append(cls_idx[:per_class])
    idx = np.concatenate(idx_parts)[:64]

    try:
        for crit_key in criteria_keys:
            spec = CRITERIA_REGISTRY[crit_key]
            crit_val = spec["value"]
            tree = ClassificationTreeNumba(
                model=bb_model,
                scalerX=scaler,
                dataset=ess_X[idx],
                targets=ess_preds[idx],
                target_probs=ess_probs[idx],
                feature_types=ds_info.feature_types,
                feature_names=ds_info.feature_names,
                seed=seed,
                use_logging=False,
            )
            tree.fit(
                max_depth=2,
                criterium=crit_val,
                adaptive=adaptive,
                n_steps="auto",
                min_samples_split=2,
                min_impurity_decrease=1e-5,
                imp_threshold=1e-5,
                class_weights=None,
                alpha=alpha if isinstance(crit_val, tuple) else None,
            )
        logger.debug(f"Completed Numba JIT warmup for {len(criteria_keys)} criteria.")
        return True
    except Exception as e:
        logger.debug(f"Numba JIT warmup skipped/partial: {e}")
        return False


###############################################################################
############################# EVALUATION HELPER ###############################
###############################################################################


def evaluate_tree_variant(
    tree: ClassificationTreeNumba,
    ds_name: str,
    model_name: str,
    crit_key: str,
    family: str,
    depth_regime: str,
    target_depth: int,
    alpha_val: float | None,
    fit_time: float,
    testX: np.ndarray,
    testY: np.ndarray,
    bb_model_test_preds: np.ndarray,
    sobol_dataset: np.ndarray,
    bb_model_sobol_preds: np.ndarray,
    scaler,
    ds_info,
    cat_feature_mask: np.ndarray,
    boundary_idx: np.ndarray,
) -> dict[str, pd.DataFrame]:
    """Evaluate a fitted (or pruned) DECODE tree on Real, Sobol, Boundary, and Complexity suites."""
    surr_id = variant_name(crit_key, None if depth_regime == "full" else target_depth)

    real_surr_preds = batch_predict(model=tree, X=testX, batch_size=5000)
    sobol_surr_preds = batch_predict(model=tree, X=sobol_dataset, batch_size=5000)

    # Standard benchmark metrics (matching 02_overall_testing.py)
    real_perf_metrics = performance_test(y_true=testY, y_pred=real_surr_preds)
    real_xai_metrics = xai_test(
        y_true=testY,
        y_pred=bb_model_test_preds,
        surr_pred=real_surr_preds,
        n_classes=ds_info.n_classes,
    )
    sobol_xai_metrics = xai_test(
        y_true=bb_model_sobol_preds,
        y_pred=bb_model_sobol_preds,
        surr_pred=sobol_surr_preds,
        n_classes=ds_info.n_classes,
    )
    neighbour_fid_metrics = neighbour_fidelity_test(
        synth_ds=sobol_dataset,
        scaler=scaler,
        synth_bb_preds=bb_model_sobol_preds,
        synth_surrogate_preds=sobol_surr_preds,
        ds_info=ds_info,
        cat_feature_mask=cat_feature_mask,
        min_proportion=0.2,
        precomputed_boundary_idx=boundary_idx,
        n_neighbors=10,
    )

    # Full-precision fidelity columns prevent artificial 3-decimal rounding ties on 25k-row Sobol sets
    real_xai_metrics["fidelity_exact"] = (
        float(np.mean(real_surr_preds == bb_model_test_preds)) if len(bb_model_test_preds) > 0 else np.nan
    )
    sobol_xai_metrics["fidelity_exact"] = (
        float(np.mean(sobol_surr_preds == bb_model_sobol_preds)) if len(bb_model_sobol_preds) > 0 else np.nan
    )
    neighbour_fid_metrics["fidelity_exact"] = (
        float(np.mean(sobol_surr_preds[boundary_idx] == bb_model_sobol_preds[boundary_idx]))
        if len(boundary_idx) > 0
        else np.nan
    )

    # NOTE: extract_complexity_info dispatches on `'decode' in surr_model_name.lower()`
    complexity_info = extract_complexity_info(surr_model_name="decode_ablation", surr_model=tree)

    meta = {
        "dataset": ds_name,
        "model": model_name,
        "surrogate": surr_id,
        "criterium": crit_key,
        "family": family,
        "depth_regime": depth_regime,
        "target_depth": int(target_depth),
        "alpha": np.nan if alpha_val is None else float(alpha_val),
    }

    real_perf_row = {**meta, **real_perf_metrics, "fit_time": float(fit_time)}
    real_xai_row = {**meta, **real_xai_metrics}
    sobol_xai_row = {**meta, **sobol_xai_metrics}
    neighbour_fid_row = {**meta, **neighbour_fid_metrics}
    complexity_row = {**meta, **complexity_info}

    return {
        "real_perf": pd.DataFrame([real_perf_row]),
        "real_xai": pd.DataFrame([real_xai_row]),
        "sobol_xai": pd.DataFrame([sobol_xai_row]),
        "neighbour_fid": pd.DataFrame([neighbour_fid_row]),
        "complexity": pd.DataFrame([complexity_row]),
    }


###############################################################################
#################################### MAIN #####################################
###############################################################################


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)

    configs = load_configs()
    log_dir = os.path.join(configs.folders.logs, "evaluate_framework")
    safe_makedirs(log_dir)
    logger = get_logger(__file__, logs_dir=log_dir)

    args = handle_args(args=args, configs=configs)
    criteria_keys = resolve_criteria(args.criteria)

    # Keep only valid prune depths strictly smaller than max_depth
    prune_depths = sorted({int(d) for d in (args.prune_depths or []) if 0 < int(d) < args.max_depth})
    adaptive = not args.no_adaptive
    n_steps: Any = int(args.n_steps) if str(args.n_steps).isdigit() else args.n_steps

    base_out_dir = (
        args.output_dir
        if args.output_dir is not None
        else os.path.join(configs.folders.results, "criteria_ablation")
    )
    results_path = os.path.join(base_out_dir, f"seed_{args.seed}")
    safe_makedirs(results_path)

    # Record fixed building constraints for reproducibility
    persist_run_config(
        results_path,
        {
            "seed": int(args.seed),
            "criteria": criteria_keys,
            "fixed_constraints": {
                "max_depth": int(args.max_depth),
                "prune_depths": prune_depths,
                "imp_threshold": float(args.imp_threshold),
                "min_impurity_decrease": float(args.min_impurity_decrease),
                "min_samples_split": int(args.min_samples_split),
                "alpha": float(args.alpha),
                "adaptive": bool(adaptive),
                "n_steps": n_steps,
                "class_weights": None,
            },
            "evaluation_suites": [
                "real_perf_metrics.csv",
                "real_xai_metrics.csv",
                "sobol_xai_metrics.csv",
                "neighbour_fid_metrics.csv",
                "complexity_metrics.csv",
            ],
        },
    )

    with open(os.path.join(configs.folders.data, "require_encoding.yaml"), "r", encoding="utf-8") as f:
        require_encoding_ds_list = Munch.fromDict(yaml.safe_load(f))

    csv_paths = {
        "real_perf": os.path.join(results_path, "real_perf_metrics.csv"),
        "real_xai": os.path.join(results_path, "real_xai_metrics.csv"),
        "sobol_xai": os.path.join(results_path, "sobol_xai_metrics.csv"),
        "neighbour_fid": os.path.join(results_path, "neighbour_fid_metrics.csv"),
        "complexity": os.path.join(results_path, "complexity_metrics.csv"),
    }

    if args.overwrite:
        for p in csv_paths.values():
            reset_csv(p)

    all_variants = all_variants_for_criteria(criteria_keys, prune_depths)
    counters_path = os.path.join(results_path, "counters.json")
    counters = handle_counters(
        json_path=counters_path,
        overwrite_flag=args.overwrite,
        models=args.model,
        variants=all_variants,
        logger=logger,
    )

    logger.info(
        f"Starting DECODE criteria ablation | seed={args.seed} | datasets={len(args.dataset)} | "
        f"models={len(args.model)} | criteria={len(criteria_keys)} | max_depth={args.max_depth} | "
        f"prune_depths={prune_depths} | imp_threshold={args.imp_threshold} | "
        f"min_impurity_decrease={args.min_impurity_decrease} | min_samples_split={args.min_samples_split} | "
        f"alpha={args.alpha} | adaptive={adaptive} | timeout={args.timeout}"
    )

    numba_warmed_up = False
    failed_datasets = []

    for ds_name in tqdm.tqdm(args.dataset, desc=f"Criteria ablation (seed {args.seed})"):

        existing_done = (
            load_existing_done_set(csv_paths["real_perf"], ds_name)
            if (args.skip_existing and not args.overwrite)
            else set()
        )

        def _criterion_done(model_name: str, crit_key: str) -> bool:
            required = [variant_name(crit_key, None)] + [
                variant_name(crit_key, d) for d in prune_depths
            ]
            return all((model_name, s) in existing_done for s in required)

        if args.skip_existing and not args.overwrite:
            if all(_criterion_done(m, c) for m in args.model for c in criteria_keys):
                logger.info(
                    f"All criteria ablation results already exist for dataset={ds_name} (seed={args.seed}); skipping."
                )
                continue

        ###################################################################
        ######################## LOAD DATASET & AE ########################
        ###################################################################

        ae = None
        decoder = None
        require_encoding = ds_name in require_encoding_ds_list
        try:
            _, _, _, _, testX, testY = load_processed_data(
                ds_name=ds_name, seed=args.seed, data_path=configs.folders.data
            )
            data_dir = os.path.join(configs.folders.data, ds_name, f"seed_{args.seed}")
            ess_fit_dataset_aux = np.load(
                os.path.join(data_dir, "ess_fit_dataset.npy"), allow_pickle=True
            )
            sobol_dataset_aux = np.load(
                os.path.join(data_dir, "sobol_dataset.npy"), allow_pickle=True
            )

            scaler = load_scaler(ds_name=ds_name, seed=args.seed, data_path=configs.folders.data)
            ds_info = load_ds_info(ds_name=ds_name, seed=args.seed, data_path=configs.folders.data)

            if require_encoding:
                from keras.models import load_model

                ae = load_model(
                    os.path.join(configs.folders.models, ds_name, f"seed_{args.seed}", "autoencoder.keras")
                )
                decoder = ae.get_layer("decoder")

            ess_fit_dataset = transform_synth_datasets(
                synth_set=ess_fit_dataset_aux,
                ds_info=ds_info,
                scaler=scaler,
                decoder=decoder,
                require_encoding=require_encoding,
            )
            sobol_dataset = transform_synth_datasets(
                synth_set=sobol_dataset_aux,
                ds_info=ds_info,
                scaler=scaler,
                decoder=decoder,
                require_encoding=require_encoding,
            )

            testX_scaled = scale_data(testX, scaler=scaler, ds_info=ds_info)
            sobol_dataset_scaled = scale_data(sobol_dataset, scaler=scaler, ds_info=ds_info)
            ess_fit_dataset_scaled = scale_data(ess_fit_dataset, scaler=scaler, ds_info=ds_info)
            cat_feature_mask = np.asarray(ds_info.feature_types) == "C"
        except Exception as e:
            failed_datasets.append(ds_name)
            logger.exception(f"Error loading/preparing dataset {ds_name} for criteria ablation: {e}")
            record_pipeline_failure(
                script_name=os.path.basename(__file__),
                seed=args.seed,
                dataset=ds_name,
                error=repr(e),
            )
            continue
        finally:
            if ae is not None:
                del ae
            if decoder is not None:
                del decoder
            if require_encoding:
                import keras

                keras.backend.clear_session()

        ds_model_success = 0
        for model_name in tqdm.tqdm(args.model, desc=f"Models ({ds_name})", leave=False):

            if args.skip_existing and not args.overwrite:
                pending_criteria = [c for c in criteria_keys if not _criterion_done(model_name, c)]
                if not pending_criteria:
                    logger.info(
                        f"All criteria already evaluated for dataset={ds_name}, model={model_name}; skipping."
                    )
                    ds_model_success += 1
                    continue
            else:
                pending_criteria = list(criteria_keys)

            ###################################################################
            ##################### LOAD BLACK-BOX + PREDS ######################
            ###################################################################

            try:
                bb_model = load_bb_model(
                    ds_name=ds_name,
                    model_name=model_name,
                    seed=args.seed,
                    model_path=configs.folders.models,
                )
                bb_model_test_preds = get_or_predict(
                    model=bb_model,
                    model_name=model_name,
                    X=testX_scaled,
                    npz_path=os.path.join(data_dir, "test_preds.npz"),
                    proba=False,
                    batch_size=5000,
                    logger=logger,
                )
                bb_model_sobol_probs = get_or_predict(
                    model=bb_model,
                    model_name=model_name,
                    X=sobol_dataset_scaled,
                    npz_path=os.path.join(data_dir, "sobol_probs.npz"),
                    proba=True,
                    batch_size=5000,
                    logger=logger,
                )
                bb_model_ess_probs = get_or_predict(
                    model=bb_model,
                    model_name=model_name,
                    X=ess_fit_dataset_scaled,
                    npz_path=os.path.join(data_dir, "ess_fit_probs.npz"),
                    proba=True,
                    batch_size=5000,
                    logger=logger,
                )
                bb_model_sobol_preds = np.argmax(bb_model_sobol_probs, axis=1)
                bb_model_ess_preds = np.argmax(bb_model_ess_probs, axis=1)

                # Precompute boundary indices once per (dataset, black-box model)
                boundary_idx = compute_boundary_indices(
                    synth_ds=sobol_dataset,
                    scaler=scaler,
                    synth_bb_preds=bb_model_sobol_preds,
                    ds_info=ds_info,
                    cat_feature_mask=cat_feature_mask,
                    min_proportion=0.2,
                    n_neighbors=10,
                )
            except Exception as e:
                logger.exception(
                    f"Error loading/preparing black-box model {model_name} for dataset {ds_name}: {e}"
                )
                record_pipeline_failure(
                    script_name=os.path.basename(__file__),
                    seed=args.seed,
                    dataset=ds_name,
                    model=model_name,
                    error=repr(e),
                )
                continue

            ds_model_success += 1

            # Warm up Numba JIT once per process (in-process mode only)
            if args.timeout <= 0 and not numba_warmed_up:
                numba_warmed_up = warmup_numba_kernels(
                    bb_model=bb_model,
                    ess_X=ess_fit_dataset,
                    ess_preds=bb_model_ess_preds,
                    ess_probs=bb_model_ess_probs,
                    scaler=scaler,
                    ds_info=ds_info,
                    seed=args.seed,
                    criteria_keys=criteria_keys,
                    adaptive=adaptive,
                    alpha=args.alpha,
                    logger=logger,
                )

            ###################################################################
            ################ FIT & EVALUATE ACROSS CRITERIA ###################
            ###################################################################

            for crit_key in tqdm.tqdm(pending_criteria, desc=f"Criteria ({model_name})", leave=False):
                spec = CRITERIA_REGISTRY[crit_key]
                crit_val = spec["value"]
                family = spec["family"]
                alpha_val = float(args.alpha) if isinstance(crit_val, tuple) else None

                affected_variants = [variant_name(crit_key, None)] + [
                    variant_name(crit_key, d) for d in prune_depths
                ]

                fit_kwargs = {
                    "max_depth": int(args.max_depth),
                    "imp_threshold": float(args.imp_threshold),
                    "n_steps": n_steps,
                    "adaptive": bool(adaptive),
                    "min_samples_split": int(args.min_samples_split),
                    "min_impurity_decrease": float(args.min_impurity_decrease),
                    "criterium": crit_val,
                    "class_weights": None,
                    "alpha": alpha_val,
                }

                status, result = fit_decode_with_optional_timeout(
                    timeout=args.timeout,
                    bb_model=bb_model,
                    trainX=ess_fit_dataset,
                    bb_preds=bb_model_ess_preds,
                    bb_probs=bb_model_ess_probs,
                    scaler=scaler,
                    ds_info=ds_info,
                    seed=args.seed,
                    fit_kwargs=fit_kwargs,
                )

                if status == "timeout":
                    update_counters(counters, counters_path, ds_name, model_name, affected_variants, "timeout")
                    logger.warning(
                        f"Timeout fitting criterium={crit_key} on dataset={ds_name}, model={model_name}."
                    )
                    continue
                if status == "error":
                    update_counters(counters, counters_path, ds_name, model_name, affected_variants, "error")
                    logger.error(
                        f"Error fitting criterium={crit_key} on dataset={ds_name}, model={model_name}: {result}"
                    )
                    continue

                surr_model, fit_time = result
                buffered: dict[str, list[pd.DataFrame]] = {k: [] for k in csv_paths}
                succeeded_variants: list[str] = []

                # 1. Evaluate parent (full-depth) tree
                full_id = variant_name(crit_key, None)
                try:
                    full_frames = evaluate_tree_variant(
                        tree=surr_model,
                        ds_name=ds_name,
                        model_name=model_name,
                        crit_key=crit_key,
                        family=family,
                        depth_regime="full",
                        target_depth=int(args.max_depth),
                        alpha_val=alpha_val,
                        fit_time=fit_time,
                        testX=testX,
                        testY=testY,
                        bb_model_test_preds=bb_model_test_preds,
                        sobol_dataset=sobol_dataset,
                        bb_model_sobol_preds=bb_model_sobol_preds,
                        scaler=scaler,
                        ds_info=ds_info,
                        cat_feature_mask=cat_feature_mask,
                        boundary_idx=boundary_idx,
                    )
                    for k, df_row in full_frames.items():
                        buffered[k].append(df_row)
                    succeeded_variants.append(full_id)
                except Exception as e:
                    update_counters(counters, counters_path, ds_name, model_name, affected_variants, "error")
                    logger.error(
                        f"Error evaluating full tree for criterium={crit_key}, dataset={ds_name}, model={model_name}: {e}"
                    )
                    continue

                # 2. Evaluate post-hoc pruned trees (depths 3 and 5)
                for p_depth in prune_depths:
                    pruned_id = variant_name(crit_key, p_depth)
                    try:
                        pruned_tree = surr_model.prune_tree(by="depth", threshold=p_depth)
                        pruned_frames = evaluate_tree_variant(
                            tree=pruned_tree,
                            ds_name=ds_name,
                            model_name=model_name,
                            crit_key=crit_key,
                            family=family,
                            depth_regime=f"pruned_{p_depth}",
                            target_depth=int(p_depth),
                            alpha_val=alpha_val,
                            fit_time=fit_time,
                            testX=testX,
                            testY=testY,
                            bb_model_test_preds=bb_model_test_preds,
                            sobol_dataset=sobol_dataset,
                            bb_model_sobol_preds=bb_model_sobol_preds,
                            scaler=scaler,
                            ds_info=ds_info,
                            cat_feature_mask=cat_feature_mask,
                            boundary_idx=boundary_idx,
                        )
                        for k, df_row in pruned_frames.items():
                            buffered[k].append(df_row)
                        succeeded_variants.append(pruned_id)
                    except Exception as e:
                        update_counters(counters, counters_path, ds_name, model_name, [pruned_id], "error")
                        logger.error(
                            f"Error evaluating pruned_{p_depth} for criterium={crit_key}, dataset={ds_name}, model={model_name}: {e}"
                        )
                        continue

                # 3. Flush buffered rows for this (dataset, model, criterium) atomically.
                # Write real_perf LAST so it acts as a commit marker for --skip-existing.
                flush_order = ("real_xai", "sobol_xai", "neighbour_fid", "complexity", "real_perf")
                for k in flush_order:
                    rows_list = buffered[k]
                    if rows_list:
                        upsert_csv_rows(
                            csv_paths[k],
                            pd.concat(rows_list, ignore_index=True),
                            subset=["dataset", "model", "surrogate"],
                        )

                if succeeded_variants:
                    update_counters(counters, counters_path, ds_name, model_name, succeeded_variants, "success")
                    logger.info(
                        f"Evaluated criterium={crit_key} ({len(succeeded_variants)}/{len(affected_variants)} variants) "
                        f"for dataset={ds_name}, model={model_name} in {fit_time:.2f}s."
                    )

        if ds_model_success == 0 and len(args.model) > 0:
            failed_datasets.append(ds_name)

    if failed_datasets:
        logger.warning(
            f"Criteria ablation finished with {len(failed_datasets)}/{len(args.dataset)} completely failed dataset(s): {failed_datasets}"
        )
    if len(failed_datasets) == len(args.dataset) and len(args.dataset) > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
