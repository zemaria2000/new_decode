"""
    Compute per-seed median 5th-nearest-neighbor distances across the 5 distance quantile zones
    (d0..d4) between each real training dataset and its Sobol-generated synthetic dataset.

    Saves one CSV independently per seed:
        results/distances/seed_<seed>/distances.csv

    Examples:
        python scripts/evaluate_framework/03_distances.py                          # all 5 default seeds, all datasets
        python scripts/evaluate_framework/03_distances.py -s 5                     # single seed
        python scripts/evaluate_framework/03_distances.py -s 5 29 -d iris banana   # subset of seeds and datasets
        python scripts/evaluate_framework/03_distances.py -s 5 --skip-existing     # resume without recomputing done datasets
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tqdm
import yaml
from sklearn.neighbors import NearestNeighbors

from decode_comparison.eval import _gower_l1_embed
from decode_comparison.utils import (
    csv_has_row,
    get_logger,
    handle_args,
    load_configs,
    load_ds_info,
    load_processed_data,
    load_scaler,
    reset_csv,
    safe_makedirs,
    scale_data,
    transform_synth_datasets,
    upsert_csv_rows,
)

DEFAULT_SEEDS = [5, 29, 47, 71, 97]
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute train-to-Sobol distance quantile medians (d0..d4) independently per seed."
    )
    parser.add_argument(
        "-s",
        "--seed",
        nargs="+",
        type=int,
        default=DEFAULT_SEEDS,
        help="One or more seeds to process independently (default: 5 29 47 71 97).",
    )
    parser.add_argument(
        "-d",
        "--dataset",
        nargs="+",
        type=str,
        default=["all"],
        help="Specific dataset name(s) or 'all' (default: all).",
    )
    parser.add_argument(
        "-k",
        "--kth-neighbor",
        type=int,
        default=5,
        help="Neighbor rank used to measure distance to trainX (default: 5).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Base output directory (default: <results>/others_distances).",
    )
    parser.add_argument(
        "-o",
        "--overwrite",
        action="store_true",
        help="Reset each seed's distances.csv before running.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip datasets already recorded in a seed's distances.csv.",
    )
    return parser.parse_args()


def compute_sobol_train_distances(
    trainX: np.ndarray,
    sobol_ds: np.ndarray,
    ds_info,
    scaler,
    kth_neighbor: int = 5,
) -> tuple[str, list[float]]:
    """
    Compute the 5th-nearest-neighbor distances from each Sobol sample to `trainX`
    (matching `decode_comparison.eval.compute_zone_groups`) and return the distance
    metric name ('gower' or 'euclidean') along with the 5 quantile-zone medians [d0..d4].
    """
    cat_feature_mask = np.asarray(ds_info.feature_types) == "C"
    k = min(kth_neighbor, len(trainX))

    if np.sum(cat_feature_mask) > 0:
        distance_metric = "gower"
        # Exact Gower-equivalent L1 embedding avoids allocating an O(N_sobol * N_train) matrix
        sobol_emb, train_emb, n_features = _gower_l1_embed(
            sobol_ds, trainX, cat_feature_mask=cat_feature_mask
        )
        nn = NearestNeighbors(n_neighbors=k, metric="manhattan", n_jobs=-1)
        nn.fit(train_emb)
        dists, _ = nn.kneighbors(sobol_emb)
        nearest_distances = dists[:, -1] / n_features
    else:
        distance_metric = "euclidean"
        if scaler is not None:
            trainX_rep = scale_data(trainX, scaler=scaler, ds_info=ds_info)
            sobol_rep = scale_data(sobol_ds, scaler=scaler, ds_info=ds_info)
        else:
            trainX_rep = trainX
            sobol_rep = sobol_ds
        nn = NearestNeighbors(n_neighbors=k, metric="euclidean", n_jobs=-1)
        nn.fit(trainX_rep)
        dists, _ = nn.kneighbors(sobol_rep)
        nearest_distances = dists[:, -1]

    quantiles = np.quantile(nearest_distances, q=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    zone_medians = []
    for i in range(len(quantiles) - 1):
        if i != len(quantiles) - 2:
            mask = (nearest_distances >= quantiles[i]) & (nearest_distances < quantiles[i + 1])
        else:
            mask = (nearest_distances >= quantiles[i]) & (nearest_distances <= quantiles[i + 1])
        group_vals = nearest_distances[mask]
        if len(group_vals) == 0:
            # Occurs when consecutive quantile edges tie (e.g. many exact 0 distances)
            zone_medians.append(float(quantiles[i]))
        else:
            zone_medians.append(float(np.median(group_vals)))

    return distance_metric, zone_medians


def compute_distances_for_seed(
    seed: int,
    datasets: list[str],
    require_encoding_ds_list: list[str],
    data_path: str | Path,
    model_path: str | Path,
    out_seed_dir: str | Path,
    logger,
    kth_neighbor: int = 5,
    overwrite: bool = False,
    skip_existing: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    """Compute and persist the distances dataframe for a single seed independently."""
    safe_makedirs(out_seed_dir)
    csv_path = os.path.join(out_seed_dir, "distances.csv")
    if overwrite:
        reset_csv(csv_path)

    failed_datasets = []
    for ds_name in tqdm.tqdm(datasets, desc=f"Distances (seed {seed})"):
        if skip_existing and not overwrite and csv_has_row(csv_path, {"dataset": ds_name}):
            logger.info(f"[seed {seed}] Distances already computed for {ds_name}; skipping.")
            continue

        ae = None
        decoder = None
        require_encoding = ds_name in require_encoding_ds_list
        try:
            _, _, trainX, _, _, _ = load_processed_data(
                ds_name=ds_name, seed=seed, data_path=str(data_path)
            )
            ds_info = load_ds_info(ds_name=ds_name, seed=seed, data_path=str(data_path))
            scaler = load_scaler(ds_name=ds_name, seed=seed, data_path=str(data_path))
            sobol_ds_aux = np.load(
                os.path.join(data_path, ds_name, f"seed_{seed}", "sobol_dataset.npy"),
                allow_pickle=True,
            )

            if require_encoding:
                from keras.models import load_model

                ae = load_model(os.path.join(model_path, ds_name, f"seed_{seed}", "autoencoder.keras"))
                decoder = ae.get_layer("decoder")

            # Decode and inverse-scale back to the original feature space (matching trainX)
            sobol_ds = transform_synth_datasets(
                synth_set=sobol_ds_aux,
                ds_info=ds_info,
                scaler=scaler,
                decoder=decoder,
                require_encoding=require_encoding,
            )

            distance_metric, zone_medians = compute_sobol_train_distances(
                trainX=trainX,
                sobol_ds=sobol_ds,
                ds_info=ds_info,
                scaler=scaler,
                kth_neighbor=kth_neighbor,
            )

            aux_distance_df = pd.DataFrame([zone_medians], columns=["d0", "d1", "d2", "d3", "d4"])
            aux_distance_df.insert(0, "dataset", ds_name)
            aux_distance_df.insert(1, "distance_measurement", distance_metric)
            upsert_csv_rows(csv_path, aux_distance_df, subset=["dataset"])
            logger.info(
                f"[seed {seed}] Stored distances for {ds_name} ({distance_metric}): "
                f"{[round(v, 4) for v in zone_medians]}"
            )
        except Exception as e:
            failed_datasets.append(ds_name)
            logger.exception(f"[seed {seed}] Failed computing distances for dataset {ds_name}: {e}")
        finally:
            if ae is not None:
                del ae
            if decoder is not None:
                del decoder
            if require_encoding:
                import keras

                keras.backend.clear_session()

    result_df = pd.read_csv(csv_path) if os.path.exists(csv_path) else pd.DataFrame()
    return result_df, failed_datasets


if __name__ == "__main__":
    args = parse_args()
    configs = load_configs()

    data_path = configs.folders.data
    model_path = configs.folders.models
    log_dir = os.path.join(configs.folders.logs, "evaluate_framework")
    safe_makedirs(log_dir)
    logger = get_logger(__file__, logs_dir=log_dir)

    # Resolve dataset list
    with open(os.path.join(data_path, "final_datasets.yaml"), "r") as f:
        all_datasets = yaml.safe_load(f)
    args = handle_args(args=args, configs=configs, ds_list=all_datasets)

    with open(os.path.join(data_path, "require_encoding.yaml"), "r") as f:
        require_encoding_ds_list = yaml.safe_load(f)

    base_out_dir = (
        args.output_dir
        if args.output_dir is not None
        else os.path.join(configs.folders.results, "distances")
    )

    overall_failed = {}
    for seed in args.seed:
        out_seed_dir = os.path.join(base_out_dir, f"seed_{seed}")
        logger.info(
            f"Starting train-to-Sobol distance calculation for seed {seed} "
            f"({len(args.dataset)} datasets) -> {os.path.join(out_seed_dir, 'distances.csv')}"
        )
        _, failed = compute_distances_for_seed(
            seed=seed,
            datasets=args.dataset,
            require_encoding_ds_list=require_encoding_ds_list,
            data_path=data_path,
            model_path=model_path,
            out_seed_dir=out_seed_dir,
            logger=logger,
            kth_neighbor=args.kth_neighbor,
            overwrite=args.overwrite,
            skip_existing=args.skip_existing,
        )
        if failed:
            overall_failed[seed] = failed
            logger.warning(f"[seed {seed}] Finished with {len(failed)} failed dataset(s): {failed}")
        else:
            logger.info(f"[seed {seed}] Completed all datasets cleanly.")

    if overall_failed:
        print(f"Completed with failures: {overall_failed}", file=sys.stderr)
        if all(len(v) == len(args.dataset) for v in overall_failed.values()) and len(overall_failed) == len(args.seed):
            sys.exit(1)
