"""
    Scrit focused on exploring processing times for the ESS data. The goal is to identify bottlenecks and analyse relation between number of input dimensions, dataset size, dataset coverage, and processing times.
    For each combination of input dimension and dataset size, coverage will be stored alongside processing times. Notably, each combination will be tested in 5 runs, each with a different random seed to choose different background points/samples.
"""

import numpy as np
import pandas as pd
from ess.nn import FaissFlatL2NN
from ess.utils import calculate_grid_coverage
from ess.ess import esa
import os
from decode_comparison.utils import load_configs
import time
import tqdm

if __name__ == '__main__':

    # base configurations for the test
    configs = load_configs()
    results_path = os.path.join(configs.folders.results, 'processing_times')
    os.makedirs(results_path, exist_ok = True)

    # Study configurations
    dims = np.arange(2, 9, 1)
    ds_sizes = np.array([100, 250, 500, 1000, 2500, 5000, 10000, 25000, 50000, 100000, 250000])
    grid = 10 # grid to calculate coverage (a very small grid in fact)
    feature_bounds = (0.0, 1.0) # bounds for the features (replicating min-max scaling)
    seeds = np.array([29, 43, 61, 79, 97])

    results_df = pd.DataFrame()

    for dim in tqdm.tqdm(dims, desc = 'Processing dimensions'):
        for ds_size in tqdm.tqdm(ds_sizes, desc = 'Processing dataset sizes', leave = False):
            dim_results = []
            for seed in tqdm.tqdm(seeds, desc = 'Processing seeds', leave = False):
                np.random.seed(seed)
                # create new set of dummy points
                n_dummy_points = int(0.01*ds_size)
                dummy_ds = np.random.uniform(low = feature_bounds[0], high = feature_bounds[1], size = (n_dummy_points, dim))
                # create synthetic dataset with ess and measure times
                per_feature_bounds = np.tile(np.array(feature_bounds).reshape(1, -1), (dim, 1))
                sampler = FaissFlatL2NN(dimension = int(dim), seed = seed)
                st = time.perf_counter()
                ess_ds = esa(samples = dummy_ds,
                        bounds = per_feature_bounds,
                        n = ds_size,
                        nn_instance = sampler)
                et = time.perf_counter()
                # compute processing times and coverage
                process_time = et - st # in seconds
                coverage = calculate_grid_coverage(points = ess_ds,
                                                   bounds = per_feature_bounds,
                                                   grid = grid)
                dim_results.append({'process_time': process_time, 'coverage': coverage})
            # creating the dataframe
            aux_df = pd.DataFrame(dim_results).agg(['mean', 'std'])
            aux_df = aux_df.unstack().to_frame().T
            aux_df.columns = [f'{col}_{stat}' for col, stat in aux_df.columns]
            aux_df.insert(0, 'dim', dim)
            aux_df.insert(1, 'ds_size', ds_size)
            results_df = pd.concat([results_df, aux_df], axis = 0, ignore_index = True)
            # saving results
            results_df.to_csv(os.path.join(results_path, 'results.csv'), index = False)



                