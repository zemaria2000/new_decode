"""
    Functions for the ESS sampling procedure, used to the generate the synthetic training data for the DECODE model
"""

import numpy as np
from ess.nn import FaissFlatL2NN
from ess.ess import esa
from decode_comparison.utils import inverse_scale_data, load_configs, encode_data, load_processed_data, load_scaler, load_ds_info, scale_data
from decode_comparison.mixed_ae import build_model
from sklearn.preprocessing import MinMaxScaler
from sklearn_extra.cluster import CLARA, KMedoids
import os
from keras.models import load_model
from scipy.stats import qmc

def select_ess_background_samples(samples: np.ndarray,
                                n_background: int,
                                background_method: str = 'kmedoid',
                                clara_threshold: int = 3000,
                                seed: int = 127):
    """
        Function that will apply a KMedoids implementation to select a set of background samples for the ESS methodology, instead of using a random selection of samples.
        Args:
            - samples (np.ndarray): samples in search space. These just need to be in their original space
            - clara_threshold (int): threshold for the number of samples to use CLARA instead of KMedoids. If the number of samples is greater than this threshold, CLARA will be used.
    """

    samples = np.asarray(samples)

    # Define a max value for the maximum number of background samples
    n_background = min(n_background, samples.shape[0])
    n_samples = samples.shape[0]

    # Case where the number of samples search space is equal to the number of background samples, we will return all the samples (because of the previous function)
    if n_samples == n_background:
        return np.arange(n_samples)

    if background_method == 'kmedoid':
        if samples.shape[0] <= clara_threshold:
            selector = KMedoids(n_clusters = n_background,
                                metric = 'euclidean',
                                method = 'alternate',
                                init = 'k-medoids++',
                                max_iter = 300, 
                                random_state = seed)
        else:
            selector = CLARA(n_clusters = n_background,
                                metric = 'euclidean',
                                max_iter = 300, 
                                n_sampling = None,
                                n_sampling_iter = 5,
                                random_state = seed)
        selector.fit(samples)
        sample_indices = selector.medoid_indices_

        return sample_indices

    elif background_method == 'random':
        rng = np.random.default_rng(seed)
        sample_indices = rng.choice(np.arange(len(samples)), size = n_background, replace = False)
        
        return sample_indices


def ess_sampling(X: np.ndarray,
                 back_samples: np.ndarray, 
                 n_samples: int = None, 
                 seed: int = 127
    ):
        """
            Function that will apply the ESS sampling procedure to generate synthetic samples for the DECODE model.
            Args:
                - X (np.ndarray): original sample space
                - back_samples (np.ndarray): background samples to be used in the ESS procedure (in the same space as X)
                - n_samples (int): number of samples to be generated
                - seed (int): random seed for reproducibility

        """

        # MinMaxScaler to scale the samples to the 0-1 range, easier for the ESS procedure
        scaler = MinMaxScaler()
        minmax_X = scaler.fit_transform(X)
        back_minmax = scaler.transform(back_samples)
        feature_bounds = np.vstack((np.min(minmax_X, axis = 0), np.max(minmax_X, axis = 0))).T
        
        # applying the ESS sampling procedure
        sampler = FaissFlatL2NN(dimension = minmax_X.shape[1], seed = seed)
        min_max_ess_samples = esa(
            samples = back_minmax,
            bounds = feature_bounds,
            n = n_samples,
            nn_instance = sampler,
            seed = seed
        )

        ess_samples = scaler.inverse_transform(min_max_ess_samples)

        return ess_samples
