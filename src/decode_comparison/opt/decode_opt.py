"""
    Class for the optimisation of the autoencoder model, through optuna.
    Note that only datasets with lower than a specific number of features will be attributed with an autoencoder, just to reduce the size of the latent space. The threshold is set in the configs file
"""

import numpy as np
import os
import pandas as pd
from decode import ClassificationTreeNumba
import yaml
from munch import Munch
import optuna
import logging
import threading
from ..utils import load_configs, make_serializable, resolve_optuna_timeout, safe_makedirs
from ..eval import fidelity_score
from sklearn.model_selection import train_test_split
from copy import copy
import warnings
warnings.filterwarnings("ignore", module = "sklearn")


# Early stopping callback for optuna studies
class EarlyStoppingCallback:
    def __init__(self, patience: int = 20):
        self.patience = patience
        self.best_value = None
        self.counter = 0
        self._lock = threading.Lock()

    def __call__(self, study, trial):
        if trial.state != optuna.trial.TrialState.COMPLETE:
            return

        with self._lock:
            current_best = study.best_value

            # First trial initializes best_value
            if self.best_value is None:
                self.best_value = current_best
                return

            # If improvement -> reset counter
            if study.direction == optuna.study.StudyDirection.MINIMIZE:
                improved = current_best < self.best_value
            else:
                improved = current_best > self.best_value

            if improved:
                self.best_value = current_best
                self.counter = 0
            else:
                self.counter += 1

            # Stop if no improvement for "patience" trials
            if self.counter >= self.patience:
                print(f"Early stopping: no improvement in {self.patience} consecutive trials.")
                study.stop()


class OptDECODE:

    def __init__(self, 
                 ds_name: str,
                 model_name: str,
                 X: np.ndarray,
                 y: np.ndarray,
                 y_prob: np.ndarray,
                 bb_model,
                 scaler,
                 feature_types,
                 seed: int = 42,
                 opt_direction: str = 'maximize',
                 logger = None
                 ):
        """  
            The class will directly optimise DECODE based on an already labelled dataset. This means that we already have the original data to be optimised, and the labels provided by the BLACK-BOX model. 
            Args:
                - ds_name: name of the dataset to be optimised
                - model_name: name of the black-box model to be optimised
                - X: input data of the dataset to be optimised
                - y: true labels of the dataset
                - y_prob: predicted probabilities of the dataset
                - bb_model: black-box model to be optimised
                - scaler: scaler used to scale the dataset
                - feature_types: types of features in the dataset
                - seed: random seed for reproducibility
                - obj_function: name of the objective function to be used for the optimisation. If None, the default will be the Matthews correlation coefficient. Note that the name of the objective function should be compatible with sklearn.metrics (https://scikit-learn.org/stable/modules/model_evaluation.html)
                - opt_direction: direction of the optimisation. It can be either 'maximize' or 'minimize'
        """

        self.ds_name = ds_name
        self.model_name = model_name
        self.configs = load_configs()
        self.bb_model = bb_model
        self.scaler = scaler
        self.feature_types = feature_types
        self.logger = logger if logger is not None else logging.getLogger(__name__)
        self.seed = seed

        try:
            self.trainX, self.testX, self.trainY, self.testY, self.trainY_prob, self.testY_prob = train_test_split(X, y, y_prob, test_size = 0.2, random_state = self.seed, stratify = y)
        except:
            self.trainX, self.testX, self.trainY, self.testY, self.trainY_prob, self.testY_prob = train_test_split(X, y, y_prob, test_size = 0.2, random_state = self.seed)

        # Handling the objective function
        self.opt_direction = opt_direction
        self.obj_function = fidelity_score

        # Instantiating a DECODE model to be used for the optimisation process - given initialisation is always the same
        self.base_decode = ClassificationTreeNumba(model = self.bb_model,
                                       scalerX = self.scaler,
                                       dataset = self.trainX,
                                       targets = self.trainY,
                                       target_probs = self.trainY_prob,
                                       feature_types = self.feature_types,
                                       seed = self.seed,
                                       use_logging = False)

    # Callback for logging purposes
    def log_trial(self, study, trial):
        if trial.state == optuna.trial.TrialState.COMPLETE:
            self.logger.debug(
                f"Trial {trial.number} completed | "
                f"Value: {trial.value:.6f} | Best: {study.best_value:.6f}"
            )
        else:
            self.logger.warning(
                f"Trial {trial.number} ended with state: {trial.state.name}"
            )


    def generate_hyperparams(self, trial):

        # 1. generating the hyperparameters
        max_depth = trial.suggest_int('max_depth', low = 2, high = 7, step = 1)
        imp_threshold = trial.suggest_float('imp_threshold', 1e-7, 1e-2, log = True)
        n_steps = 'auto'
        adaptive = True
        # adaptive = trial.suggest_categorical('adaptive', [True, False])
        min_samples_split_ratio = float(trial.suggest_float('min_samples_split_ratio', 0.001, 0.05, log = True))
        min_samples_split = max(2, int(min_samples_split_ratio * self.trainX.shape[0]))
        trial.set_user_attr("min_samples_split", min_samples_split)
        min_impurity_decrease = float(trial.suggest_float('min_impurity_decrease', 1e-7, 0.01, log = True))
        # the criterium hyperparameter is a bit more complex, involving hard and soft label scenarios
        criterium = trial.suggest_categorical('criterium', 
                                              ['gini', 'log_loss',   # hard labels
                                               'soft_gini', 'soft_log_loss', 'mutual_info', 'js', 'brier', # soft labels
                                               ('gini', 'js'), ('gini', 'mutual_info'), ('gini', 'brier') # mixed
                                               ]) 
        if type(criterium) == tuple:
            alpha = trial.suggest_float('alpha', 0.1, 0.9)
        else:
            alpha = None
            alpha = trial.set_user_attr("alpha", alpha)
        class_weights = None
        
        # Storing some of the "fixed" parameters
        trial.set_user_attr("n_steps", n_steps)
        trial.set_user_attr("adaptive", adaptive)
        trial.set_user_attr("class_weights", class_weights)

        # 2. Storing those in a dictionary
        hyperparams = {
            'max_depth': max_depth,
            'imp_threshold': imp_threshold,
            'n_steps': n_steps,
            'adaptive': adaptive,
            'min_samples_split': min_samples_split,
            'min_impurity_decrease': min_impurity_decrease,
            'criterium': criterium,
            'class_weights': class_weights,
            'alpha': alpha
        }

        return hyperparams
        

    ##########################################################################
    #################### REMAINING OPTIMISATION FUNCTIONS ####################
    ##########################################################################

    def objective(self, trial):
        """
            Objective function to evaluate our optimisation attempt
        """
        hyperparams = self.generate_hyperparams(trial)

        # Fitting the model with the current hyperparams.
        # Shallow copy shares read-only training arrays & bb_model instead of deepcopying every trial.
        try:
            decode = copy(self.base_decode)
            decode._reset_tree()
            decode.fit(**hyperparams)
            preds = decode.predict(self.testX)
            # Also store, as an additional parameter, the actual depth of the tree, given that it might be smaller than the max_depth hyperparameter!
            actual_depth = max(decode.DEPTH)
            trial.set_user_attr("actual_depth", actual_depth)
            # Evaluate the decode model
            score = self.obj_function(self.testY, preds)
        except optuna.TrialPruned:
            raise
        except Exception as e:
            self.logger.warning(f"Trial {trial.number} failed for dataset={self.ds_name}, model={self.model_name}: {e}")
            trial.set_user_attr("error", str(e))
            trial.set_user_attr("actual_depth", np.nan)
            score = 1e8 if self.opt_direction == 'minimize' else -1e8

        return score


    def run_optimisation(self, **kwargs):
        """
            Running the optimisation through optuna
        """

        default_n_jobs = int(
            os.environ.get(
                'OPTUNA_DECODE_N_JOBS',
                os.environ.get('OPTUNA_N_JOBS', self.configs.decode.opt.get('n_jobs', 1))
            )
        )
        n_jobs = int(kwargs.get('n_jobs', default_n_jobs))
        timeout = resolve_optuna_timeout(
            'OPTUNA_DECODE_TIMEOUT',
            self.configs.decode.opt.get('timeout', None),
            kwargs.get('timeout', None),
        )

        self.study = optuna.create_study(direction = self.opt_direction,
                                         sampler = optuna.samplers.TPESampler(seed = self.seed, warn_independent_sampling = False),
                                         pruner = optuna.pruners.MedianPruner(n_startup_trials = 10, n_warmup_steps = 5, interval_steps = 10),
                                         load_if_exists = False)
        self.study.optimize(self.objective,
                            n_trials = kwargs.get('n_trials', self.configs.decode.opt.n_trials),
                            timeout = timeout,
                            n_jobs = n_jobs,
                            callbacks = [EarlyStoppingCallback(patience = self.configs.decode.opt.patience), self.log_trial])


    def store_opt_results(self, store_params: bool = True):
        """
            Store the results from the optimisation process, based on the optuna study
            Args:
                - opt_name: name of the folder used to store information regarding the optimisation. It is recommended, for instance, that we give the name of the dataset to the folder, for instance
                - store_params: Flag that enables storage, in a yaml file, of the optimised hyperparams for the DECODE model + additional info
        """

        # Creating a dataframe with results
        other_params = {'obj_function': 'fidelity_score', 'opt_direction': self.opt_direction}
        rows = []
        for trial in self.study.trials:
            row = {'trial_no': trial.number, **trial.params, **trial.user_attrs, **other_params, 'test_score': trial.value}
            rows.append(row)
        df = pd.DataFrame(rows)
        if not df.empty:
            cols_to_delete = [col for col in df.columns if 'aux' in col]
            df.drop(columns = cols_to_delete, inplace = True)
            if 'actual_depth' in df.columns:
                df = df.sort_values(
                    by = ['test_score', 'actual_depth'],
                    ascending = [self.opt_direction == 'minimize', True],
                    kind = 'stable',
                    na_position = 'last',
                ).reset_index(drop = True)
            else:
                df = df.sort_values(
                    by = 'test_score',
                    ascending = (self.opt_direction == 'minimize'),
                    kind = 'stable',
                    na_position = 'last',
                ).reset_index(drop = True)

        # Storing the df in the specific folder
        target_folder_name = os.path.join(self.configs.folders.optimisations, 'decode', self.ds_name, f"seed_{self.seed}", self.model_name)
        safe_makedirs(target_folder_name)
        df.to_csv(os.path.join(target_folder_name, 'opt_results.csv'))

        # Storing the yaml with main information
        if store_params:
            valid_df = df[df['test_score'].notna()] if not df.empty and 'test_score' in df.columns else pd.DataFrame()
            if not valid_df.empty and 'error' in valid_df.columns:
                valid_df = valid_df[valid_df['error'].isna()]
            if valid_df.empty:
                raise RuntimeError(f"No successful Optuna trials for DECODE on dataset '{self.ds_name}', model '{self.model_name}'.")

            best_row = valid_df.iloc[0]
            store_hyperparams = Munch()
            store_hyperparams.model_name = self.model_name
            store_hyperparams.dataset_name = self.ds_name
            store_hyperparams.final_res = float(np.round(best_row['test_score'], 3))
            store_hyperparams.opt_metric = 'fidelity_score'
            # Storing the best hyperparams (with some cleaning to avoid auxiliary optimisation params)
            best_trial_no = int(best_row['trial_no'])
            best_trial = self.study.trials[best_trial_no]
            study_best_params = dict(best_trial.params)
            for key in list(study_best_params.keys()):
                if 'min_samples_split_ratio' in key:
                    del study_best_params[key]
            study_best_params.update(best_trial.user_attrs)
            # Remove the actual depth
            if 'actual_depth' in study_best_params:
                del study_best_params['actual_depth']
            store_hyperparams.hyperparams = Munch(study_best_params)
            if 'error' in store_hyperparams.hyperparams:
                del store_hyperparams.hyperparams['error']
            store_hyperparams_dict = store_hyperparams.toDict()
            store_hyperparams_dict = make_serializable(store_hyperparams_dict)
            with open(os.path.join(target_folder_name, "hyperparams.yaml"), "w") as f:
                yaml.safe_dump(store_hyperparams_dict, f, sort_keys = False)



