"""
    Class for the optimisation of the autoencoder model, through optuna.
    Note that only datasets with lower than a specific number of features will be attributed with an autoencoder, just to reduce the size of the latent space. The threshold is set in the configs file
"""

from itertools import combinations
import threading
import numpy as np
import os
import pandas as pd
import yaml
from munch import Munch
import optuna
optuna.logging.set_verbosity(optuna.logging.INFO)
from ..utils import load_configs, make_serializable, load_processed_data, load_ds_info, load_scaler, scale_data, subsample_data, resolve_optuna_timeout, safe_makedirs
from ..mixed_ae import prepare_data, build_model, transform_preds
from sklearn.model_selection import train_test_split
from keras import callbacks
from sklearn.metrics import mean_squared_error as mse
import keras
import ast
import warnings
import logging
warnings.filterwarnings("ignore", module="sklearn")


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

class OptunaPruningCallback(callbacks.Callback):
    def __init__(self, trial: optuna.Trial, monitor: str = "val_loss"):
        super().__init__()
        self.trial = trial
        self.monitor = monitor

    def on_epoch_end(self, epoch, logs=None):
        current = (logs or {}).get(self.monitor)
        if current is None:
            return
        self.trial.report(float(current), step=epoch)
        if self.trial.should_prune():
            raise optuna.TrialPruned()
            

class OptAEMixed:

    def __init__(self, 
                 ds_name: str,
                 seed: int,
                 logger = None,
                 **fit_kwargs):
        """  
            Args:
                - model_name (str): name of the baseline model to be optimised
                - ds_name (str): name of the dataset being used
                - obj_function (str): objective function name compatible with those available in sklearn.metrics. 
        """
        self.configs = load_configs()
        self.ds_name = ds_name
        self.seed = seed
        self.logger = logger if logger is not None else logging.getLogger(__name__)
        self.fit_kwargs = fit_kwargs


        # Load the data
        _, _, optX, _, _, _ = load_processed_data(ds_name = self.ds_name, seed = self.seed, data_path = self.configs.folders.data)

        # Load the scaler and dataset info
        self.scaler = load_scaler(ds_name = self.ds_name, seed = self.seed, data_path = self.configs.folders.data)
        self.ds_info = load_ds_info(ds_name = self.ds_name, seed = self.seed, data_path = self.configs.folders.data)

        # Scale the data
        optX = scale_data(optX, self.scaler, self.ds_info)

        # Split the data into training and testing (validation) sets for evaluation during optimisation
        self.trainX, self.testX = train_test_split(optX, test_size = 0.2, random_state = self.seed)        

        # Auxiliary variables
        self.numerical_ranges = np.ptp(self.trainX, axis = 0)  # peak-to-peak 
        if 'C' in self.ds_info.feature_types:
            self.opt_loss = 'avg_gower_distance'
        else:
            self.opt_loss = 'mean_squared_error'

        # Subsampling the training and testing sets to a maximum of 5000 samples for optimisation purposes
        self.trainX = subsample_data(X = self.trainX, y = None, max_samples = 5000, seed = self.seed)
        self.testX = subsample_data(X = self.testX, y = None, max_samples = 5000, seed = self.seed)
        
        # Prepare the data for the autoencoder
        self.ae_trainX, self.ae_trainY, self.category_values, self.category_sizes, self.n_numerical_features = prepare_data(self.trainX, self.ds_info, return_info = True)
        self.ae_testX, self.ae_testY = prepare_data(self.testX, self.ds_info, return_info = False)


        # Valid combinations for the hidden layers
        self._define_hidden_layer_combinations()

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

    def _define_hidden_layer_combinations(self):  
        n_inputs = self.ae_trainX.shape[1]
        # Heuristic: maximum width approximately twice the encoded input size.
        # Keep at least 32 available, and cap at 256.
        max_width = int(2 ** np.ceil(np.log2(max(32, 2 * n_inputs))))
        max_width = min(max_width, 256)
        hidden_layer_choices = [
            width
            for width in [8, 16, 32, 64, 128, 256]
            if width <= max_width
        ]
        # Architectures with 1–3 strictly decreasing hidden layers.
        self.valid_combinations_hidden = [
            tuple(reversed(combo))
            for depth in range(1, 4)
            for combo in combinations(hidden_layer_choices, depth)
        ]


    @staticmethod
    def gower_reconstruction_loss(trueX, predX, feature_types, numerical_ranges):
        trueX = np.asarray(trueX)
        predX = np.asarray(predX)

        num_idx = np.array([i for i, t in enumerate(feature_types) if t == 'N'])
        cat_idx = np.array([i for i, t in enumerate(feature_types) if t == 'C'])

        distances = []

        if len(num_idx) > 0:
            ranges = np.asarray(numerical_ranges)[num_idx]
            # Exclude constant numerical features
            valid = ranges > 0
            if np.any(valid):
                numerical_dist = np.abs(
                    trueX[:, num_idx[valid]] - predX[:, num_idx[valid]]
                ) / ranges[valid]
                distances.append(np.clip(numerical_dist, 0, 1))
        if len(cat_idx) > 0:
            categorical_dist = (
                trueX[:, cat_idx] != predX[:, cat_idx]
            ).astype(float)
            distances.append(categorical_dist)
        if not distances:
            return 0.0

        return float(np.mean(np.concatenate(distances, axis=1)))



    def generate_hyperparams(self, trial):
        # NOTE: generating the hyperparameters for our Autoencoder model!
        
        # Number of encoder hidden layers
        selected_combo_hidden_str = trial.suggest_categorical(
            "hidden_layers",
            [str(combo) for combo in self.valid_combinations_hidden],
        )
        hidden_layers = list(ast.literal_eval(selected_combo_hidden_str))
        # Latent dimension should be smaller than the last encoder layer
        latent_dim = 5
        trial.set_user_attr('latent_dim', latent_dim)
        # Activation function
        activation = trial.suggest_categorical("activation", ["leaky_relu", "elu", "tanh", "silu"])
        # Dropout
        dropout_rate = trial.suggest_float("dropout_rate", 0.0, 0.2, step = 0.05)
        # Regularisation
        l2_reg = trial.suggest_categorical("l2_reg", [1e-7, 1e-6, 1e-5, 1e-4])
        # Learning rate
        lr = trial.suggest_categorical("lr", [1e-4, 5e-4, 1e-3])

        return {
            "hidden_layers": hidden_layers,
            "latent_dim": int(latent_dim),
            "activation": str(activation),
            "dropout_rate": float(dropout_rate),
            "l2_reg": float(l2_reg),
            "lr": float(lr),
            "seed": int(self.seed)
        }


    ##########################################################################
    #################### REMAINING OPTIMISATION FUNCTIONS ####################
    ##########################################################################

    def objective(self, trial):
        """
            Objective function to evaluate our optimisation attempt
        """
        hyperparams = self.generate_hyperparams(trial)

        # Fitting the model with the current hyperparams
        model = None
        try:
            model, _, _ = build_model(input_shape = (self.ae_trainX.shape[1], ),
                                      n_numerical_features = self.n_numerical_features,
                                      category_sizes = self.category_sizes,
                                      show_summary = False,
                                      **hyperparams)
            # manually defining batch_size based on the number of samples in the training set (to avoid almost full gradient descent for small datasets)
            if self.ae_trainX.shape[0] < 100:
                batch_size = trial.suggest_categorical("batch_size", [8])
            elif self.ae_trainX.shape[0] < 500:
                batch_size = trial.suggest_categorical("batch_size", [16, 32])
            else:
                batch_size = trial.suggest_categorical("batch_size", [32, 64, 128])

            model.fit(self.ae_trainX,
                      self.ae_trainY,
                      batch_size = batch_size,
                      epochs = int(self.fit_kwargs.get('epochs', int(self.configs.ae.opt.epochs))),
                      shuffle = True,
                      verbose = 0,
                      validation_split = float(self.fit_kwargs.get('validation_split', 0.1)),
                      callbacks = [callbacks.EarlyStopping(monitor = 'val_loss',
                                                           patience = int(self.fit_kwargs.get('patience', int(self.configs.ae.opt.patience))),
                                                           restore_best_weights = True),
                                 OptunaPruningCallback(trial, monitor = 'val_loss')])
            # Evaluating the predictions
            preds = model.predict(self.ae_testX, batch_size = 4096, verbose = 0)
            final_preds = transform_preds(preds, self.ds_info)
            # Using either MSE for purely continuous datasets, or Gower distance for mixed datasets
            if 'C' in self.ds_info.feature_types:
                score = self.gower_reconstruction_loss(self.testX, final_preds, self.ds_info.feature_types, self.numerical_ranges)
            else:
                score = mse(self.testX, final_preds)
        except optuna.TrialPruned:
            raise
        except Exception as e:
            trial.set_user_attr("error", str(e))
            return 1e8
        finally:
            if model is not None:
                del model
            keras.backend.clear_session()

        return score

    def run_optimisation(self, **kwargs):
        """
            Running the optimisation through optuna
        """

        timeout = resolve_optuna_timeout(
            'OPTUNA_AE_TIMEOUT',
            self.configs.ae.opt.get('timeout', None),
            kwargs.get('timeout', self.fit_kwargs.get('timeout', None)),
        )

        self.study = optuna.create_study(direction = 'minimize',
                                         sampler = optuna.samplers.TPESampler(seed = self.seed, warn_independent_sampling = False),
                                         pruner = optuna.pruners.MedianPruner(n_startup_trials = 10, n_warmup_steps = 5, interval_steps = 5),
                                         load_if_exists = False)
        self.study.optimize(self.objective,
                            n_trials = int(kwargs.get('n_trials', self.fit_kwargs.get('n_trials', int(self.configs.ae.opt.n_trials)))),
                            timeout = timeout,
                            n_jobs = 1,
                            callbacks = [EarlyStoppingCallback(patience = int(self.fit_kwargs.get('opt_patience', int(self.configs.ae.opt.opt_patience)))), self.log_trial])


    def store_opt_results(self, store_params: bool = True):
        """
            Store the results from the optimisation process, based on the optuna study
            Args:
                - opt_name: name of the folder used to store information regarding the optimisation. It is recommended, for instance, that we give the name of the dataset to the folder, for instance
                - store_params: Flag that enables storage, in a yaml file, of the optimised hyperparams for the DECODE model + additional info
        """

        # Creating a dataframe with results
        other_params = {'opt_direction': 'minimize'}
        rows = []
        for trial in self.study.trials:
            row = {'trial_no': trial.number, **trial.params, **trial.user_attrs, **other_params, 'test_score': trial.value}
            rows.append(row)
        df = pd.DataFrame(rows)
        if not df.empty:
            cols_to_delete = [col for col in df.columns if 'aux' in col]
            df.drop(columns = cols_to_delete, inplace = True)
            df = df.sort_values(by = 'test_score', ascending = True, na_position = 'last').reset_index(drop = True)

        # Storing the df in the specific folder
        target_folder_name = os.path.join(self.configs.folders.optimisations, 'autoencoders', self.ds_name, f"seed_{self.seed}")
        safe_makedirs(target_folder_name)
        df.to_csv(os.path.join(target_folder_name, 'opt_results.csv'))

        # Storing the yaml with main information
        if store_params:
            completed_trials = [
                t for t in self.study.trials
                if t.state == optuna.trial.TrialState.COMPLETE and 'error' not in t.user_attrs
            ]
            if not completed_trials:
                raise RuntimeError(f"No successful Optuna trials for autoencoder on dataset '{self.ds_name}'.")

            best_trial = min(completed_trials, key = lambda t: t.value)
            store_hyperparams = Munch()
            store_hyperparams.ds_name = self.ds_name
            store_hyperparams.opt_function = self.opt_loss
            store_hyperparams.final_res = float(np.round(best_trial.value, 3))
            # Storing the best hyperparams (with some cleaning to avoid auxiliary optimisation params)
            study_best_params = dict(best_trial.params)
            study_best_params.update(best_trial.user_attrs)
            for key in list(study_best_params.keys()):
                if 'aux' in key:
                    del study_best_params[key]
            store_hyperparams.hyperparams = Munch(study_best_params)
            if 'error' in store_hyperparams.hyperparams:
                del store_hyperparams.hyperparams['error']
            # Changing the hidden layers from tuple to list for better readibility
            if 'hidden_layers' in store_hyperparams.hyperparams:
                hidden_layers = store_hyperparams.hyperparams['hidden_layers']
                if isinstance(hidden_layers, str):
                    hidden_layers = list(ast.literal_eval(hidden_layers))
                store_hyperparams.hyperparams['hidden_layers'] = hidden_layers
            store_hyperparams_dict = store_hyperparams.toDict()
            store_hyperparams_dict = make_serializable(store_hyperparams_dict)
            with open(os.path.join(target_folder_name, "hyperparams.yaml"), "w") as f:
                yaml.safe_dump(store_hyperparams_dict, f, sort_keys = False)




