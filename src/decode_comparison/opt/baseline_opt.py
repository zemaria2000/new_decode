"""
    Class for the optimisation of the autoencoder model, through optuna.
    Note that only datasets with lower than a specific number of features will be attributed with an autoencoder, just to reduce the size of the latent space. The threshold is set in the configs file
"""

import logging
import threading
import numpy as np
import os
import pandas as pd
import yaml
from munch import Munch
from sklearn import metrics
import optuna
from ..utils import load_configs, make_serializable, load_processed_data, load_ds_info, load_scaler, scale_data, base_bb_models, batch_predict, subsample_data, resolve_optuna_timeout, safe_makedirs
from sklearn.model_selection import train_test_split
from copy import deepcopy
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


class OptBaseline:

    def __init__(self, 
                 ds_name: str,
                 model_name: str,
                 seed: int,
                 obj_function: str = None,
                 opt_direction: str = 'maximize',
                 logger = None):
        """  
            Args:
                - model_name (str): name of the baseline model to be optimised
                - ds_name (str): name of the dataset being used
                - obj_function (str): objective function name compatible with those available in sklearn.metrics. 
        """
        self.configs = load_configs()
        self.ds_name = ds_name
        self.model_name = model_name
        self.opt_direction = opt_direction
        self.seed = seed
        self.logger = logger if logger is not None else logging.getLogger(__name__)

        # Load the data
        _, _, optX, optY, _, _ = load_processed_data(ds_name = self.ds_name, seed = self.seed, data_path = self.configs.folders.data)

        # Load the scaler and dataset info
        self.scaler = load_scaler(ds_name = self.ds_name, seed = self.seed, data_path = self.configs.folders.data)
        self.ds_info = load_ds_info(ds_name = self.ds_name, seed = self.seed, data_path = self.configs.folders.data)

        # Setting up the base model
        base_models = base_bb_models(seed = self.seed)
        self.base_model = deepcopy(base_models[self.model_name])
        # Disable internal 5-fold Platt scaling CV during Optuna search since objective() only uses predict().
        # The final fitted model in 02_baseline_opt.py still uses base_bb_models() with probability=True.
        if self.model_name == 'svm' and hasattr(self.base_model, 'probability'):
            self.base_model.set_params(probability = False)

        # Split the data into training and testing (validation) sets for evaluation during optimisation
        try:
            trainX, testX, trainY, testY = train_test_split(optX, optY, test_size = 0.2, random_state = self.seed, stratify = optY)        
        except ValueError:
            # If stratified sampling fails, fall back to random sampling without stratification
            trainX, testX, trainY, testY = train_test_split(optX, optY, test_size = 0.2, random_state = self.seed)
        self.full_n_samples = len(trainX)

        # Reduce the number of samples to 5000 for optimisation purposes, if the dataset is larger than that
        trainX, self.trainY = subsample_data(X = trainX, y = trainY, max_samples = 5000, seed = self.seed)
        testX, self.testY = subsample_data(X = testX, y = testY, max_samples = 5000, seed = self.seed)
        # Scale the data
        self.trainX = scale_data(trainX, self.scaler, self.ds_info)
        self.testX = scale_data(testX, self.scaler, self.ds_info)

        if obj_function is not None:
            self.obj_function_name = obj_function.strip().lower().replace(" ", "_") # NOTE: Check the compatible name in https://scikit-learn.org/stable/modules/model_evaluation.html
        else:
            self.obj_function_name = 'matthews_corrcoef'
        self.obj_function = getattr(metrics, self.obj_function_name)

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
        """ 
            Function that for each trial will generate the hyperparams, depending on the specific model being assessed
            Returns:
                - hyperparams (dict): dictionary with the new tree hyperparams to be tested
        """
        if self.model_name == 'logreg':
            return self._generate_hyperparams_logreg(trial)      
        elif self.model_name == 'svm':
            return self._generate_hyperparams_svm(trial)  
        elif self.model_name == 'knn':
            return self._generate_hyperparams_knn(trial)  
        elif self.model_name == 'mlp':
            return self._generate_hyperparams_mlp(trial)  
        elif self.model_name == 'rf':
            return self._generate_hyperparams_rf(trial)
        elif self.model_name == 'gaussian':
            return self._generate_hyperparams_gnb(trial)
        elif self.model_name == 'dt':
            return self._generate_hyperparams_dt(trial)

    def _generate_hyperparams_logreg(self, trial):

        n_classes = len(np.unique(self.testY))
        n_samples = self.full_n_samples

        penalty = trial.suggest_categorical('penalty', ['l1', 'l2', 'elasticnet', None])

        # Select solver according to the actual model configuration
        if penalty in ['l2', None]:
            solver = 'lbfgs'
        elif penalty == 'l1':
            if n_classes == 2 and n_samples < 5000:
                solver = 'liblinear'
            else:
                solver = 'saga'
        elif penalty == 'elasticnet':
            solver = 'saga'
        trial.set_user_attr('solver', solver)

        # C has no effect when there is no regularization
        if penalty is not None:
            c = trial.suggest_float('C', 1e-3, 10, log=True)
        else:
            c = 1.0
            trial.set_user_attr('C', c)
        if penalty == 'elasticnet':
            l1_ratio = trial.suggest_float('l1_ratio', 0.0, 1.0)
        else:
            l1_ratio = None
            trial.set_user_attr('l1_ratio', l1_ratio)

        hyperparams = {
            'solver': solver,
            'penalty': penalty,
            'C': c,
            'random_state': self.seed,
            'l1_ratio': l1_ratio,
        }

        return hyperparams

    def _generate_hyperparams_svm(self, trial):
        n_samples = self.full_n_samples

        c = trial.suggest_float("C", 1e-3, 1.0, log=True)

        if n_samples <= 5_000:
            kernel = trial.suggest_categorical("kernel", ["linear", "rbf"])
        else:
            kernel = "linear"
            trial.set_user_attr("kernel", kernel)

        hyperparams = {
            "C": c,
            "kernel": kernel,
            "class_weight": "balanced",
            "random_state": self.seed,
        }

        if kernel == "rbf":
            hyperparams["gamma"] = "scale"

        return hyperparams

    def _generate_hyperparams_knn(self, trial):
        n_neighbors = trial.suggest_int('n_neighbors', 3, 13, step=2)
        weights = trial.suggest_categorical('weights', ['uniform', 'distance'])
        metric = trial.suggest_categorical('metric', ['euclidean', 'manhattan'])
        hyperparams = {
            'n_neighbors': n_neighbors,
            'weights': weights,
            'algorithm': 'auto',
            'metric': metric
        }

        return hyperparams

    def _generate_hyperparams_mlp(self, trial):

        n_samples = self.full_n_samples
        # 2-layer nn architectures
        hidden_layer_size_1 = trial.suggest_int('hidden_layer_size_1', 16, 64, step=8)
        hidden_layer_ratio = trial.suggest_categorical('hidden_layer_ratio', [0.25, 0.5, 0.75, 1.0])
        hidden_layer_size_2 = max(4, int(hidden_layer_size_1 * hidden_layer_ratio))
        hidden_layer_sizes = (hidden_layer_size_1, hidden_layer_size_2)
        trial.set_user_attr('hidden_layer_sizes', hidden_layer_sizes)
        activation = trial.suggest_categorical('activation', ['relu', 'tanh', 'logistic'])
        alpha = trial.suggest_float('alpha', 1e-5, 1e-1, log=True)

        # L-BFGS only where it is actually attractive
        if n_samples < 1000:
            solver = trial.suggest_categorical('solver', ['adam', 'lbfgs'])
        else:
            solver = 'adam'
            trial.set_user_attr('solver', solver)
        if solver == 'adam':
            # Use your sample-size-dependent batch search here
            if n_samples < 100:
                batch_size = 8
                trial.set_user_attr('batch_size', batch_size)
            elif n_samples < 500:
                batch_size = trial.suggest_categorical('batch_size',[16, 32])
            else:
                batch_size = trial.suggest_categorical('batch_size', [32, 64, 128])

            learning_rate_init = trial.suggest_float('learning_rate_init', 1e-4, 1e-2, log=True)
            early_stopping = True
        else:
            # Ignored by L-BFGS anyway
            batch_size = 'auto'
            learning_rate_init = 0.001
            early_stopping = False
            trial.set_user_attr('batch_size', batch_size)
            trial.set_user_attr('learning_rate_init', learning_rate_init)

        hyperparams = {
            'hidden_layer_sizes': hidden_layer_sizes,
            'activation': activation,
            'solver': solver,
            'alpha': alpha,
            'learning_rate_init': learning_rate_init,
            'max_iter': 500,
            'random_state': self.seed,
            'batch_size': batch_size,
            'early_stopping': early_stopping,
            'n_iter_no_change': 10
        }
        return hyperparams

    def _generate_hyperparams_gnb(self, trial):
        var_smoothing = trial.suggest_float('var_smoothing', 1e-10, 1e-5, log = True)
        hyperparams = {
            'var_smoothing': var_smoothing
        }
        return hyperparams
    
    def _generate_hyperparams_rf(self, trial):
        n_estimators = trial.suggest_categorical('n_estimators', [10, 25, 50, 100])
        criterion = trial.suggest_categorical('criterion', ['gini', 'log_loss'])
        max_depth = trial.suggest_int('max_depth', 2, 15)
        min_samples_split = trial.suggest_categorical('min_samples_split', [2, 5, 10])
        min_samples_leaf = trial.suggest_int("min_samples_leaf", 1, 10)
        max_features = trial.suggest_categorical("max_features", ["sqrt", "log2", None])
        class_weight = 'balanced'
        trial.set_user_attr('class_weight', class_weight)
        hyperparams = {
            'n_estimators': n_estimators,
            'criterion': criterion,
            'max_depth': max_depth,
            'min_samples_split': min_samples_split,
            'class_weight': class_weight,
            'random_state': self.seed,
            'min_samples_leaf': min_samples_leaf,
            'max_features': max_features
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

        # Fitting the model with the current hyperparams
        model = None
        try:
            model = deepcopy(self.base_model)
            model.set_params(**hyperparams)
            model.fit(self.trainX, self.trainY)
            # Evaluating the predictions
            preds = batch_predict(model = model, X = self.testX, batch_size = 5000)
            score = self.obj_function(self.testY, preds)
            if trial.should_prune():
                raise optuna.TrialPruned()
        except optuna.TrialPruned:
            raise
        except Exception as e:
            trial.set_user_attr("error", str(e))
            return 1e8 if self.opt_direction == 'minimize' else -1e8
        finally:
            if model is not None:
                del model

        return score

    def run_optimisation(self, **kwargs):
        """
            Running the optimisation through optuna
        """

        default_n_jobs = int(
            os.environ.get(
                'OPTUNA_BASELINE_N_JOBS',
                os.environ.get('OPTUNA_N_JOBS', self.configs.baseline_models.opt.get('n_jobs', 1))
            )
        )
        n_jobs = int(kwargs.get('n_jobs', default_n_jobs))
        timeout = resolve_optuna_timeout(
            'OPTUNA_BASELINE_TIMEOUT',
            self.configs.baseline_models.opt.get('timeout', None),
            kwargs.get('timeout', None),
        )

        self.study = optuna.create_study(direction = self.opt_direction,
                                         sampler = optuna.samplers.TPESampler(seed = self.seed, warn_independent_sampling = False),
                                         pruner = optuna.pruners.MedianPruner(n_startup_trials = 10, n_warmup_steps = 5, interval_steps = 10),
                                         load_if_exists = False)
        self.study.optimize(self.objective,
                            n_trials = kwargs.get('n_trials', self.configs.baseline_models.opt.n_trials),
                            timeout = timeout,
                            n_jobs = n_jobs,
                            callbacks = [EarlyStoppingCallback(patience = self.configs.baseline_models.opt.patience), self.log_trial])


    def store_opt_results(self, store_params: bool = True):
        """
            Store the results from the optimisation process, based on the optuna study
            Args:
                - opt_name: name of the folder used to store information regarding the optimisation. It is recommended, for instance, that we give the name of the dataset to the folder, for instance
                - store_params: Flag that enables storage, in a yaml file, of the optimised hyperparams for the DECODE model + additional info
        """

        # Creating a dataframe with results
        other_params = {'obj_function': self.obj_function_name, 'opt_direction': self.opt_direction}
        rows = []
        for trial in self.study.trials:
            row = {'trial_no': trial.number, **trial.params, **trial.user_attrs, **other_params, 'test_score': trial.value}
            rows.append(row)
        df = pd.DataFrame(rows)
        if not df.empty:
            cols_to_delete = [col for col in df.columns if 'aux' in col]
            df.drop(columns = cols_to_delete, inplace = True)
            df = df.sort_values(by = 'test_score', ascending = (self.opt_direction == 'minimize'), na_position = 'last').reset_index(drop = True)

        # Storing the df in the specific folder
        target_folder_name = os.path.join(self.configs.folders.optimisations, 'baseline', self.ds_name, f"seed_{self.seed}", self.model_name)
        safe_makedirs(target_folder_name)
        df.to_csv(os.path.join(target_folder_name, 'opt_results.csv'))

        # Storing the yaml with main information
        if store_params:
            completed_trials = [
                t for t in self.study.trials
                if t.state == optuna.trial.TrialState.COMPLETE and 'error' not in t.user_attrs
            ]
            if not completed_trials:
                raise RuntimeError(f"No successful Optuna trials for baseline model '{self.model_name}' on dataset '{self.ds_name}'.")

            best_trial = (
                min(completed_trials, key = lambda t: t.value)
                if self.opt_direction == 'minimize'
                else max(completed_trials, key = lambda t: t.value)
            )
            store_hyperparams = Munch()
            store_hyperparams.model_name = self.model_name
            store_hyperparams.dataset_name = self.ds_name
            store_hyperparams.final_res = float(np.round(best_trial.value, 3))
            store_hyperparams.opt_metric = str(self.obj_function_name)
            # Storing the best hyperparams (with some cleaning to avoid auxiliary optimisation params)
            study_best_params = dict(best_trial.params)
            for key in list(study_best_params.keys()):
                if 'aux' in key or 'size_1' in key or 'hidden_layer_ratio' in key:
                    del study_best_params[key]
            # Adding user attributes
            study_best_params.update(best_trial.user_attrs)
            store_hyperparams.hyperparams = Munch(study_best_params)
            if 'error' in store_hyperparams.hyperparams:
                del store_hyperparams.hyperparams['error']
            store_hyperparams_dict = store_hyperparams.toDict()
            store_hyperparams_dict = make_serializable(store_hyperparams_dict)
            with open(os.path.join(target_folder_name, "hyperparams.yaml"), "w") as f:
                yaml.safe_dump(store_hyperparams_dict, f, sort_keys = False)

