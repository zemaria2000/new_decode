"""
    Class for the optimisation of the autoencoder model, through optuna.
    Note that only datasets with lower than a specific number of features will be attributed with an autoencoder, just to reduce the size of the latent space. The threshold is set in the configs file
"""

from itertools import combinations
import numpy as np
import os
import pandas as pd
from datetime import datetime
import yaml
from munch import Munch
import optuna
optuna.logging.set_verbosity(optuna.logging.INFO)
from ..utils import load_configs, make_serializable, load_processed_data, load_processed_data, load_ds_info, load_scaler, scale_data
from ..mixed_ae import prepare_data, build_model, transform_preds
from sklearn.model_selection import train_test_split
from keras import callbacks
from sklearn.metrics import mean_squared_error as mse
import keras
import ast
import warnings
warnings.filterwarnings("ignore", module="sklearn")


# Early stopping callback for optuna studies
class EarlyStoppingCallback:
    def __init__(self, patience: int = 20):
        self.patience = patience
        self.best_value = None
        self.counter = 0

    def __call__(self, study, trial):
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


class OptAEMixed:

    def __init__(self, 
                 ds_name: str,):
        """  
            Args:
                - model_name (str): name of the baseline model to be optimised
                - ds_name (str): name of the dataset being used
                - obj_function (str): objective function name compatible with those available in sklearn.metrics. 
        """
        self.configs = load_configs()
        self.ds_name = ds_name

        # Load the data
        _, _, optX, _, _, _ = load_processed_data(ds_name = self.ds_name, data_path = self.configs.folders.data)

        # Load the scaler and dataset info
        self.scaler = load_scaler(ds_name = self.ds_name, data_path = self.configs.folders.data)
        self.ds_info = load_ds_info(ds_name = self.ds_name, data_path = self.configs.folders.data)

        # Scale the data
        optX = scale_data(optX, self.scaler, self.ds_info)

        # Split the data into training and testing (validation) sets for evaluation during optimisation
        trainX, testX = train_test_split(optX, test_size = 0.1, random_state = self.configs.general.seed)        
        
        # Prepare the data for the autoencoder
        self.trainX, self.trainY, self.category_values, self.category_sizes, self.n_numerical_features = prepare_data(trainX, self.ds_info, return_info = True)
        self.testX, self.testY = prepare_data(testX, self.ds_info, return_info = False)



    def generate_hyperparams(self, trial):
        # NOTE: generating the hyperparameters for our Autoencoder model!
        
        # Number of encoder hidden layers
        # n_hidden_layers = trial.suggest_int("n_hidden_layers", 1, 3)
        # Encoder hidden layer sizes
        # We keep the structure compressive by encouraging decreasing sizes
        n_inputs = self.trainX.shape[1]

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
        valid_combinations_hidden = [
            tuple(reversed(combo))
            for depth in range(1, 4)
            for combo in combinations(hidden_layer_choices, depth)
        ]

        selected_combo_hidden_str = trial.suggest_categorical(
            "hidden_layers",
            [str(combo) for combo in valid_combinations_hidden],
        )

        hidden_layers = list(ast.literal_eval(selected_combo_hidden_str))
        # Latent dimension should be smaller than the last encoder layer
        latent_dim = trial.suggest_int("latent_dim", 2, 5)
        # Activation function
        activation = trial.suggest_categorical("activation", ["relu", "leaky_relu", "elu", "tanh", "silu"])
        # Dropout
        dropout_rate = trial.suggest_float("dropout_rate", 0.0, 0.3, step = 0.05)
        # Regularisation
        l1_reg = trial.suggest_categorical("l1_reg", [1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3])
        l2_reg = trial.suggest_categorical("l2_reg", [1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3])
        # Learning rate
        lr = trial.suggest_categorical("lr", [1e-5, 1e-4, 1e-3, 1e-2])

        return {
            "hidden_layers": hidden_layers,
            "latent_dim": int(latent_dim),
            "activation": str(activation),
            "dropout_rate": float(dropout_rate),
            "l1_reg": float(l1_reg),
            "l2_reg": float(l2_reg),
            "lr": float(lr),
            "seed": int(self.configs.general.seed)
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
        try:
            model, _, _ = build_model(input_shape = (self.trainX.shape[1], ),
                                      n_numerical_features = self.n_numerical_features,
                                      category_sizes = self.category_sizes,
                                      **hyperparams)
            # manually defining batch_size based on the number of samples in the training set (to avoid almost full gradient descent for small datasets)
            if self.trainX.shape[0] < 100:
                batch_size = trial.suggest_categorical("batch_size", [8])
            elif self.trainX.shape[0] < 500:
                batch_size = trial.suggest_categorical("batch_size", [16, 32])
            else:
                batch_size = trial.suggest_categorical("batch_size", [16, 32, 64, 128])

            model.fit(self.trainX, 
                      self.trainY, 
                      batch_size = batch_size, 
                      epochs = int(self.configs.ae.opt.epochs) if hasattr(self.configs.ae.opt, 'epochs') else 20,
                      shuffle = True,
                      verbose = 0, 
                      validation_split = 0.1, 
                      callbacks = [callbacks.EarlyStopping(monitor = 'val_loss', 
                                                           patience = int(self.configs.ae.opt.patience) if hasattr(self.configs.ae.opt, 'patience') else 1, 
                                                           restore_best_weights = True)])
            # Evaluating the predictions
            # score_dict = model.evaluate(self.testX, self.testY, verbose = 0, return_dict = True)
            # score = score_dict['loss']
            preds = model.predict(self.testX)
            final_preds = transform_preds(preds, self.ds_info)
            score = mse(self.testX, final_preds)
            keras.backend.clear_session()
            if trial.should_prune():
                raise optuna.TrialPruned()
            del model
        except optuna.TrialPruned:
            del model
            keras.backend.clear_session()
            raise
        except Exception as e:
            trial.set_user_attr("error", str(e))
            del model
            keras.backend.clear_session()
            return 1e8

        keras.backend.clear_session()
        
        return score
        
    def run_optimisation(self, **kwargs):
        """  
            Running the optimisation through optuna
        """
        
        self.study = optuna.create_study(direction = 'minimize', 
                                         sampler = optuna.samplers.TPESampler(seed = self.configs.general.seed, warn_independent_sampling = False),
                                         pruner = optuna.pruners.MedianPruner(n_startup_trials = 10, n_warmup_steps = 5, interval_steps = 10),
                                         load_if_exists = False)
        self.study.optimize(self.objective, 
                            n_trials = kwargs.get('n_trials', self.configs.ae.opt.n_trials),
                            n_jobs = 1, 
                            callbacks = [EarlyStoppingCallback(patience = self.configs.ae.opt.opt_patience)])


    def store_opt_results(self, opt_name: str = None, store_params: bool = True):
        """
            Store the results from the optimisation process, based on the optuna study
            Args:
                - opt_name: name of the folder used to store information regarding the optimisation. It is recommended, for instance, that we give the name of the dataset to the folder, for instance
                - store_params: Flag that enables storage, in a yaml file, of the optimised hyperparams for the DECODE model + additional info
        """

        # Creating a dataframe with results
        df = pd.DataFrame()
        # Other important params
        other_params = {'opt_direction': 'minimize'}
        for i, trial in enumerate(self.study.trials):
            df = pd.concat([df, pd.concat([pd.DataFrame(trial.params, index = [i]), pd.DataFrame([trial.user_attrs], index = [i]), pd.DataFrame(other_params, index = [i]), pd.DataFrame({'test_score': trial.value}, index = [i])], axis = 1)], axis = 0)
        cols_to_delete = [col for col in df.columns if 'aux' in col]
        df.drop(columns = cols_to_delete, inplace = True)
        df = df.sort_values(by = 'test_score', ascending = True)
        df.reset_index(drop = False, inplace = True)
        df.rename(columns = {'index': 'trial_no'}, inplace = True)

        # Storing the df in the specific folder
        target_folder_name = os.path.join(self.configs.folders.optimisations, 'autoencoders', opt_name if opt_name is not None else datetime.now().strftime("%Y-%m-%d %H-%M-%S"))
        os.makedirs(target_folder_name, exist_ok = True)
        df.to_csv(os.path.join(target_folder_name, 'opt_results.csv'))

        # # Building a plot also with optimisation history
        # fig = optuna.visualization.plot_optimization_history(self.study)
        # fig.write_image(os.path.join(target_folder_name, 'opt_history.pdf'))

        # Storing the yaml with main information
        if store_params:
            store_hyperparams = Munch()
            store_hyperparams.ds_name = self.ds_name
            store_hyperparams.final_res = np.round(df.loc[0, 'test_score'], 3)
            # Storing the best hyperparams (with some cleaning to avoid auxiliary optimisation params)
            params_keys = self.study.best_trial.params.keys()
            study_best_params = self.study.best_trial.params 
            for key in list(params_keys):
                if 'aux' in key:
                    del study_best_params[key]
            store_hyperparams.hyperparams = Munch(study_best_params)   
            if 'error' in store_hyperparams.hyperparams:
                del store_hyperparams.hyperparams['error']     
            # Changing the hidden layers from tuple to list for better readibility
            if 'hidden_layers' in store_hyperparams.hyperparams:
                hidden_layers = store_hyperparams.hyperparams['hidden_layers']
                new_hidden_layers = list(ast.literal_eval(hidden_layers))
                store_hyperparams.hyperparams['hidden_layers'] = new_hidden_layers
            store_hyperparams_dict = store_hyperparams.toDict()
            store_hyperparams_dict = make_serializable(store_hyperparams_dict)
            with open(os.path.join(target_folder_name, "hyperparams.yaml"), "w") as f:
                yaml.safe_dump(store_hyperparams_dict, f, sort_keys = False)




