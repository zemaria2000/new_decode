"""
    Class for the mixed ae model
"""

import numpy as np
# Neural networks and DL 
import keras
from keras import layers, models, regularizers, callbacks, optimizers, losses, initializers
from decode_comparison.utils import load_configs, load_processed_data, load_ds_info, load_scaler, scale_data
import tensorflow as tf
from sklearn.preprocessing import OneHotEncoder


# Function required to prepare data for the mixed autoencoder
def prepare_data(X: np.ndarray, ds_info, return_info: bool = False):
    """
        Function to prepare the data for the mixed autoencoder. Namely, it will conduct the one-hot encoding of the categorical features and scale the numerical features.
    """

    # numerical and categorical feature definition
    num_idx = [i for i, t in enumerate(ds_info.feature_types) if t == 'N']
    cat_idx = [i for i, t in enumerate(ds_info.feature_types) if t == 'C']
    n_numerical_features = len(num_idx)

    X_num = X[:, num_idx].astype(np.float32)

    # defining the categorical values/features
    
    category_values = {
        idx: ds_info.n_cat_values[idx] for idx in cat_idx
    } 
    category_sizes = [category_values[idx] for idx in cat_idx]

    X_cat_onehot = np.empty((X.shape[0], 0), dtype = np.float32)
    y_ae = {}

    # directly processing numerical inputs
    if len(num_idx) > 0:
        y_ae['numerical'] = X_num

    # processing categorical inputs
    for j, idx in enumerate(cat_idx):

        allowed_vals = np.arange(category_values[idx])

        encoder = OneHotEncoder(categories = [allowed_vals], sparse_output = True, handle_unknown = 'ignore')
        encoded_data = encoder.fit_transform(X[:, idx].reshape(-1, 1)).toarray().astype(np.float32)

        X_cat_onehot = np.hstack((X_cat_onehot, encoded_data))
        y_ae[f"cat_{j}"] = encoded_data

    X_ae = np.hstack((X_num, X_cat_onehot)).astype(np.float32)
    if return_info:
        return X_ae, y_ae, category_values, category_sizes, n_numerical_features
    else:
        return X_ae, y_ae


def build_model(
                input_shape,
                n_numerical_features,
                category_sizes,
                hidden_layers: list = [64, 32],
                latent_dim: int = 5,
                activation: str = 'leaky_relu',
                dropout_rate: float = 0.0,
                l1_reg: float = 0.000,
                l2_reg: float = 0.001,
                lr: float = 0.001,
                seed: int = 42,
                show_summary: bool = False,
                ):

    """
        Building the mixed autoencoder model
    """

    keras.utils.set_random_seed(seed)

    # Regularizer
    kernel_reg = None
    if l1_reg > 0 or l2_reg > 0:
        kernel_reg = regularizers.L1L2(l1 = l1_reg, l2 = l2_reg)

    # Encoder
    inputs = layers.Input(shape=input_shape, name='encoder_input')
    x = inputs
    for i, units in enumerate(hidden_layers):
        x = layers.Dense(units, activation=activation, kernel_initializer=initializers.HeNormal(), kernel_regularizer = kernel_reg, name=f'encoder_dense_{i}')(x)
        if dropout_rate > 0:
            x = layers.Dropout(dropout_rate, name=f'encoder_dropout_{i}')(x)

    latent_space = layers.Dense(latent_dim, activation='linear', kernel_initializer=initializers.HeNormal(), name='latent_space')(x)
    encoder = models.Model(inputs=inputs, outputs=latent_space, name='encoder')

    # Decoder
    decoder_input = layers.Input(shape=(latent_dim,), name='decoder_input')
    x = decoder_input
    for i, units in enumerate(reversed(hidden_layers)):
        x = layers.Dense(units, activation=activation, kernel_initializer=initializers.HeNormal(), kernel_regularizer=kernel_reg, name=f'decoder_dense_{i}')(x)

    # handling now the decoder outputs both numerical and categorical features
    decoder_outputs = {}

    # in case we have continuous features
    if n_numerical_features > 0:
        decoder_outputs['numerical'] = layers.Dense(n_numerical_features, activation='linear', kernel_initializer=initializers.HeNormal(), name='numerical')(x)

    # handling the categorical features
    for j, n_categories in enumerate(category_sizes):
        decoder_outputs[f"cat_{j}"] = layers.Dense(n_categories, activation = 'softmax', kernel_initializer = initializers.HeNormal(), name = f'cat_{j}')(x)

    decoder = models.Model(inputs = decoder_input, outputs = decoder_outputs, name = 'decoder')

    # Autoencoder
    encoded = encoder(inputs)
    decoded = decoder(encoded)
    autoencoder = models.Model(inputs = inputs, outputs = decoded, name = 'mixed_ae')

    # Loss functions and metrics - give weights to different losses based on the number of features from each type
    n_features = n_numerical_features + len(category_sizes)
    loss_weights = {}
    if n_numerical_features > 0:
        loss_weights['numerical'] = n_numerical_features / n_features
    for j, n_categories in enumerate(category_sizes):
        loss_weights[f"cat_{j}"] = 1 / n_features
    
    loss_functions, metrics = dict(), dict()
    if n_numerical_features > 0:
        loss_functions['numerical'] = losses.MeanSquaredError()
        metrics['numerical'] = [keras.metrics.MeanAbsoluteError()]
    for j in range(len(category_sizes)):
        loss_functions[f"cat_{j}"] = losses.CategoricalCrossentropy()
        metrics[f"cat_{j}"] = [keras.metrics.CategoricalAccuracy()]

    # Compiling the model
    autoencoder.compile(
        optimizer = optimizers.Adam(learning_rate=lr),
        loss = loss_functions,
        loss_weights = loss_weights,
        metrics = metrics
    )

    if show_summary:
        autoencoder.summary()

    return autoencoder, encoder, decoder


def fit_model(
                X: np.ndarray, 
                epochs: int = 100, 
                batch_size: int = 32, 
                validation_split: float = 0.2, 
                verbose: int = 1,
                seed: int = 42,
                patience: int = 5,
                **hyperparams):

    """
        Function to fit the mixed autoencoder model
    """

    # preparing the data
    X_ae, y_ae, category_values, category_sizes, n_numerical_features = prepare_data(X)

    # building the model
    autoencoder, encoder, decoder = build_model(
        input_shape = (X_ae.shape[1], ),
        n_numerical_features = n_numerical_features,
        category_sizes = category_sizes,
        seed = seed,
        **hyperparams
    )

    # fitting the model
    history = autoencoder.fit(
        X_ae,
        y_ae,
        batch_size = batch_size,
        epochs = epochs,
        shuffle = True,
        verbose = verbose,
        validation_split = validation_split,
        callbacks = [
            callbacks.EarlyStopping(
                monitor = 'val_loss', 
                patience = patience, 
                restore_best_weights = True),
            # callbacks.ReduceLROnPlateau(
            #     monitor = 'val_loss',
            #     factor = 0.5,
            #     patience = 5,
            #     min_lr = 1e-6,
            #     mode = 'min',
            #     verbose = 1
            # )
        ]
    )

    return autoencoder, encoder, decoder, history


def transform_preds(preds, ds_info):

    """
        Function to predict the mixed autoencoder model
    """

    # Outputting the predictions through their original format
    num_feature_idx = [i for i, t in enumerate(ds_info.feature_types) if t == 'N']
    cat_feature_idx = [i for i, t in enumerate(ds_info.feature_types) if t == 'C']

    if isinstance(preds, dict):
        if not preds:
            raise ValueError("Empty prediction dictionary received from autoencoder.")
        n_samples = next(iter(preds.values())).shape[0]
    else:
        n_samples = preds.shape[0]
        if len(num_feature_idx) > 0 and len(cat_feature_idx) == 0:
            preds = {'numerical': preds}
        elif len(cat_feature_idx) == 1 and len(num_feature_idx) == 0:
            preds = {'cat_0': preds}
        else:
            raise ValueError("Expected dict predictions for multi-output mixed autoencoder.")

    final_preds = np.zeros((n_samples, len(ds_info.feature_types)))
    # handling the numerical features
    if num_feature_idx:
        final_preds[:, num_feature_idx] = preds['numerical']
    # handling the categorical features
    for j, idx in enumerate(cat_feature_idx):
        prob_feat_data = preds[f'cat_{j}']
        feat_data = np.argmax(prob_feat_data, axis = 1)
        final_preds[:, idx] = feat_data

    return final_preds


if __name__ == '__main__':

    ds_name = 'churn'

    configs = load_configs()
    _, _, X, _, _, _ = load_processed_data(ds_name = ds_name, data_path = configs.folders.data)
    scaler = load_scaler(ds_name = ds_name, data_path = configs.folders.data)
    ds_info = load_ds_info(ds_name = ds_name, data_path = configs.folders.data)
    X = scale_data(X, scaler, ds_info)

    X_ae, y_ae, category_values, category_sizes, n_numerical_features = prepare_data(X, ds_info)
    ae, encoder, decoder = build_model(
        input_shape = (X_ae.shape[1], ),
        n_numerical_features = n_numerical_features,
        category_sizes = category_sizes,
        hidden_layers = [64, 16, 8],
        latent_dim = 4,
        activation = 'leaky_relu',
        seed = 127
    )
    history = ae.fit(X_ae, y_ae,
           batch_size = 128,
           epochs = 100,
           validation_split = 0.2,
           shuffle = True,
           verbose = 1)
    preds = ae.predict(X_ae)
    
    pred_targets = transform_preds(preds, ds_info)



    