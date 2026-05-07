"""
This script trains a model for regression. It is the same model architecture as for the classification. 

    - Here the future_revenue_cluster is not an input for the model (i.e. a revenue cluster predicted by the classification model.)
    - We train the model using data only for one future revenue cluster
    - In this script, we test different batch sizes and learning rates.
    - In the modelRegressionTraining.py script, we use only one batch size and learning rate
"""

from functions import * 

import numpy as np
import pandas as pd
import random

import tensorflow as tf


clients_features = pd.read_json('data/clients_features_30.json')
clients_features = drop_uncorrelated_columns(clients_features, threshold = 0.01)

percentage_dict = {
    'no_sales': 0.99,
    'frequency': 0.99,
    'recency': 0.99,
    'revenue_total': 0.99,
    'future_revenue': 0.99
}
clients_features = remove_outliers(percentage_dict, clients_features)

clustering_dict = {
    'no_sales': [3, 'asc'],
    'frequency': [4, 'asc'],
    'recency': [3, 'desc'],
    'revenue_total': [3, 'asc'],
    'future_revenue': [20, 'asc']
}
clients_features = cluster_columns(clustering_dict, clients_features)

clients_features = dropUniqueColumns(clients_features)
        
categorical_columns, continuous_columns, time_series_columns = prepareColumnsList(clients_features)

# min max scaling
for col in continuous_columns + time_series_columns:
    clients_features = minMaxScaling(clients_features, col)
    
models_performance = []

# for cluster in range(20):
for cluster in [1]:
    print(f'\ncluster nr {cluster}')
    # select customers from only choosen clusters
    indexes = clients_features[clients_features.future_revenue_cluster==cluster].index.tolist()
    random.shuffle(indexes)
    df_cluster = clients_features.loc[indexes[:10000]]
    df_cluster.drop('future_revenue_cluster', axis=1, inplace=True)

    # create training and testing datasets
    x = df_cluster[categorical_columns + continuous_columns + time_series_columns]
    y = df_cluster['future_revenue']
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    
    batch_sizes = [16, 32, 64, 128, 256, 512]
    batch_sizes = choose_batch_sizes(batch_sizes, x_train)
    
    for batch_size in batch_sizes:
        for learning_rate in [0.001, 0.0001]:
            print(f'\nbatch size: {batch_size}')
            print(f'learning rate: {learning_rate}\n')
            # Training the model
            # Sometimes model is not learning and we need to initialize the model once again.
            # Sometimes we need to repeat this a few times
            train_model = True
            no_attempts = 0

            while train_model and no_attempts <= 5:
                model = Model(
                    categorical_features_no_neurons = [100],
                    categorical_features_activations = ['relu'],
                    continuous_features_no_neurons = [100],
                    continuous_features_activations = ['relu'],
                    lstm_units = 200,
                    time_series_no_neurons = [100],
                    time_series_activations = ['relu'],
                    final_no_neurons = [200, 100, 1],
                    final_activations = ['relu', 'relu', 'relu']
                )

                model, epoch_loses = trainModel(
                    x_train, 
                    y_train, 
                    categorical_columns, 
                    continuous_columns, 
                    time_series_columns,
                    optimizer = tf.keras.optimizers.Adam(learning_rate = learning_rate),
                    loss_function = tf.keras.losses.MeanSquaredError(),
                    model = model,
                    epochs = 3,
                    batch_size = batch_size
                )

                # if loss is all the time the same then stop training. Model needs to be initialized and trained again.
                if len(epoch_loses) >= 3 and len(np.unique(epoch_loses)) == 1:
                    no_attempts += 1
                    print(f'\ntraining attempt nr {no_attempts + 1}\n')
                else:
                    train_model = False
                    
            models_performance.append([cluster, batch_size, learning_rate, epoch_loses])

models_performance = pd.DataFrame(models_performance, columns = ['cluster', 'batch_size', 'learning_rate', 'epoch_loses'])
models_performance.to_json('models_performance.json')