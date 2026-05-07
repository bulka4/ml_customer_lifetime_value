"""
Another version of training the model for regression. It is the same model architecture as for the classification. 

    - Here the future_revenue_cluster is not an input for the model (i.e. a revenue cluster predicted by the classification model.)
    - We train the model using data only for one future revenue cluster
    - In this script, we use only one batch size and learning rate.
    - In the modelRegressionTestingParameters.py script, we test different batch sizes and learning rates
"""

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
    
models_rmse = []
    
# for cluster in range(20):
for cluster in [15]:
    # select customers from only choosen clusters
    indexes = clients_features[clients_features.future_revenue_cluster==cluster].index.tolist()
    random.shuffle(indexes)
    df_cluster = clients_features.loc[indexes[:10000]]
    df_cluster.drop('future_revenue_cluster', axis=1, inplace=True)

    # create training and testing datasets
    x = df_cluster[categorical_columns + continuous_columns + time_series_columns]
    y = df_cluster['future_revenue']
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    
    # Training the model
    # Sometimes model is not learning and we need to initialize the model once again.
    # Sometimes we need to repeat this a few times
    train_model = True
    no_attempts = 0

    while train_model and no_attempts < 10:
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
            epochs = 20,
            optimizer = tf.keras.optimizers.Adam(learning_rate = 0.001),
            loss_function = tf.keras.losses.MeanSquaredError(),
            model = model
        )
        
        # if loss is all the time the same then stop training. Model needs to be initialized and trained again.
        if len(epoch_loses) >= 3 and len(np.unique(epoch_loses)) == 1:
            no_attempts += 1
            print(f'\ntraining attempt nr {no_attempts + 1}\n')
        else:
            train_model = False
      
    tf.saved_model.save(model, f'models/modelRegressionCluster_{cluster}')
    
    # checking root mean squared error
    x_categorical_features = x_test[categorical_columns].values
    x_continuous_features = x_test[continuous_columns].values
    x_time_series = x_test[time_series_columns].values
    # we need to reshape x_time_series into the (batch, timesteps, no_features). In this case no_features = 1
    x_time_series = np.reshape(x_time_series, [x_time_series.shape[0], x_time_series.shape[1], 1])

    y = y_test.values
    pred = model(x_categorical_features, x_continuous_features, x_time_series).numpy().flatten()

    rmse = np.sqrt(np.mean((y - pred) ** 2))
    models_rmse.append([cluster, y_test.min(), y_test.max(), rmse])
    models_rmse = pd.DataFrame(models_rmse, columns = ['cluster', 'revenue_min', 'revenue_max', 'rmse'])
    models_rmse.to_json('models_rmse.json')