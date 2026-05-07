"""
This script:
    - trains a model for classification - predicting a revenue range. It will be saved as models/modelClassification.
    - Creates a confusion matrix about model performance and saves it as a heatmap image
"""

import tensorflow as tf
import pandas as pd
import numpy as np

from functions.data_preparation import *
from functions.model import Model
from functions.model_training import trainModel


# the best option so far: epochs = 50, batch_size = 512, learning_rate = 0.0001
epochs = 50
batch_size = 512
learning_rate = 0.001

# Read data with prepared features and target variable (prepared by the dataPreparation.py script)
clients_features = pd.read_json('data/clients_features_30.json')

# Drop columns which are uncorellated with the target variable we will be predicting
clients_features = drop_uncorrelated_columns(clients_features, threshold = 0.01)

# Remove outliers. The percentage_dict specifies what percentage of data samples with the smallest values we want to leave
percentage_dict = {
    'no_sales': 0.99,
    'frequency': 0.99,
    'recency': 0.99,
    'revenue_total': 0.99,
    'future_revenue': 0.99
}
clients_features = remove_outliers(percentage_dict, clients_features)

# Cluster continuous features to create categorical ones (clusters will be different categories).
# clustering_dict indicates how many clusters to create and if they should be ordered ascending or descending 
# (ascending means that clusters with bigger cluster number will contain bigger values). 
clustering_dict = {
    'no_sales': [3, 'asc'],
    'frequency': [4, 'asc'],
    'recency': [3, 'desc'],
    'revenue_total': [3, 'asc'],
    'future_revenue': [20, 'asc']
}
clients_features = cluster_columns(clustering_dict, clients_features)

# dropping columns where there is the same values in every row
clients_features = dropUniqueColumns(clients_features)

# remove samples with the most popular future revenue clusters
for cluster in clients_features.future_revenue_cluster.unique():
    indexes = clients_features[clients_features.future_revenue_cluster == cluster].index.tolist()
    random.shuffle(indexes)
    if len(indexes) > 10000:
        clients_features = clients_features.drop(indexes[ : len(indexes) - 10000])

# create lists of categorical, continuous and time series columns names
categorical_columns, continuous_columns, time_series_columns = prepareColumnsList(clients_features)
        
for col in continuous_columns + time_series_columns:
    clients_features = minMaxScaling(clients_features, col)
    
train_subsets, test_dataset = train_test_split_classification(
    clients_features, 
    column = 'future_revenue_cluster', 
    training_dataset_size = 0.8)

no_clusters = train_subsets[0]['future_revenue_cluster'].nunique()

model = Model(
    categorical_features_no_neurons = [100],
    categorical_features_activations = ['relu'],
    continuous_features_no_neurons = [100],
    continuous_features_activations = ['relu'],
    lstm_units = 200,
    time_series_no_neurons = [100],
    time_series_activations = ['relu'],
    final_no_neurons = [200, 100, no_clusters],
    final_activations = ['relu', 'relu', 'softmax']
)

for i, subset in enumerate(train_subsets):
    x_train = subset.drop(['parentClientName', 'future_revenue_cluster'], axis=1)
    y_train = subset['future_revenue_cluster']
    
    subset_stime = time()
    
    model, _ = trainModel(
        x_train, 
        y_train, 
        categorical_columns, 
        continuous_columns, 
        time_series_columns,
        epochs = 20,
        optimizer = tf.keras.optimizers.Adam(learning_rate = 0.001),
        loss_function = tf.keras.losses.SparseCategoricalCrossentropy(),
        model = model
    )
    
    print(f'\nfinished training on the subset nr {i}, time per subset: {time() - subset_stime}\n')

tf.saved_model.save(model, 'models/modelClassification')

# check model's accuracy and confusion matrix
fig, axes = plt.subplots(figsize = (20, 10))

x_categorical_features = test_dataset[categorical_columns].values
x_continuous_features = test_dataset[continuous_columns].values
x_time_series = test_dataset[time_series_columns].values
# we need to reshape x_time_series into the (batch, timesteps, no_features). In this case no_features = 1
x_time_series = np.reshape(x_time_series, [x_time_series.shape[0], x_time_series.shape[1], 1])
y = test_dataset['future_revenue_cluster'].values

prediction = model(x_categorical_features, x_continuous_features, x_time_series)
prediction = np.argmax(prediction, axis = 1)

# Create a confusion matrix and save it as a heatmap image
df = pd.DataFrame(confusion_matrix(y, prediction))
df.index = [f'true cluster {i}' for i in range(test_dataset['future_revenue_cluster'].nunique())]
df.columns = [f'predicted cluster {i}'for i in range(test_dataset['future_revenue_cluster'].nunique())]

Map = sns.heatmap(df, annot = True, fmt = '.0f')

fig = Map.get_figure()
fig.savefig('plots/heatmap.png')

print("model's accuracy: ", len(y[prediction == y]) / len(y))