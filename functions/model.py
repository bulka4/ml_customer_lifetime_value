import tensorflow as tf


# model which takes as an input continuous and categorical clients features and time series data about sales.It can be used for both
# classification and regression
class Model(tf.keras.layers.Layer):
    def __init__(
        self,
        categorical_features_no_neurons, # list with number of neurons for each layer for input with categorical features
        categorical_features_activations, # list with activation functions for each layer for input with categorical features
        continuous_features_no_neurons, # list with number of neurons for each layer for input with continuous features
        continuous_features_activations, # list with activation functions for each layer for input with continuous features
        lstm_units, # number of units for the lstm layer
        time_series_no_neurons, # list with number of neurons for each layer for input with time series
        time_series_activations, # list with activation functions for each layer for input with time series
        final_no_neurons, # list with number of neurons for each final layer
        final_activations # list with activation functions for each final layer
    ):
        super().__init__()
        
        # layers for input with time series
        self.timeSeriesLayers = []
        for no_neurons, activation in zip(time_series_no_neurons, time_series_activations):
            self.timeSeriesLayers.append(tf.keras.layers.Dense(no_neurons, activation = activation))
            
        self.lstm = tf.keras.layers.LSTM(lstm_units)
        
        # layers for input with categorical features
        self.categoricalFeaturesLayers = []
        for no_neurons, activation in zip(categorical_features_no_neurons, categorical_features_activations):
            self.categoricalFeaturesLayers.append(tf.keras.layers.Dense(no_neurons, activation = activation))
            
        # layers for input with continuous features
        self.continuousFeaturesLayers = []
        for no_neurons, activation in zip(continuous_features_no_neurons, continuous_features_activations):
            self.continuousFeaturesLayers.append(tf.keras.layers.Dense(no_neurons, activation = activation))
            
        # final layers which takes as an input the output from features layers and time series layers
        # Those layers produces the final output of a whole model
        self.finalLayers = []
        for no_neurons, activation in zip(final_no_neurons, final_activations):
            self.finalLayers.append(tf.keras.layers.Dense(no_neurons, activation = activation))
        
    # @tf.function(input_signature=[
    #     tf.TensorSpec(shape=(None, 5), dtype=tf.int64),
    #     tf.TensorSpec(shape=(None, 26), dtype=tf.float64),
    #     tf.TensorSpec(shape=(None, 6, 1), dtype=tf.float64)
    # ])
    def call(self, x_categorical_features, x_continuous_features, x_time_series):
        """
        x_categorical_features.shape = (batch_size, no_categorical_features)
        x_continuous_features.shape = (batch_size, no_continuous_features)
        x_time_series.shape = (batch_size, seq_length, dim)
        
        x_categorical_features is the input with categorical features
        x_continuous_features is the input with continuous features
        x_time_series is the input with time series data
        """
        x_time_series = self.lstm(x_time_series)
        
        for layer in self.timeSeriesLayers:
            x_time_series = layer(x_time_series)
        
        for layer in self.categoricalFeaturesLayers:
            x_categorical_features = layer(x_categorical_features)
            
        for layer in self.continuousFeaturesLayers:
            x_continuous_features = layer(x_continuous_features)
        
        x = tf.concat([x_time_series, x_categorical_features, x_continuous_features], axis = 1)
        
        for layer in self.finalLayers:
            x = layer(x)
            
        return x