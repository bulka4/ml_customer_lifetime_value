import numpy as np
from time import time

import tensorflow as tf


def train_step(
    x_categorical_features,
    x_continuous_features,
    x_time_series,
    y,
    model,
    loss_function, 
    optimizer
):
    """
    Train step for a single batch and epoch.
    """
    # make sure that the types are correct
    y = tf.cast(y, tf.float32)
    
    with tf.GradientTape() as tape:
        prediction = model(x_categorical_features, x_continuous_features, x_time_series)
        loss = loss_function(y, prediction)
            
    variables = model.trainable_variables
    gradients = tape.gradient(loss, variables)
    optimizer.apply_gradients(zip(gradients, variables))
    
    return loss


def trainModel(
    x_train, 
    y_train, 
    categorical_columns, 
    continuous_columns, 
    time_series_columns,
    optimizer,
    loss_function,
    model,
    epochs,
    batch_size = None
):
    if batch_size == None:
        batch_sizes = [16, 32, 64, 128, 256, 512]
        batch_size = batch_sizes[np.argmin([np.abs(55 - len(x_train) / bs) for bs in batch_sizes])]
        print('batch size: ', batch_size)

    x_categorical_features = x_train[categorical_columns].values
    x_continuous_features = x_train[continuous_columns].values
    x_time_series = x_train[time_series_columns].values
    # we need to reshape x_time_series into the (batch, timesteps, no_features). In this case no_features = 1
    x_time_series = np.reshape(x_time_series, [x_time_series.shape[0], x_time_series.shape[1], 1])

    epoch_loses = []
    for epoch in range(epochs):
        stime = time()
        batch_losses = []
        for batch_number in range(len(y_train) // batch_size):
            x_categorical_features_batch = x_categorical_features[batch_number * batch_size : (batch_number + 1) * batch_size, :]
            x_continuous_features_batch = x_continuous_features[batch_number * batch_size : (batch_number + 1) * batch_size, :]
            x_time_series_batch = x_time_series[batch_number * batch_size : (batch_number + 1) * batch_size, :]
            y_batch = y_train[batch_number * batch_size : (batch_number + 1) * batch_size]
            y_batch = np.expand_dims(y_batch, 1)

            batch_loss = train_step(
                x_categorical_features_batch,
                x_continuous_features_batch,
                x_time_series_batch,
                y_batch,
                model,
                loss_function,
                optimizer
            )

            batch_losses.append(batch_loss.numpy())

        epoch_loses.append(batch_loss.numpy())
        print(f'Epoch: {epoch + 1}, batch_loss: {batch_loss}, Time per epoch: {time() - stime}')

        # stop training if there is no significant progress
        if len(epoch_loses) > 10 and epoch_loses[-1] > 0.9999 * np.mean(epoch_loses[-10 : -1]):
            break
            
        # if loss is all the time the same then stop training. Model needs to be initialized and trained again.
        if len(epoch_loses) >= 3 and len(np.unique(epoch_loses)) == 1:
            return model, epoch_loses

    return model, epoch_loses