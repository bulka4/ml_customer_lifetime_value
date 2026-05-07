import pandas as pd
import numpy as np
from datetime import datetime
from dateutil.relativedelta import relativedelta
from tqdm import tqdm
import random
import itertools

from sklearn.cluster import KMeans

from sql_connector import *

import warnings
warnings.filterwarnings("ignore")

def prepare_so_data(
    so_data_json_file = 'data/so_data.json',
    so_data_sql_file = 'sql_queries/so_v1.sql'
):
    """
    This function returns and saves data about sales orders.

    Arguments:
        - so_data_json_file - a file name to which we will save the data about sales orders
        - so_data_sql_file - a file name with a sql query which we will use to create a table with 
            data about sales orders
    """
    # preparing sales orders data
    sql = sql_connector('DNAPROD', 'Stage')
    sql_query_file = f'{so_data_sql_file}'
    with open(sql_query_file, 'r') as file:
        query = file.read()

    so_data = sql.read_query(query)
    so_data.to_json(f'{so_data_json_file}')
    
    return so_data


def remove_so_outliers(
    so_data, 
    so_data_quantile = 0.99, 
    file_name = 'data/so_data_wo_outliers.json'
):
    """
    This function:
        - Removes orders which are outliers for every customer separately from the so_data (table about sales orders prepared by the 
            prepare_so_data function).
        - Returns and saves as JSON the dataset with removed outliers

    Arguments:
        - so_data - table about sales orders prepared by the prepare_so_data function.
        - so_data_quantile - a quantile of the sales orders data which we will drop.
        - file_name - a name of a file where we will save our data with removed outliers.
    """
    for customer, group in tqdm(so_data.groupby('customer')):
        quantile = group.revenue.quantile(so_data_quantile)
        indexes_to_drop = group[group.revenue > quantile].index

        so_data.drop(indexes_to_drop, inplace = True)

    so_data.reset_index(drop = True, inplace = True)
    so_data.to_json(f'{file_name}')
    
    return so_data


def prepare_clients_features_dataset(
    so_data,
    file_name = 'data/clients_features.json',
    no_days_past = 180,
    no_days_future = 180,
    minimalDate1Difference = 10,
    time_interval_length = 30
):
    """
    This function returs and saves as JSON a dataset with clients features using sales orders data created by the prepare_so_data function.
    
    Arguments:
        - file_name - a name of a file to which we will save the data about clients features
        - so_data - a table with sales orders created by the prepare_so_data function
        - no_days_past - indicates how many days of data we will take as input for a model in order to make predictions
        - no_days_future - indicates for how many days we will be predicting revenue
        - minimalDate1Difference - we want to have a difference between date1 for different group fragments 
            equal to at least the minimalDate1Difference
        - time_interval_length - we will be preparing data about revenue for different time intervals. This argument
            indicates how long are those intervals (in days). For example if we choose length 30 then this function 
            will calculate revenues for those time intervals:
                1) 0 - 30 days before the threshold date - so called revenue_interval_1
                2) 30 - 60 days before the threshold date - so called revenue_interval_2
    """
    # preparing clients_features table
    if 'costCenterTypeId' in so_data.columns:
        so_data = pd.get_dummies(so_data, columns = [
            'costCenterTypeId', 'BusinessUnitId', 'projectTypeId'
        ], dtype = float)

    clients_features = []

    for customer, group in tqdm(so_data.groupby('customer')):
        group = group.sort_values('dateAdded')

        # we take data only for customers who made the first order at least 
        # (no_days_past + no_days_future) days ago
        if (datetime.now() - group.dateAdded.iloc[0]).days >= no_days_past + no_days_future - 1:
            date1 = group.dateAdded.iloc[0]
            date2 = date1 + relativedelta(days = no_days_past + no_days_future)
        else:
            continue

        # If for example we are predicting revenue for the next 6 months based on the past 6 months and
        # one customer was buying our services for 2 years then we can create two seperate datasets for that customer.
        # One dataset is for the first year and second one is for the second year. We can use both datasets for training
        # a model.

        while date2 <= datetime.now():
            group_fragment = group[
                (group.dateAdded >= date1)
                & (group.dateAdded < date2)
            ]

            # we take data from before the threshold_date as input for a model and based on that
            # we will make predictions for revenue after the threshold_date
            threshold_date = date1 + relativedelta(days = no_days_past)

            # to calculate the recency, frequency and monetary value we take into consideration only
            # the data before the threshold date
            group_past = group_fragment[group_fragment.dateAdded < threshold_date]

            group_future = group_fragment[
                (group_fragment.dateAdded >= threshold_date)
                & (group_fragment.dateAdded < date2)
            ]

            lastPurchaseDate = group_past.dateAdded.iloc[-1]
            recency = (threshold_date - lastPurchaseDate).days
            no_sales = len(group_past)
            frequency = no_sales / no_days_past
            revenue_total = group_past.revenue.sum()

            row = [customer, recency, no_sales, frequency, revenue_total]
            columns = ['customer', 'recency', 'no_sales', 'frequency', 'revenue_total']

            for column in so_data.columns:
                if ('costCenterTypeId' in column
                    or 'BusinessUnitId' in column
                    or 'projectTypeId' in column
                   ):
                    Sum = group_past[column].sum()
                    row.append(Sum)
                    columns.append(f'no_{column}')

            # preparing data about revenues for different time intervals
            for i in range(no_days_past // time_interval_length):
                time_interval_data = group_past[
                    (group_past.dateAdded.apply(lambda x: (threshold_date - x).days) <= (i + 1) * time_interval_length) &
                    (group_past.dateAdded.apply(lambda x: (threshold_date - x).days) > i * time_interval_length)
                ]
                row.append(time_interval_data.revenue.sum())
                columns.append(f'revenue_interval_{i + 1}')

            # calculating future revenue after the threshold date. This is the value which we will try to predict
            if len(group_future) > 0:
                future_revenue = group_future.revenue.sum()
            else:
                future_revenue = 0

            row.append(future_revenue)
            columns.append('future_revenue')
            clients_features.append(row)

            # we want to have a difference between date1 for different group fragments equal to at least the minimalDate1Difference
            df = group[group.dateAdded >= date1 + relativedelta(days = minimalDate1Difference)]
            if len(df) > 0:
                date1 = df.dateAdded.iloc[0]
                date2 = date1 + relativedelta(days = no_days_past + no_days_future)
            else:
                break


    clients_features = pd.DataFrame(clients_features)
    clients_features.columns = columns
    clients_features.to_json(f'{file_name}')

    return clients_features


def create_future_revenue_clusters(clients_features):
    """
    This function clusters customers based on their future revenue. We can predict those clusters
    with a machine learning model.

    clients_features argument is a table created by the prepare_clients_features_dataset function
    """
    # creating the future revenue cluster
    clients_features['future_revenue_cluster'] = 0

    df = clients_features.sort_values('future_revenue')

    cluster_number = 0
    i = 0
    while i < len(df):
        revenue_min = df.future_revenue.iloc[i]
        revenue_max = revenue_min
        j = i + 1

        while (revenue_max <= revenue_min * 10
               or revenue_max <= 1000
              ) and j < len(df):
            revenue_max = df.future_revenue.iloc[j]
            j += 1

        indexes = df.index[i : j]
        clients_features.loc[indexes, 'future_revenue_cluster'] = cluster_number

        cluster_number += 1
        i = j

    return clients_features


def drop_uncorrelated_columns(clients_features, threshold = 0.01):
    """
    Dropping columns which are uncorrelated with the target variable we want to predict (future revenue) from the clients_features 
    table which is created by the prepare_clients_features_dataset function
    """
    for col in clients_features.columns:
        if col in ['customer', 'future_revenue']:
            continue

        corr = np.corrcoef(clients_features.future_revenue.values, clients_features[col].values)[0,1]
        if np.abs(corr) < threshold:
            print('dropping uncorrelated column ', col)
            clients_features.drop(col, axis = 1, inplace = True)

    return clients_features


def remove_outliers(percentage_dict, clients_features):
    """
    removing outliers from the clients_features table

    Percentage_dict argument indicates how many percent of rows with the smallest values we want to leave
    The rest, biggest values will be removed.
    for example if percentage_dict['no_sales'] = 0.9 that means that we will leave 90% of rows 
    with the smallest values in the 'no_sales' column in the clients_features table. The rest 10% 
    of the rows with the biggest values in that column will be removed.
    """

    for i, (column, percentage) in enumerate(percentage_dict.items()):
        quantile = clients_features[column].quantile(percentage)
        clients_features = clients_features[clients_features[column].apply(lambda x: x <= quantile)]

    clients_features.reset_index(drop = True, inplace = True)

    return clients_features


def cluster_columns(clustering_dict, dataframe):
    """
    This function will apply k means clustering in order to cluster a given dataframe based on
    different columns. For each column we will be performing clustering seperately. 
    
    The clustering_dict argument indicates how many clusters we want to create for each column and if they should be 
    ordered ascending or descending (ascending means that clusters with bigger cluster number will contain bigger values). 
    
    It has the following format:
    clustering_dict = {
        'column1': [4, 'asc'],
        'column2': [3, 'desc']
    }
    
    This function will create two new columns column1_cluster and column2_cluster with cluster numbers.

    clustering_dict argument is a dictionary such that clustering_dict[column_name] indicates
    how many clusters we want to create for a choosen column and if they should be orderd asending or descending.

    dataframe argument is a dataframe with columns based on which we want to perform clustering.
    """
    for column in clustering_dict.keys():
        df = dataframe[[column]]
        ascending = clustering_dict[column][1] == 'asc'
        kmeans = KMeans(
            n_clusters = clustering_dict[column][0], 
            max_iter=1000
        ).fit(df)
        dataframe[f'{column}_cluster'] = kmeans.labels_
        dataframe[f'{column}_cluster'] = reorder_clusters(dataframe[[column, f'{column}_cluster']], ascending = ascending)

    dataframe['overallScore'] = dataframe[[
        f'{col}_cluster' for col in clustering_dict.keys()
    ]].apply(lambda x: x.sum(), axis = 1)

    return dataframe



def reorder_clusters(df, ascending):
    """
    reordering cluster numbers such that:
    - if ascending argument = True then clusters with a higher cluster numbers will contain higher values
    - if ascending argument = False then clusters with a higher cluster numbers will contain smaller values 

    df argument is a dataframe where we want to change cluster numbers
    It is a dataframe with only two columns where the first column contains values based on which clustering 
    were performed and in the second column there are cluster numbers which we want to change
    This function returns a column with changed cluster numbers
    """
    clusters_means = []

    for cluster in df[df.columns[1]].unique():
        clusters_means.append([cluster, df[df[df.columns[1]] == cluster][df.columns[0]].mean()])

    clusters_means = pd.DataFrame(clusters_means)
    # now clusters_means[0] are the old cluster numbers
    # and cluster_means[1] are corresponding mean values

    clusters_means = clusters_means.sort_values(by = 1, ascending = ascending).reset_index()
    # now clusters_means.index are the new cluster numbers

    # new_clusters_mapping[old_cluster_number] = new_cluster_number
    new_clusters_mapping = {}

    for i, row in clusters_means.iterrows():
        new_clusters_mapping[row[0]] = i

    df[df.columns[1]] = df[df.columns[1]].apply(lambda x: new_clusters_mapping[x])

    return df[df.columns[1]]


# create lists of categorical, continuous and time series columns names.
# Those columns lists are needed in order to prepare an input for a model
def prepareColumnsList(clients_features):
    categorical_columns = []
    for col in clients_features.columns:
        if ('cluster' in col or col == 'overallScore') and col != 'future_revenue_cluster':
            categorical_columns.append(col)

    continuous_columns = []
    for col in clients_features.columns:
        if (('no' in col \
             or col in ['recency', 'no_sales', 'frequency', 'revenue_total'] \
            )
            and col != 'no_sales_cluster'
           ):
            continuous_columns.append(col)

    time_series_columns = []
    for col in clients_features.columns:
        if 'revenue_interval' in col:
            time_series_columns.append(col)
            
    return categorical_columns, continuous_columns, time_series_columns


# dropping columns where there is the same values in every row
def dropUniqueColumns(clients_features):
    for col in clients_features.columns:
        if clients_features[col].nunique() <= 1:
            print('dropping column with only one unique value: ', col)
            clients_features.drop(col, axis = 1, inplace = True)
            
    return clients_features


def minMaxScaling(clients_features, col):
    if clients_features[col].nunique() <= 1:
        clients_features[col] = 1
    else:
        Min = clients_features[col].min()
        Max = clients_features[col].max()

        clients_features[col] = clients_features[col].apply(lambda x: (x - Min) / (Max - Min))
        
    return clients_features



def train_test_split_classification(
    clients_features, 
    column = 'future_revenue_cluster', 
    training_dataset_size = 0.8
):
    """
    If clients_features[column] is imbalanced, this function will create multiple subsets of clients_features table such that
    in every subset subset[column] is balanced.
    
    column argument is a column with classes which we want to predict.
    
    training_dataset_size argument indicates how many percent of rows of the original dataset will be set as a training dataset
    """
    # prepare the testing dataset
    indexes = clients_features.index.values
    random.shuffle(indexes)

    test_indexes = indexes[int(len(indexes) * training_dataset_size) : ]
    test_dataset = clients_features.loc[test_indexes]

    # prepare training subsets such that there is a similar amount of data samples for each class in each subset
    train_indexes = indexes[ : int(len(indexes) * training_dataset_size)]
    train_dataset = clients_features.loc[train_indexes]

    subset_size = np.inf
    for cluster in clients_features[column].unique():
        indexes = train_dataset[train_dataset[column] == cluster].index
        if len(indexes) < subset_size:
            subset_size = len(indexes)

    train_subsets = []

    # Preparing the indexes_classes which is a dictionary with keys for each class from the clients_features[column].
    # indexes_classes[class] is a list of lists of similar length with indexes of rows from the clients_features
    # where clients_features[column] = class
    # That means that clients_features.loc[indexes_classes[class], column] = class
    indexes_classes = {}

    for Class in train_dataset[column].unique():
        indexes = train_dataset[train_dataset[column] == Class].index
        indexes_classes[Class] = []

        # below code is quite complex but it makes sure that in each subset there is similar amount of each class
        rest = len(indexes) % subset_size
        if rest == 0:
            no_subsets = len(indexes) // subset_size
            subset_size_class = subset_size
        else:
            if rest > subset_size // 2:
                no_subsets = max(len(indexes) // subset_size, 1) + 1
                subset_size_class = subset_size - int((subset_size * no_subsets - len(indexes)) / no_subsets)
            else:
                no_subsets = max(len(indexes) // subset_size, 1)
                subset_size_class = subset_size + int((len(indexes) - subset_size * no_subsets) / no_subsets)

        if no_subsets == 1:
            indexes_classes[Class].append(indexes)
        else:
            for i in range(no_subsets):
                if i != no_subsets - 1:
                    indexes_classes[Class].append(indexes[i * subset_size_class : (i + 1) * subset_size_class])
                else:
                    indexes_classes[Class].append(indexes[i * subset_size_class : ])

    # preparing subsets
    classes = list(indexes_classes.keys())

    args = [
        [i for i in range(len(indexes_classes[classes[j]]))]
        for j in range(len(classes))
    ]
    product = itertools.product(*args, repeat = 1)

    for i, prod in enumerate(product):
        if i == 100:
            break

        indexes = np.array([])
        for j, k in enumerate(prod):
            indexes = np.concatenate((indexes, indexes_classes[classes[j]][k]))

        random.shuffle(indexes)
        train_subsets.append(train_dataset.loc[indexes])
                
    return train_subsets, test_dataset


def choose_batch_sizes(batch_sizes, x_train):
    batch_sizes_new = []
    for bs in batch_sizes:
        if 25 < len(x_train) / bs < 100:
            batch_sizes_new.append(bs)

    return batch_sizes_new


