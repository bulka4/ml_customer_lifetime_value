"""
This is a script for preparing data for training the model. It saves data as JSON files in the "data" folder:
    - so_data_empower.json
    - so_data_empower_wo_outliers.json
    - clients_features_empower_30.json
    - so_data_moravia.json
    - so_data_moravia_wo_outliers.json
    - clients_features_moravia_30.json
"""

from sql_connector import *
from time import time

from functions.data_preparation import prepare_so_data, remove_so_outliers, prepare_clients_features_dataset


# preparing Empower data
print('preparing empower sales orders data')
stime = time()
so_data_empower = prepare_so_data(
    so_data_json_file = 'data/so_data_empower.json',
    so_data_sql_file = 'sql_queries/so_empower.sql'
)
print(f'finished preparing empower sales orders data in {(time() - stime) // 60} minutes')

so_data_empower_wo_outliers = remove_so_outliers(
    so_data = so_data_empower, 
    so_data_quantile = 0.99, 
    file_name = 'data/so_data_empower_wo_outliers.json'
)

clients_features_empower = prepare_clients_features_dataset(
    so_data = so_data_empower_wo_outliers,
    file_name = 'data/clients_features_empower_30.json',
    no_days_past = 180,
    no_days_future = 180,
    minimalDate1Difference = 10,
    time_interval_length = 30
)

# preparing fMoravia data
print('preparing empower sales orders data')
stime = time()
so_data_moravia = prepare_so_data(
    so_data_json_file = 'data/so_data_moravia.json',
    so_data_sql_file = 'sql_queries/so_moravia.sql'
)
print(f'finished preparing empower sales orders data in {(time() - stime) // 60} minutes')

so_data_moravia_wo_outliers = remove_so_outliers(
    so_data = so_data_moravia, 
    so_data_quantile = 0.99, 
    file_name = 'data/so_data_moravia_wo_outliers.json'
)

clients_features_moravia = prepare_clients_features_dataset(
    so_data = so_data_moravia_wo_outliers,
    file_name = 'data/clients_features_moravia_30.json',
    no_days_past = 180,
    no_days_future = 180,
    minimalDate1Difference = 10,
    time_interval_length = 30
)