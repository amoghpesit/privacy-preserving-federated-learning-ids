# -*- coding: utf-8 -*-
"""FLWR USING fedavg_Credicard_dataset

FedAvg with CREDITCARD dataset
"""

import os
import pandas as pd
import numpy as np

from google.colab import drive
drive.mount('/content/drive')

df_dataset = pd.read_csv("/content/drive/MyDrive/creditcard-16.csv")

from google.colab import drive
drive.mount('/content/drive')

from sklearn.model_selection import GridSearchCV, train_test_split

RANDOM_STATE_SEED = 420

train, test = train_test_split(df_dataset, test_size=0.3, random_state=RANDOM_STATE_SEED)

train

test

y_train = np.array(train.pop("Class")) # pop removes "Label" from the dataframe
X_train = train.values

print(type(X_train))
print(type(y_train))
print(X_train.shape)
print(y_train.shape)

y_test = np.array(test.pop("Class")) # pop removes "Label" from the dataframe
X_test = test.values

print(type(X_test))
print(type(y_test))
print(X_test.shape)
print(y_test.shape)

print (X_train.shape)
print (X_test.shape)
print (y_train.shape)
print (y_test.shape)

from collections import OrderedDict
from typing import List, Tuple

NUM_OF_CLIENTS = 10
NUM_OF_ROUNDS = 5

# We use the sklearn function for Stratified KFold groups, to distribute a balanced set of examples for each client.
# Further experimentation will look at different splits of how the data is distributed amongst the clients.

import numpy as np

fl_X_train = []
fl_y_train = []

METHODS = ['stratified', 'split_by_attack', 'split_by_count']
METHOD = METHODS[0]


if METHOD == 'stratified':
    ## 1. STRATIFIED SAMPLING
    from sklearn.model_selection import StratifiedKFold

    skf = StratifiedKFold(n_splits=NUM_OF_CLIENTS, shuffle=True, random_state=42)
    skf.get_n_splits(X_train, y_train)

    for train_index, test_index in skf.split(X_train, y_train):
        fl_X_train.append(X_train[test_index])
        fl_y_train.append(y_train[test_index])

elif METHOD == 'split_by_attack':
    for i in np.unique(y_test):
        print ("Get class: ", i)
        indices = np.where(y_train==i)
        print ("Shape of class ", i , " : ", X_train[indices].shape)
        fl_X_train.append(X_train[indices])
        fl_y_train.append(y_train[indices])

elif METHOD == 'split_by_count':
    COUNT = 10000
    s = np.arange(0,X_train.shape[0],COUNT)
    for i in range(len(s)-1):
        fl_X_train.append(X_train[s[i]:s[i+1]])
        fl_y_train.append(y_train[s[i]:s[i+1]])

NUM_OF_CLIENTS = len(fl_X_train)
print ("NUM_OF_CLIENTS:", NUM_OF_CLIENTS)

fl_X_train[0].shape

for i in range(len(fl_X_train)):
    print (i, ':', "X shape", fl_X_train[0].shape, " Y shape:" , fl_y_train[0].shape)

# Checking the uniqueness of the class labels
np.unique(y_test)

# Commented out IPython magic to ensure Python compatibility.
# %%capture
# !pip install flwr[simulation] tensorflow

import flwr as fl
import numpy as np
import tensorflow as tf

print("flwr", fl.__version__)
print("numpy", np.__version__)
print("tf", tf.__version__)

# Make TensorFlow log less verbose
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Flatten
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Activation

class NumpyFlowerClient(fl.client.NumPyClient):
    def __init__(self, cid, model, train_data, train_labels):
        self.model = model
        self.cid = cid
        self.train_data = train_data
        self.train_labels = train_labels

    def get_parameters(self, config):
        return self.model.get_weights()

    def fit(self, parameters, config):
        self.model.set_weights(parameters)
        print ("Client ", self.cid, "Training...")
        self.model.fit(self.train_data, self.train_labels, epochs=50, batch_size=32)
        print ("Client ", self.cid, "Training complete...")
        return self.model.get_weights(), len(self.train_data), {}

    def evaluate(self, parameters, config):
        self.model.set_weights(parameters)
        print ("Client ", self.cid, "Evaluating...")
        loss, accuracy = self.model.evaluate(self.train_data, self.train_labels)
        print ("Client ", self.cid, "Evaluating complete...", accuracy, loss)
        return loss, len(self.train_data), {"accuracy": accuracy}

def client_fn(cid: str) -> NumpyFlowerClient:
    """Create a Flower client representing a single organization."""

    # Load model
    #model = tf.keras.applications.MobileNetV2((32, 32, 3), classes=10, weights=None)
    #model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])

    print ("Client ID:", cid)

    model = Sequential([
      #Flatten(input_shape=(79,1)),
      Flatten(input_shape=(fl_X_train[0].shape[1] , 1)),
      Dense(256, activation='sigmoid'),
      Dense(128, activation='sigmoid'),
      Dense(18, activation='sigmoid'),
    ])

    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    partition_id = int(cid)
    X_train_c = fl_X_train[partition_id]
    y_train_c = fl_y_train[partition_id]

    # Create a  single Flower client representing a single organization
    return NumpyFlowerClient(cid, model, X_train_c, y_train_c)

from flwr.common import Metrics
from sklearn.metrics import log_loss

def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    # Multiply accuracy of each client by number of examples used
    accuracies = [num_examples * m["accuracy"] for num_examples, m in metrics]
    examples = [num_examples for num_examples, _ in metrics]

    # Aggregate and return custom metric (weighted average)
    accuracy = sum(accuracies) / sum(examples)
    print ("Accuracy:", accuracy)
    return {"accuracy": sum(accuracies) / sum(examples)}



def get_evaluate_fn(server_model):
    """Return an evaluation function for server-side evaluation."""
    # The `evaluate` function will be called after every round
    def evaluate(server_round, parameters, config):
        # Update model with the latest parameters
        server_model.set_weights(parameters)
        print ("Server Evaluating...")
        loss, accuracy = server_model.evaluate(X_test, y_test)
        print ("Server Evaluating complete...", accuracy, loss)
        return loss, {"accuracy": accuracy}
    return evaluate



server_model = Sequential([
      #Flatten(input_shape=(79,1)),
      Flatten(input_shape=(fl_X_train[0].shape[1] , 1)),
      Dense(256, activation='sigmoid'),
      Dense(128, activation='sigmoid'),
      Dense(18, activation='sigmoid'),
    ])
server_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])




# Create FedAvg strategy
strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=0.5,
        min_fit_clients=10, #10,
        min_evaluate_clients=5, #5,
        min_available_clients=10, #10,
        evaluate_fn=get_evaluate_fn(server_model),
        #evaluate_metrics_aggregation_fn=weighted_average,
)

# Start simulation
fl.simulation.start_simulation(
    client_fn=client_fn,
    num_clients=NUM_OF_CLIENTS,
    config=fl.server.ServerConfig(num_rounds=NUM_OF_ROUNDS),
    strategy=strategy,
)

