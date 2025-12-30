# ============================
# FedOpt (FedAdam) using Flower
# Credit Card Fraud Dataset
# ============================

#!pip install flwr[simulation] tensorflow scikit-learn

import os
import flwr as fl
import tensorflow as tf
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, StratifiedKFold
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from google.colab import drive

# Reduce TensorFlow logs
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# ----------------------------
# Mount Google Drive
# ----------------------------
drive.mount("/content/drive")

# ----------------------------
# Load Dataset
# ----------------------------
df = pd.read_csv("/content/drive/MyDrive/creditcard-16.csv")

RANDOM_STATE = 420
NUM_CLIENTS = 10
NUM_ROUNDS = 50

# ----------------------------
# Train-Test Split
# ----------------------------
train_df, test_df = train_test_split(
    df, test_size=0.3, random_state=RANDOM_STATE
)

y_train = np.array(train_df.pop("Class"))
X_train = train_df.values

y_test = np.array(test_df.pop("Class"))
X_test = test_df.values

print("Train:", X_train.shape, y_train.shape)
print("Test :", X_test.shape, y_test.shape)

# ----------------------------
# Stratified Client Split
# ----------------------------
fl_X_train, fl_y_train = [], []

skf = StratifiedKFold(
    n_splits=NUM_CLIENTS, shuffle=True, random_state=42
)

for _, idx in skf.split(X_train, y_train):
    fl_X_train.append(X_train[idx])
    fl_y_train.append(y_train[idx])

print("Clients created:", len(fl_X_train))

# ----------------------------
# Model Definition
# ----------------------------
def create_model(input_dim):
    model = Sequential([
        Flatten(input_shape=(input_dim, 1)),
        Dense(256, activation="sigmoid"),
        Dense(128, activation="sigmoid"),
        Dense(18, activation="sigmoid"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model

# ----------------------------
# Flower Client
# ----------------------------
class CreditCardClient(fl.client.NumPyClient):
    def __init__(self, cid, model, X, y):
        self.cid = cid
        self.model = model
        self.X = X
        self.y = y

    def get_parameters(self, config):
        return self.model.get_weights()

    def fit(self, parameters, config):
        print(f"Client {self.cid} training...")
        self.model.set_weights(parameters)
        self.model.fit(self.X, self.y, epochs=5, batch_size=32, verbose=0)
        return self.model.get_weights(), len(self.X), {}

    def evaluate(self, parameters, config):
        self.model.set_weights(parameters)
        loss, accuracy = self.model.evaluate(self.X, self.y, verbose=0)
        return loss, len(self.X), {"accuracy": accuracy}

# ----------------------------
# Client Function
# ----------------------------
def client_fn(cid: str):
    cid = int(cid)
    model = create_model(fl_X_train[0].shape[1])
    return CreditCardClient(
        cid, model, fl_X_train[cid], fl_y_train[cid]
    )

# ----------------------------
# Server-Side Evaluation
# ----------------------------
server_model = create_model(fl_X_train[0].shape[1])

def get_evaluate_fn(model):
    def evaluate(server_round, parameters, config):
        model.set_weights(parameters)
        loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
        print(f"Round {server_round} | Server Accuracy: {accuracy:.4f}")
        return loss, {"accuracy": accuracy}
    return evaluate

# ----------------------------
# FedOpt Strategy (FedAdam)
# ----------------------------
strategy = fl.server.strategy.FedAdam(
    fraction_fit=1.0,
    fraction_evaluate=0.5,
    min_fit_clients=NUM_CLIENTS,
    min_evaluate_clients=5,
    min_available_clients=NUM_CLIENTS,
    evaluate_fn=get_evaluate_fn(server_model),

    # FedOpt hyperparameters
    eta=0.01,        # Server learning rate
    beta_1=0.9,      # Adam momentum
    beta_2=0.999,    # Adam second moment
    tau=1e-9         # Numerical stability
)

# ----------------------------
# Start Simulation
# ----------------------------
fl.simulation.start_simulation(
    client_fn=client_fn,
    num_clients=NUM_CLIENTS,
    config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
    strategy=strategy,
)
