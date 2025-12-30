# =========================================================
# FEDAVG (WITHOUT FLOWER) – CREDIT CARD DATASET
# 10 Clients | 10 & 50 Rounds | From Scratch
# =========================================================

import os
import numpy as np
import pandas as pd
import tensorflow as tf

from google.colab import drive
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# ---------------------------------------------------------
# Load Dataset
# ---------------------------------------------------------
drive.mount("/content/drive")

df = pd.read_csv("/content/drive/MyDrive/creditcard-16.csv")

X = df.drop("Class", axis=1).values
y = df["Class"].values

# ---------------------------------------------------------
# Train / Test Split (Global Test Set)
# ---------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=420
)

print("Train shape:", X_train.shape, y_train.shape)
print("Test shape :", X_test.shape, y_test.shape)

# ---------------------------------------------------------
# Stratified Client Split
# ---------------------------------------------------------
NUM_CLIENTS = 10
client_X, client_y = [], []

skf = StratifiedKFold(n_splits=NUM_CLIENTS, shuffle=True, random_state=42)
for _, idx in skf.split(X_train, y_train):
    client_X.append(X_train[idx])
    client_y.append(y_train[idx])

print("Clients:", len(client_X))

# ---------------------------------------------------------
# Model Definition (Same as Reference)
# ---------------------------------------------------------
def create_model(input_dim):
    model = tf.keras.Sequential([
        tf.keras.layers.Flatten(input_shape=(input_dim,)),
        tf.keras.layers.Dense(256, activation="sigmoid"),
        tf.keras.layers.Dense(128, activation="sigmoid"),
        tf.keras.layers.Dense(18, activation="sigmoid"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model

# ---------------------------------------------------------
# Client Local Training
# ---------------------------------------------------------
def train_local_model(global_weights, X, y, epochs=5):
    model = create_model(X.shape[1])
    model.set_weights(global_weights)
    model.fit(X, y, epochs=epochs, batch_size=32, verbose=0)
    return model.get_weights()

# ---------------------------------------------------------
# FedAvg Weight Aggregation
# ---------------------------------------------------------
def fedavg(weights_list):
    avg_weights = []
    for weights in zip(*weights_list):
        avg_weights.append(np.mean(weights, axis=0))
    return avg_weights

# ---------------------------------------------------------
# Initialize Global Model
# ---------------------------------------------------------
global_model = create_model(X_train.shape[1])
global_weights = global_model.get_weights()

# ---------------------------------------------------------
# FEDAVG TRAINING FUNCTION
# ---------------------------------------------------------
def run_fedavg(num_rounds):
    global global_weights

    print(f"\n=========== FedAvg | {num_rounds} Rounds ===========\n")

    for round_num in range(1, num_rounds + 1):
        local_weights = []

        # ---- Client Training ----
        for cid in range(NUM_CLIENTS):
            weights = train_local_model(
                global_weights,
                client_X[cid],
                client_y[cid],
                epochs=5
            )
            local_weights.append(weights)

        # ---- Aggregate ----
        global_weights = fedavg(local_weights)
        global_model.set_weights(global_weights)

        # ---- Evaluate on Global Test Set ----
        y_pred = np.argmax(global_model.predict(X_test, verbose=0), axis=1)
        acc = accuracy_score(y_test, y_pred)

        print(f"Round {round_num:02d} | Global Accuracy: {acc:.4f}")

# ---------------------------------------------------------
# Run Experiments
# ---------------------------------------------------------
run_fedavg(num_rounds=10)
run_fedavg(num_rounds=50)
