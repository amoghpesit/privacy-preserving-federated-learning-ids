# =========================================================
# FEDAVG – UNSW-NB-15 – Flower
# 10 Clients | 10 & 50 Rounds | CNN IDS
# =========================================================

#!pip install flwr[simulation] tensorflow scikit-learn

import os, flwr as fl, tensorflow as tf, pandas as pd, numpy as np
from google.colab import drive
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import precision_score, recall_score, f1_score, roc_curve, auc
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# -------- Load Dataset --------
drive.mount("/content/drive")
df = pd.read_csv("/content/drive/MyDrive/final_dataset_training.csv")

X = df.drop("label", axis=1).values
y = df["label"].values
X = X.reshape((X.shape[0], X.shape[1], 1))

# -------- CNN Model --------
def create_model():
    model = Sequential([
        Conv1D(32, 3, activation="relu", input_shape=(X.shape[1], 1)),
        MaxPooling1D(1),
        Conv1D(64, 1, activation="relu"),
        MaxPooling1D(1),
        Conv1D(128, 1, activation="relu"),
        MaxPooling1D(1),
        Flatten(),
        Dense(128, activation="relu"),
        Dense(2, activation="sigmoid"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model

# -------- Train/Test Split --------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# -------- Client Split --------
NUM_CLIENTS = 10
client_X, client_y = [], []
skf = StratifiedKFold(n_splits=NUM_CLIENTS, shuffle=True, random_state=42)

for _, idx in skf.split(X_train, y_train):
    client_X.append(X_train[idx])
    client_y.append(y_train[idx])

# -------- Flower Client --------
class IDSClient(fl.client.NumPyClient):
    def __init__(self, model, X, y):
        self.model, self.X, self.y = model, X, y

    def get_parameters(self, config):
        return self.model.get_weights()

    def fit(self, parameters, config):
        self.model.set_weights(parameters)
        self.model.fit(self.X, self.y, epochs=5, batch_size=32, verbose=0)
        return self.model.get_weights(), len(self.X), {}

    def evaluate(self, parameters, config):
        self.model.set_weights(parameters)
        loss, acc = self.model.evaluate(self.X, self.y, verbose=0)
        return loss, len(self.X), {"accuracy": acc}

def client_fn(cid):
    return IDSClient(create_model(), client_X[int(cid)], client_y[int(cid)])

# -------- Server Evaluation --------
server_model = create_model()

def evaluate_fn(round_num, parameters, config):
    server_model.set_weights(parameters)
    probs = server_model.predict(X_test, verbose=0)[:, 1]
    preds = np.argmax(server_model.predict(X_test, verbose=0), axis=1)

    loss, acc = server_model.evaluate(X_test, y_test, verbose=0)
    precision = precision_score(y_test, preds, average="macro")
    recall = recall_score(y_test, preds, average="macro")
    f1 = f1_score(y_test, preds, average="macro")
    roc_auc = auc(*roc_curve(y_test, probs)[:2])

    print(f"[FedAvg][Round {round_num}] "
          f"Acc={acc:.4f} Prec={precision:.4f} "
          f"Recall={recall:.4f} F1={f1:.4f} AUC={roc_auc:.4f}")

    return loss, {"accuracy": acc, "precision": precision,
                  "recall": recall, "f1": f1, "auc": roc_auc}

# -------- Run FedAvg (10 rounds) --------
fl.simulation.start_simulation(
    client_fn=client_fn,
    num_clients=10,
    config=fl.server.ServerConfig(num_rounds=10),
    strategy=fl.server.strategy.FedAvg(
        min_fit_clients=10,
        min_available_clients=10,
        evaluate_fn=evaluate_fn,
    ),
)

# -------- Run FedAvg (50 rounds) --------
fl.simulation.start_simulation(
    client_fn=client_fn,
    num_clients=10,
    config=fl.server.ServerConfig(num_rounds=50),
    strategy=fl.server.strategy.FedAvg(
        min_fit_clients=10,
        min_available_clients=10,
        evaluate_fn=evaluate_fn,
    ),
)
