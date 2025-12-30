# -*- coding: utf-8 -*-
"""CNN_IDS_FedOpt_Final_10_50.ipynb

**FedOpt With 10 clients and 50 rounds with all metrics**
"""

from google.colab import drive
drive.mount('/content/drive')

import pandas as pd
df = pd.read_csv('/content/drive/MyDrive/final_dataset_training.csv')

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, auc, f1_score, recall_score, precision_score
import numpy as np
import matplotlib.pyplot as plt
import time
import psutil

def create_cnn_model(input_shape):
    model = Sequential([
        Conv1D(32, kernel_size=3, activation='relu', input_shape=input_shape),
        MaxPooling1D(pool_size=1),
        Conv1D(64, kernel_size=1, activation='relu'),
        MaxPooling1D(pool_size=1),
        Conv1D(128, kernel_size=1, activation='relu'),
        MaxPooling1D(pool_size=1),
        Flatten(),
        Dense(128, activation='relu'),
        Dense(2, activation='sigmoid')
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def train_on_client(model, X_train, y_train, epochs=5):
    local_model = tf.keras.models.clone_model(model)
    local_model.set_weights(model.get_weights())
    local_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                        loss='sparse_categorical_crossentropy',
                        metrics=['accuracy'])
    local_model.fit(X_train, y_train, epochs=epochs, batch_size=32, verbose=0)
    return local_model.get_weights()

def average_weights(weight_list):
    """Returns the average of the weights."""
    avg_weights = []
    for weights in zip(*weight_list):
        avg_weights.append(tf.reduce_mean(tf.stack(weights), axis=0))
    return avg_weights

# Assuming X and y are loaded and reshaped properly
X = df.drop('label', axis=1).values
y = df['label'].values
X = X.reshape((X.shape[0], X.shape[1], 1))  # Ensure X has 3 dimensions

num_clients = 10
client_data = []
for i in range(num_clients):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    client_data.append((X_train, y_train, X_test, y_test))

global_model = create_cnn_model((X_train.shape[1], 1))

all_losses, all_accuracies, times, memory_usage, cpu_usage = [], [], [], [], []
all_precisions, all_f1s, all_recalls, auc_scores = [], [], [], []

num_rounds = 50
for round_num in range(1, num_rounds + 1):
    start_time = time.time()
    initial_memory = psutil.virtual_memory().used
    initial_cpu = psutil.cpu_percent(interval=1)

    local_weights = []
    for client in client_data:
        X_train, y_train, X_test, y_test = client
        weights = train_on_client(global_model, X_train, y_train, epochs=5)
        local_weights.append(weights)

    avg_weights = average_weights(local_weights)
    global_model.set_weights([w.numpy() for w in avg_weights])

    total_loss, total_accuracy = 0, 0
    total_precision, total_f1, total_recall = 0, 0, 0
    for client in client_data:
        X_test, y_test = client[2], client[3]
        loss, accuracy = global_model.evaluate(X_test, y_test, verbose=0)
        predictions = global_model.predict(X_test, verbose=0)
        predicted_classes = np.argmax(predictions, axis=1)

        precision = precision_score(y_test, predicted_classes, average='macro')
        f1 = f1_score(y_test, predicted_classes, average='macro')
        recall = recall_score(y_test, predicted_classes, average='macro')

        total_loss += loss
        total_accuracy += accuracy
        total_precision += precision
        total_f1 += f1
        total_recall += recall

    all_losses.append(total_loss / num_clients)
    all_accuracies.append(total_accuracy / num_clients)
    all_precisions.append(total_precision / num_clients)
    all_f1s.append(total_f1 / num_clients)
    all_recalls.append(total_recall / num_clients)

    times.append(time.time() - start_time)
    memory_usage.append(psutil.virtual_memory().used - initial_memory)
    cpu_usage.append(psutil.cpu_percent(interval=1) - initial_cpu)

    # Calculate ROC AUC for every round
    y_pred_probs = global_model.predict(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_pred_probs)
    roc_auc = auc(fpr, tpr)
    auc_scores.append(roc_auc)

    print(f'Round {round_num} - Accuracy: {total_accuracy / num_clients:.4f}, '
          f'Precision: {total_precision / num_clients:.4f}, F1: {total_f1 / num_clients:.4f}, '
          f'Recall: {total_recall / num_clients:.4f}, AUC: {roc_auc:.4f}, Loss: {total_loss / num_clients:.4f}')

# Plotting
plt.figure(figsize=(15, 5))
plt.subplot(1, 2, 1)
plt.plot(all_accuracies, label='Accuracy')
plt.title('Accuracy per Round')
plt.xlabel('Round')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(all_losses, label='Loss', color='red')
plt.title('Loss per Round')
plt.xlabel('Round')
plt.ylabel('Loss')
plt.legend()

plt.figure(figsize=(15, 5))
plt.subplot(1, 2, 1)
plt.plot(all_precisions, label='Precision', color='blue')
plt.title('Precision per Round')
plt.xlabel('Round')
plt.ylabel('Precision')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(all_f1s, label='F1 Score', color='green')
plt.title('F1 Score per Round')
plt.xlabel('Round')
plt.ylabel('F1 Score')
plt.legend()

plt.figure(figsize=(15, 5))
plt.subplot(1, 2, 1)
plt.plot(all_recalls, label='Recall', color='purple')
plt.title('Recall per Round')
plt.xlabel('Round')
plt.ylabel('Recall')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(auc_scores, label='AUC', color='orange')
plt.title('AUC per Round')
plt.xlabel('Round')
plt.ylabel('AUC')
plt.legend()

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(memory_usage, label='Memory Usage', color='blue')
plt.title('Memory Usage per Round')
plt.xlabel('Round')
plt.ylabel('Memory (Bytes)')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(cpu_usage, label='CPU Usage', color='purple')
plt.title('CPU Usage Change per Round')
plt.xlabel('Round')
plt.ylabel('CPU (%)')
plt.legend()

plt.tight_layout()
plt.show()

# AUC ROC calculation and plotting for the last round
y_pred_probs = global_model.predict(X_test)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, y_pred_probs)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % roc_auc)
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.show()

