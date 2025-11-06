"""
Quick Test für STEP 11 - Hyperparameter Tuning
Testet nur die 3 Experimente ohne alle vorherigen Steps
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

print("Lade Daten...")
# Lade vorbereitete Daten
x_train = pd.read_csv("step_4_x_train.csv").values
x_test = pd.read_csv("step_4_x_test.csv").values
y_train = pd.read_csv("step_4_y_train.csv").values.ravel()
y_test = pd.read_csv("step_4_y_test.csv").values.ravel()

print(f"Training: {x_train.shape}, Test: {x_test.shape}")
print("\nStarting STEP 11 Experiments...\n")

# ============================================================================
# EXPERIMENT 1: BATCH SIZE
# ============================================================================
print("="*70)
print("EXPERIMENT 1: BATCH SIZE")
print("="*70)

batch_sizes = [16, 32, 64]  # Reduziert für schnelleren Test
results_batch = {}

for batch_size in batch_sizes:
    print(f"\nBatch Size {batch_size}...")

    model = keras.Sequential([
        layers.Dense(64, activation='relu', input_shape=(5,)),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])

    model.compile(
        loss='binary_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )

    history = model.fit(
        x_train, y_train,
        epochs=20,  # Reduziert für schnelleren Test
        batch_size=batch_size,
        validation_data=(x_test, y_test),
        verbose=0
    )

    val_acc = history.history['val_accuracy'][-1]
    print(f"  → Validation Accuracy: {val_acc*100:.2f}%")
    results_batch[batch_size] = history

print("\nBatch Size Ergebnisse:")
for bs, hist in results_batch.items():
    print(f"  Batch {bs:3d}: {hist.history['val_accuracy'][-1]*100:.2f}%")

# ============================================================================
# EXPERIMENT 2: LEARNING RATE
# ============================================================================
print("\n" + "="*70)
print("EXPERIMENT 2: LEARNING RATE")
print("="*70)

learning_rates = [0.001, 0.01, 0.1]  # Reduziert
results_lr = {}

for lr in learning_rates:
    print(f"\nLearning Rate {lr}...")

    model = keras.Sequential([
        layers.Dense(64, activation='relu', input_shape=(5,)),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])

    model.compile(
        loss='binary_crossentropy',
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        metrics=['accuracy']
    )

    history = model.fit(
        x_train, y_train,
        epochs=20,
        batch_size=32,
        validation_data=(x_test, y_test),
        verbose=0
    )

    val_acc = history.history['val_accuracy'][-1]
    print(f"  → Validation Accuracy: {val_acc*100:.2f}%")
    results_lr[lr] = history

print("\nLearning Rate Ergebnisse:")
for lr, hist in results_lr.items():
    print(f"  LR {lr:.4f}: {hist.history['val_accuracy'][-1]*100:.2f}%")

print("\n" + "="*70)
print("STEP 11 TEST ABGESCHLOSSEN")
print("="*70)

