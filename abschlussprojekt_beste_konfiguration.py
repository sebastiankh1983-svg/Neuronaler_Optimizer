"""
================================================================================
ABSCHLUSSPROJEKT: FINDE DIE BESTE KONFIGURATION
================================================================================
Ziel: Systematisches Testen verschiedener Konfigurationen
      und Finden der optimalen Setup für Churn Prediction
================================================================================
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tensorflow import keras
from tensorflow.keras import layers
import time
import json

# Lade vorbereitete Daten
print("="*80)
print("ABSCHLUSSPROJEKT: BESTE KONFIGURATION FINDEN")
print("="*80)
print("\nLade Daten...")

x_train = pd.read_csv("step_4_x_train.csv").values
x_test = pd.read_csv("step_4_x_test.csv").values
y_train = pd.read_csv("step_4_y_train.csv").values.ravel()
y_test = pd.read_csv("step_4_y_test.csv").values.ravel()

# Split test set für final validation
x_val, x_test_final, y_val, y_test_final = train_test_split(
    x_test, y_test, test_size=0.5, random_state=42
)

print(f"Training Set: {x_train.shape}")
print(f"Validation Set: {x_val.shape}")
print(f"Test Set (Final): {x_test_final.shape}")


def train_model(optimizer, loss, activation, neurons, batch_size, epochs, model_name="Model"):
    """
    Trainiert ein Modell mit gegebenen Hyperparametern

    Parameters:
    -----------
    optimizer : str or keras.optimizers.Optimizer
        Optimizer-Name oder Optimizer-Objekt
    loss : str
        Loss Function Name
    activation : str
        Activation Function für Hidden Layers
    neurons : list
        Liste der Neuronen pro Hidden Layer, z.B. [128, 64, 32]
    batch_size : int
        Batch Size für Training
    epochs : int
        Anzahl Trainings-Epochs
    model_name : str
        Name des Modells für Logging

    Returns:
    --------
    dict : Enthält alle Metriken und History
    """

    print(f"\n{'='*80}")
    print(f"Training: {model_name}")
    print(f"{'='*80}")
    print(f"Config: optimizer={optimizer}, loss={loss}, activation={activation}")
    print(f"        neurons={neurons}, batch_size={batch_size}, epochs={epochs}")

    # Start Timer
    start_time = time.time()

    # Modell erstellen
    model = keras.Sequential()

    # Input Layer + Erste Hidden Layer
    model.add(layers.Dense(neurons[0], activation=activation, input_shape=(5,)))

    # Weitere Hidden Layers
    for n in neurons[1:]:
        model.add(layers.Dense(n, activation=activation))

    # Output Layer (immer Sigmoid für Binary Classification)
    model.add(layers.Dense(1, activation='sigmoid'))

    # Kompilieren
    model.compile(
        optimizer=optimizer,
        loss=loss,
        metrics=['accuracy']
    )

    # Training
    history = model.fit(
        x_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(x_val, y_val),
        verbose=0
    )

    # Training Zeit
    training_time = time.time() - start_time

    # Finale Metriken
    train_acc = history.history['accuracy'][-1]
    val_acc = history.history['val_accuracy'][-1]

    # Test auf finalem Test Set
    test_loss, test_acc = model.evaluate(x_test_final, y_test_final, verbose=0)

    # Predictions für weitere Metriken
    y_pred_proba = model.predict(x_test_final, verbose=0)
    y_pred = (y_pred_proba > 0.5).astype(int).ravel()

    precision = precision_score(y_test_final, y_pred)
    recall = recall_score(y_test_final, y_pred)
    f1 = f1_score(y_test_final, y_pred)

    # Overfitting Gap
    overfitting_gap = (train_acc - val_acc) * 100

    # Ergebnisse
    results = {
        'model_name': model_name,
        'config': {
            'optimizer': str(optimizer),
            'loss': loss,
            'activation': activation,
            'neurons': neurons,
            'batch_size': batch_size,
            'epochs': epochs
        },
        'metrics': {
            'train_accuracy': train_acc,
            'val_accuracy': val_acc,
            'test_accuracy': test_acc,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'overfitting_gap': overfitting_gap,
            'training_time': training_time
        },
        'history': history.history
    }

    # Ausgabe
    print(f"\n{'─'*80}")
    print("ERGEBNISSE:")
    print(f"{'─'*80}")
    print(f"Training Accuracy:   {train_acc*100:.2f}%")
    print(f"Validation Accuracy: {val_acc*100:.2f}%")
    print(f"Test Accuracy:       {test_acc*100:.2f}%")
    print(f"Precision:           {precision:.3f}")
    print(f"Recall:              {recall:.3f}")
    print(f"F1-Score:            {f1:.3f}")
    print(f"Overfitting Gap:     {overfitting_gap:.2f}%")
    print(f"Training Zeit:       {training_time:.2f} Sekunden")
    print(f"{'─'*80}")

    return results


# ============================================================================
# EXPERIMENT-KONFIGURATIONEN
# ============================================================================

print("\n" + "="*80)
print("STARTE SYSTEMATISCHE EXPERIMENTE")
print("="*80)

all_results = []

# ============================================================================
# KONFIGURATION 1: BASELINE (Standard-Werte)
# ============================================================================
result1 = train_model(
    optimizer='adam',
    loss='binary_crossentropy',
    activation='relu',
    neurons=[64, 32],
    batch_size=32,
    epochs=50,
    model_name="Config 1: Baseline"
)
all_results.append(result1)

# ============================================================================
# KONFIGURATION 2: OPTIMIERT (Basierend auf Steps 1-12)
# ============================================================================
result2 = train_model(
    optimizer=keras.optimizers.Adam(learning_rate=0.01),
    loss='binary_crossentropy',
    activation='relu',
    neurons=[128, 64, 32],
    batch_size=32,
    epochs=50,
    model_name="Config 2: Optimiert (LR=0.01, größer)"
)
all_results.append(result2)

# ============================================================================
# KONFIGURATION 3: TANH ACTIVATION (Step 10 Ergebnis)
# ============================================================================
result3 = train_model(
    optimizer=keras.optimizers.Adam(learning_rate=0.01),
    loss='binary_crossentropy',
    activation='tanh',
    neurons=[128, 64, 32],
    batch_size=32,
    epochs=50,
    model_name="Config 3: Tanh Activation"
)
all_results.append(result3)

# ============================================================================
# KONFIGURATION 4: RMSprop (Step 6-8 Gewinner)
# ============================================================================
result4 = train_model(
    optimizer=keras.optimizers.RMSprop(learning_rate=0.01),
    loss='binary_crossentropy',
    activation='relu',
    neurons=[128, 64, 32],
    batch_size=64,
    epochs=50,
    model_name="Config 4: RMSprop + Batch 64"
)
all_results.append(result4)

# ============================================================================
# KONFIGURATION 5: SEHR GROß (Maximum Capacity)
# ============================================================================
result5 = train_model(
    optimizer=keras.optimizers.Adam(learning_rate=0.01),
    loss='binary_crossentropy',
    activation='elu',
    neurons=[256, 128, 64],
    batch_size=32,
    epochs=60,
    model_name="Config 5: Sehr groß (ELU)"
)
all_results.append(result5)

# ============================================================================
# KONFIGURATION 6: SCHNELL (Weniger Epochs, größere Batches)
# ============================================================================
result6 = train_model(
    optimizer=keras.optimizers.Adam(learning_rate=0.01),
    loss='binary_crossentropy',
    activation='relu',
    neurons=[128, 64, 32],
    batch_size=64,
    epochs=30,
    model_name="Config 6: Schnell (30 Epochs, Batch 64)"
)
all_results.append(result6)

# ============================================================================
# KONFIGURATION 7: BALANCED (F1-Score Optimierung)
# ============================================================================
result7 = train_model(
    optimizer=keras.optimizers.Adam(learning_rate=0.005),
    loss='binary_crossentropy',
    activation='relu',
    neurons=[128, 64, 32],
    batch_size=32,
    epochs=50,
    model_name="Config 7: Balanced (LR=0.005)"
)
all_results.append(result7)


# ============================================================================
# VERGLEICH & FINALE AUSWERTUNG
# ============================================================================

print("\n" + "="*80)
print("FINALE AUSWERTUNG: ALLE KONFIGURATIONEN")
print("="*80)

# Tabelle erstellen
print(f"\n{'Nr':<4} {'Model Name':<35} {'Test Acc':<10} {'Overfitting':<12} {'Zeit (s)':<10}")
print("-"*80)

for i, result in enumerate(all_results, 1):
    name = result['model_name']
    test_acc = result['metrics']['test_accuracy'] * 100
    overfitting = result['metrics']['overfitting_gap']
    time_s = result['metrics']['training_time']

    print(f"{i:<4} {name:<35} {test_acc:>6.2f}%   {overfitting:>6.2f}%     {time_s:>6.1f}s")

# Beste Konfiguration finden
print("\n" + "="*80)
print("BESTE KONFIGURATIONEN")
print("="*80)

# 1. Höchste Test Accuracy
best_test = max(all_results, key=lambda x: x['metrics']['test_accuracy'])
print(f"\n🏆 HÖCHSTE TEST ACCURACY:")
print(f"   {best_test['model_name']}")
print(f"   Test Accuracy: {best_test['metrics']['test_accuracy']*100:.2f}%")

# 2. Niedrigster Overfitting
best_overfitting = min(all_results, key=lambda x: abs(x['metrics']['overfitting_gap']))
print(f"\n🏆 NIEDRIGSTER OVERFITTING:")
print(f"   {best_overfitting['model_name']}")
print(f"   Overfitting Gap: {best_overfitting['metrics']['overfitting_gap']:.2f}%")

# 3. Schnellstes Training
best_speed = min(all_results, key=lambda x: x['metrics']['training_time'])
print(f"\n🏆 SCHNELLSTES TRAINING:")
print(f"   {best_speed['model_name']}")
print(f"   Training Zeit: {best_speed['metrics']['training_time']:.1f}s")

# 4. Beste Balance (F1-Score)
best_f1 = max(all_results, key=lambda x: x['metrics']['f1_score'])
print(f"\n🏆 BESTER F1-SCORE:")
print(f"   {best_f1['model_name']}")
print(f"   F1-Score: {best_f1['metrics']['f1_score']:.3f}")

# Gesamtbewertung mit Score-System
print("\n" + "="*80)
print("GESAMTBEWERTUNG (Score-System)")
print("="*80)
print("Kriterien: Test Acc (40%), Low Overfitting (30%), F1-Score (20%), Speed (10%)")

scores = []
for result in all_results:
    # Normalisierte Scores (0-1)
    test_acc_norm = result['metrics']['test_accuracy']
    overfitting_norm = 1 - (abs(result['metrics']['overfitting_gap']) / 20)  # Je niedriger, desto besser
    f1_norm = result['metrics']['f1_score']
    speed_norm = 1 - (result['metrics']['training_time'] / max(r['metrics']['training_time'] for r in all_results))

    # Gewichteter Score
    total_score = (test_acc_norm * 0.4 +
                   overfitting_norm * 0.3 +
                   f1_norm * 0.2 +
                   speed_norm * 0.1)

    scores.append({
        'model_name': result['model_name'],
        'total_score': total_score,
        'result': result
    })

# Sortiere nach Score
scores.sort(key=lambda x: x['total_score'], reverse=True)

print(f"\n{'Rang':<6} {'Model Name':<35} {'Score':<10}")
print("-"*80)
for i, score_item in enumerate(scores, 1):
    print(f"{i:<6} {score_item['model_name']:<35} {score_item['total_score']:.3f}")

# Finale beste Konfiguration
winner = scores[0]['result']

print("\n" + "="*80)
print("🏆🏆🏆 BESTE KONFIGURATION (GESAMTSIEGER) 🏆🏆🏆")
print("="*80)
print(f"\nModell: {winner['model_name']}")
print(f"\nKONFIGURATION:")
print(f"  - Optimizer:          {winner['config']['optimizer']}")
print(f"  - Loss:               {winner['config']['loss']}")
print(f"  - Activation (Hidden): {winner['config']['activation']}")
print(f"  - Architektur:        {winner['config']['neurons']}")
print(f"  - Batch Size:         {winner['config']['batch_size']}")
print(f"  - Epochs:             {winner['config']['epochs']}")
print(f"\nERGEBNISSE:")
print(f"  - Training Accuracy:   {winner['metrics']['train_accuracy']*100:.1f}%")
print(f"  - Validation Accuracy: {winner['metrics']['val_accuracy']*100:.1f}%")
print(f"  - Test Accuracy:       {winner['metrics']['test_accuracy']*100:.1f}%")
print(f"  - Precision:           {winner['metrics']['precision']:.3f}")
print(f"  - Recall:              {winner['metrics']['recall']:.3f}")
print(f"  - F1-Score:            {winner['metrics']['f1_score']:.3f}")
print(f"  - Overfitting Gap:     {winner['metrics']['overfitting_gap']:.1f}%")
print(f"  - Training Zeit:       {winner['metrics']['training_time']:.1f} Sekunden")
print(f"\nGESAMT-SCORE: {scores[0]['total_score']:.3f}")

# Speichere alle Ergebnisse als JSON
with open('experiment_results.json', 'w') as f:
    # Konvertiere History (nicht JSON-serialisierbar)
    results_to_save = []
    for r in all_results:
        r_copy = r.copy()
        r_copy['history'] = {k: [float(v) for v in vals] for k, vals in r['history'].items()}
        results_to_save.append(r_copy)

    json.dump(results_to_save, f, indent=2)

print("\n" + "="*80)
print("Alle Ergebnisse gespeichert in: experiment_results.json")
print("="*80)

print("\n✅ ABSCHLUSSPROJEKT ABGESCHLOSSEN!")
print("   Nächster Schritt: Lies meine_experimente.md für Details!")

