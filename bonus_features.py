"""
================================================================================
BONUS FEATURES: Model Checkpointing, Custom Metrics & Cross-Validation
================================================================================
Erweiterte Techniken für Production-Ready Machine Learning
================================================================================
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from tensorflow import keras
from tensorflow.keras import layers, backend as K
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import os

print("="*80)
print("BONUS FEATURES - ADVANCED ML TECHNIQUES")
print("="*80)

# Lade Daten
print("\nLade Daten...")
x_train = pd.read_csv("step_4_x_train.csv").values
x_test = pd.read_csv("step_4_x_test.csv").values
y_train = pd.read_csv("step_4_y_train.csv").values.ravel()
y_test = pd.read_csv("step_4_y_test.csv").values.ravel()

# Kombiniere für Cross-Validation
X_all = np.vstack([x_train, x_test])
y_all = np.concatenate([y_train, y_test])

print(f"Gesamt Daten: {X_all.shape}")


# ============================================================================
# BONUS 1: MODEL CHECKPOINTING
# ============================================================================
print("\n" + "="*80)
print("BONUS 1: MODEL CHECKPOINTING")
print("="*80)
print("\nWas ist Model Checkpointing?")
print("  - Speichert automatisch das beste Modell während Training")
print("  - Überwacht eine Metrik (z.B. val_accuracy)")
print("  - Speichert nur wenn Verbesserung eintritt")
print("  - Verhindert Verlust des besten Modells bei Overfitting")

# Erstelle Ordner für Models
os.makedirs('models', exist_ok=True)

# Definiere Callbacks
checkpoint = ModelCheckpoint(
    'models/best_model.h5',
    monitor='val_accuracy',
    save_best_only=True,
    mode='max',
    verbose=1
)

early_stop = EarlyStopping(
    monitor='val_accuracy',
    patience=10,
    restore_best_weights=True,
    verbose=1
)

print("\nTrainiere Modell mit Checkpointing...")

model = keras.Sequential([
    layers.Dense(128, activation='relu', input_shape=(5,)),
    layers.Dense(64, activation='relu'),
    layers.Dense(32, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

model.compile(
    loss='binary_crossentropy',
    optimizer=keras.optimizers.Adam(learning_rate=0.01),
    metrics=['accuracy']
)

history = model.fit(
    x_train, y_train,
    epochs=50,
    batch_size=64,
    validation_data=(x_test, y_test),
    callbacks=[checkpoint, early_stop],
    verbose=0
)

print(f"\n✅ Bestes Modell gespeichert in: models/best_model.h5")
print(f"   Beste Val Accuracy: {max(history.history['val_accuracy'])*100:.2f}%")
print(f"   Training gestoppt bei Epoch: {len(history.history['loss'])}")

# Lade und teste bestes Modell
print("\nLade bestes Modell...")
best_model = keras.models.load_model('models/best_model.h5')
_, test_acc = best_model.evaluate(x_test, y_test, verbose=0)
print(f"✅ Test Accuracy mit bestem Modell: {test_acc*100:.2f}%")


# ============================================================================
# BONUS 2: CUSTOM METRICS (Precision & Recall)
# ============================================================================
print("\n" + "="*80)
print("BONUS 2: CUSTOM METRICS (Precision & Recall)")
print("="*80)
print("\nWarum eigene Metriken?")
print("  - Accuracy allein ist oft nicht aussagekräftig")
print("  - Precision: Von allen positiven Vorhersagen, wie viele korrekt?")
print("  - Recall: Von allen echten Positiven, wie viele gefunden?")
print("  - Wichtig bei unbalancierten Datasets")

# Definiere Custom Metrics
def precision_metric(y_true, y_pred):
    """Precision: TP / (TP + FP)"""
    true_positives = K.sum(K.round(K.clip(y_true * y_pred, 0, 1)))
    predicted_positives = K.sum(K.round(K.clip(y_pred, 0, 1)))
    precision = true_positives / (predicted_positives + K.epsilon())
    return precision

def recall_metric(y_true, y_pred):
    """Recall: TP / (TP + FN)"""
    true_positives = K.sum(K.round(K.clip(y_true * y_pred, 0, 1)))
    possible_positives = K.sum(K.round(K.clip(y_true, 0, 1)))
    recall = true_positives / (possible_positives + K.epsilon())
    return recall

def f1_metric(y_true, y_pred):
    """F1-Score: 2 * (precision * recall) / (precision + recall)"""
    precision = precision_metric(y_true, y_pred)
    recall = recall_metric(y_true, y_pred)
    return 2 * ((precision * recall) / (precision + recall + K.epsilon()))

print("\nTrainiere Modell mit Custom Metrics...")

model_custom = keras.Sequential([
    layers.Dense(128, activation='relu', input_shape=(5,)),
    layers.Dense(64, activation='relu'),
    layers.Dense(32, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

model_custom.compile(
    loss='binary_crossentropy',
    optimizer=keras.optimizers.Adam(learning_rate=0.01),
    metrics=['accuracy', precision_metric, recall_metric, f1_metric]
)

history_custom = model_custom.fit(
    x_train, y_train,
    epochs=30,
    batch_size=64,
    validation_data=(x_test, y_test),
    verbose=0
)

# Finale Metriken
final_metrics = model_custom.evaluate(x_test, y_test, verbose=0)
print("\n✅ Finale Metriken:")
print(f"   Loss:      {final_metrics[0]:.4f}")
print(f"   Accuracy:  {final_metrics[1]*100:.2f}%")
print(f"   Precision: {final_metrics[2]*100:.2f}%")
print(f"   Recall:    {final_metrics[3]*100:.2f}%")
print(f"   F1-Score:  {final_metrics[4]*100:.2f}%")


# ============================================================================
# BONUS 3: CROSS-VALIDATION
# ============================================================================
print("\n" + "="*80)
print("BONUS 3: K-FOLD CROSS-VALIDATION")
print("="*80)
print("\nWas ist Cross-Validation?")
print("  - Testet Modell auf verschiedenen Daten-Splits")
print("  - Reduziert Varianz der Accuracy-Schätzung")
print("  - Gibt robustere Performance-Einschätzung")
print("  - Wichtig für kleine Datasets")

n_splits = 5
kfold = KFold(n_splits=n_splits, shuffle=True, random_state=42)

print(f"\nFühre {n_splits}-Fold Cross-Validation durch...")
print("(Dies kann einige Minuten dauern...)")

fold_accuracies = []
fold_precisions = []
fold_recalls = []
fold_f1s = []

for fold, (train_idx, val_idx) in enumerate(kfold.split(X_all, y_all), 1):
    print(f"\nTrainiere Fold {fold}/{n_splits}...", end=" ")

    X_train_fold = X_all[train_idx]
    y_train_fold = y_all[train_idx]
    X_val_fold = X_all[val_idx]
    y_val_fold = y_all[val_idx]

    # Erstelle neues Modell für jeden Fold
    model_fold = keras.Sequential([
        layers.Dense(128, activation='relu', input_shape=(5,)),
        layers.Dense(64, activation='relu'),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])

    model_fold.compile(
        loss='binary_crossentropy',
        optimizer=keras.optimizers.Adam(learning_rate=0.01),
        metrics=['accuracy', precision_metric, recall_metric, f1_metric]
    )

    # Training (silent)
    model_fold.fit(
        X_train_fold, y_train_fold,
        epochs=30,
        batch_size=64,
        verbose=0
    )

    # Evaluation
    metrics = model_fold.evaluate(X_val_fold, y_val_fold, verbose=0)
    fold_accuracies.append(metrics[1])
    fold_precisions.append(metrics[2])
    fold_recalls.append(metrics[3])
    fold_f1s.append(metrics[4])

    print(f"Accuracy: {metrics[1]*100:.2f}%")

# Ergebnisse
print("\n" + "="*80)
print("CROSS-VALIDATION ERGEBNISSE")
print("="*80)
print(f"\nAccuracy:  {np.mean(fold_accuracies)*100:.2f}% (±{np.std(fold_accuracies)*100:.2f}%)")
print(f"Precision: {np.mean(fold_precisions)*100:.2f}% (±{np.std(fold_precisions)*100:.2f}%)")
print(f"Recall:    {np.mean(fold_recalls)*100:.2f}% (±{np.std(fold_recalls)*100:.2f}%)")
print(f"F1-Score:  {np.mean(fold_f1s)*100:.2f}% (±{np.std(fold_f1s)*100:.2f}%)")

print("\n✅ Cross-Validation gibt robustere Schätzung der Performance!")
print("   Die Standardabweichung zeigt, wie stabil das Modell ist.")


# ============================================================================
# ZUSAMMENFASSUNG & VERGLEICH
# ============================================================================
print("\n" + "="*80)
print("ZUSAMMENFASSUNG: ALLE BONUS FEATURES")
print("="*80)

print("\n1. MODEL CHECKPOINTING")
print("   ✅ Bestes Modell automatisch gespeichert")
print("   ✅ Early Stopping verhindert Overfitting")
print("   ✅ Kann jederzeit wiedergeladen werden")
print("   → Production-Ready!")

print("\n2. CUSTOM METRICS")
print("   ✅ Precision, Recall, F1 während Training überwacht")
print("   ✅ Bessere Einschätzung als nur Accuracy")
print("   ✅ Wichtig für unbalancierte Datasets")
print("   → Professionelles ML!")

print("\n3. CROSS-VALIDATION")
print("   ✅ Robustere Performance-Schätzung")
print("   ✅ Zeigt Varianz der Ergebnisse")
print("   ✅ Wichtig für wissenschaftliche Validierung")
print("   → Research-Grade!")

print("\n" + "="*80)
print("WANN WELCHES FEATURE NUTZEN?")
print("="*80)

print("\nMODEL CHECKPOINTING:")
print("  → IMMER in Production verwenden!")
print("  → Verhindert Verlust des besten Modells")
print("  → Spart Zeit (Early Stopping)")

print("\nCUSTOM METRICS:")
print("  → Bei unbalancierten Datasets (z.B. Fraud Detection)")
print("  → Wenn Precision/Recall wichtiger als Accuracy")
print("  → Für besseres Monitoring während Training")

print("\nCROSS-VALIDATION:")
print("  → Bei kleinen Datasets")
print("  → Für wissenschaftliche Papers")
print("  → Wenn robuste Validierung wichtig")
print("  → NICHT in Production (zu zeitaufwendig)")

print("\n" + "="*80)
print("ALLE BONUS FEATURES ERFOLGREICH DEMONSTRIERT! ✅")
print("="*80)
print("\nGenerierte Dateien:")
print("  - models/best_model.h5 (Bestes gespeichertes Modell)")
print("\n🎓 Du kennst jetzt Production-Ready ML-Techniken!")

