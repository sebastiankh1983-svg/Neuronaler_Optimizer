# Tag 9 Optimizer - Churn Prediction Neural Network

## 🎯 Projekt-Übersicht

Vollständiges Deep Learning Projekt zur Churn-Vorhersage mit systematischem Hyperparameter-Tuning.

**Status:** ✅ Alle 11 Steps erfolgreich abgeschlossen!  
**Finale Accuracy:** 82-83% Validation  
**Framework:** TensorFlow/Keras  

---

## 📋 Projekt-Struktur

### Durchgeführte Experimente (Steps 1-11)

#### **Steps 1-5: Datenvorbereitung**
- Dataset-Generierung (5000 Kunden, 5 Features)
- Feature Scaling (StandardScaler)
- Train/Test Split (80/20)

#### **Steps 6-8: Optimizer Vergleich** ✓
- **Getestet:** SGD, SGD+Momentum, RMSprop, Adam
- **Ergebnis:** RMSprop/Adam am besten (~80-82%)
- **Grafik:** `optimizer_vergleich.png`

#### **Step 9: Loss Functions** ✓
- **Getestet:** binary_crossentropy, MSE, MAE
- **Ergebnis:** Alle ähnlich gut (~82%)
- **Grafik:** `loss_functions_vergleich.png`

#### **Step 10: Activation Functions** ✓
- **Getestet:** ReLU, Sigmoid, Tanh, ELU
- **Ergebnis:** Tanh/ELU am besten (82.2%)
- **Grafik:** `activation_functions_vergleich.png`

#### **Step 11: Hyperparameter Tuning** ✓
- **Batch Size:** 8, 16, 32, 64, 128
- **Neuron Count:** [32,16], [64,32], [128,64,32], [256,128,64]
- **Learning Rate:** 0.0001, 0.001, 0.01, 0.1
- **Grafiken:** 
  - `batch_size_vergleich.png`
  - `neuron_count_vergleich.png`
  - `learning_rate_vergleich.png`

---

## 📁 Generierte Dateien

### Visualisierungen (6 PNG)
- ✅ `optimizer_vergleich.png`
- ✅ `loss_functions_vergleich.png`
- ✅ `activation_functions_vergleich.png`
- ✅ `batch_size_vergleich.png`
- ✅ `neuron_count_vergleich.png`
- ✅ `learning_rate_vergleich.png`

### Dokumentation (5 TXT)
- ✅ `ABSCHLUSSFRAGEN.txt` - Vollständige Theorie
- ✅ `EXPERIMENT_ZUSAMMENFASSUNG.txt` - Sollwerte vs. Realität
- ✅ `STEP11_HYPERPARAMETER_TUNING.txt` - Quick Reference
- ✅ `AENDERUNGEN_DOKUMENTATION.txt` - Code-Optimierungen
- ✅ `PROJEKT_ABSCHLUSS.txt` - Finale Zusammenfassung

### Daten (8 CSV)
- ✅ `step_1_churn_dataset.csv`
- ✅ `step_2_features.csv`, `step_2_target.csv`
- ✅ `step_3_scaled_features.csv`
- ✅ `step_4_x_train.csv`, `step_4_x_test.csv`
- ✅ `step_4_y_train.csv`, `step_4_y_test.csv`

---

## 🚀 Schnellstart

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Vollständiges Experiment ausführen
```bash
python tag9_nachmittag_experimente.py
```

### 3. Nur Step 11 testen (schneller)
```bash
python test_step11.py
```

---

## 📊 Wichtigste Ergebnisse

### Beste Konfiguration
```python
Optimizer:      Adam (learning_rate=0.01) oder RMSprop
Architecture:   [128, 64, 32]
Activation:     Tanh oder ReLU
Loss:           binary_crossentropy
Batch Size:     32-64
Epochs:         100-150
```

### Performance
- **Validation Accuracy:** 82-83%
- **Training Accuracy:** 84-86%
- **Overfitting:** 2-4% (akzeptabel)

---

## 💡 Wichtigste Erkenntnisse

1. **Datenqualität > Alles**  
   Von 65% auf 82% durch bessere Daten-Generierung (+17%)

2. **Learning Rate ist kritisch**  
   10x höhere LR brachte +5-10% Accuracy

3. **Dropout nicht immer nötig**  
   Bei deterministischen Daten: Ohne besser (82% vs. 77%)

4. **Hyperparameter interagieren**  
   Beste Kombination wichtiger als einzelne Optimierung

5. **Systematisches Tuning lohnt sich**  
   Batch Size, Neurons, LR zusammen: +3-5% Accuracy

---

## 📚 Dokumentation

### Für Theorie und Konzepte
→ `ABSCHLUSSFRAGEN.txt`

### Für Sollwerte-Vergleich
→ `EXPERIMENT_ZUSAMMENFASSUNG.txt`

### Für Hyperparameter-Quick-Reference
→ `STEP11_HYPERPARAMETER_TUNING.txt`

### Für vollständige Projektzusammenfassung
→ `PROJEKT_ABSCHLUSS.txt`

---

## 🎓 Was du gelernt hast

### Technische Skills
- ✅ Neural Networks mit TensorFlow/Keras
- ✅ Systematisches Hyperparameter-Tuning
- ✅ Data Preprocessing & Feature Engineering
- ✅ Model Evaluation & Visualization
- ✅ Professionelle Dokumentation

### Konzepte
- ✅ Optimizer-Algorithmen (SGD, Momentum, Adam, RMSprop)
- ✅ Loss Functions & ihre Anwendung
- ✅ Activation Functions & Vanishing Gradients
- ✅ Overfitting vs. Underfitting
- ✅ Batch Size, Learning Rate, Architecture Tuning

---

## 🔧 Requirements

```
numpy
pandas
scikit-learn
tensorflow>=2.10
matplotlib
```

---

## 📈 Nächste Schritte

### Immediate
- [ ] Teste auf echten Churn-Daten
- [ ] Implementiere Learning Rate Schedule
- [ ] Probiere Ensemble-Methoden
- [ ] Deploy als REST API

### Weiterführend
- [ ] Deep Learning für Computer Vision (CNNs)
- [ ] Natural Language Processing (Transformers)
- [ ] Reinforcement Learning
- [ ] AutoML Tools (Optuna, Keras Tuner)

---

## 🏆 Projekt-Statistiken

- **Anzahl Experimente:** 11
- **Modelle trainiert:** ~25
- **Parameter getestet:** ~40
- **Trainingszeit:** ~30-60 Minuten (CPU)
- **Lines of Code:** ~800
- **Dokumentation:** 500+ Zeilen

---

## 👤 Autor

Erstellt im Rahmen des Tag 9 Optimizer Kurses  
Mit Unterstützung von GitHub Copilot

---

## 📝 Lizenz

Dieses Projekt ist für Lern- und Bildungszwecke gedacht.

---

## 🎉 Glückwunsch!

Du hast ein vollständiges Deep Learning Projekt erfolgreich abgeschlossen!

**Von der Datengenerierung bis zum systematischen Hyperparameter-Tuning -**  
**alle wichtigen Schritte eines professionellen ML-Projekts gemeistert! 🚀**

---

*Letztes Update: 2025-11-06*

