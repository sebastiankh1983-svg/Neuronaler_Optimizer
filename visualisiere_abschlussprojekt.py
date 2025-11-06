"""
Visualisierung der Abschlussprojekt-Ergebnisse
"""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# Lade Ergebnisse
print("Lade Experiment-Ergebnisse...")
with open('experiment_results.json', 'r') as f:
    results = json.load(f)

print(f"Gefunden: {len(results)} Konfigurationen\n")

# Erstelle Visualisierungen
fig = plt.figure(figsize=(16, 12))

# Plot 1: Test Accuracy Vergleich
ax1 = plt.subplot(2, 3, 1)
names = [r['model_name'].replace('Config ', 'C') for r in results]
test_accs = [r['metrics']['test_accuracy'] * 100 for r in results]
colors = ['green' if acc == max(test_accs) else 'skyblue' for acc in test_accs]
bars = ax1.bar(range(len(names)), test_accs, color=colors)
ax1.set_xticks(range(len(names)))
ax1.set_xticklabels(names, rotation=45, ha='right', fontsize=8)
ax1.set_ylabel('Test Accuracy (%)')
ax1.set_title('Test Accuracy Vergleich', fontweight='bold')
ax1.set_ylim([75, 90])
ax1.grid(True, axis='y', alpha=0.3)
# Werte auf Balken
for i, (bar, acc) in enumerate(zip(bars, test_accs)):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
             f'{acc:.1f}%', ha='center', va='bottom', fontsize=8)

# Plot 2: Overfitting Gap
ax2 = plt.subplot(2, 3, 2)
overfitting = [r['metrics']['overfitting_gap'] for r in results]
colors = ['green' if abs(gap) == min([abs(g) for g in overfitting]) else 'coral' for gap in overfitting]
bars = ax2.bar(range(len(names)), overfitting, color=colors)
ax2.set_xticks(range(len(names)))
ax2.set_xticklabels(names, rotation=45, ha='right', fontsize=8)
ax2.set_ylabel('Overfitting Gap (%)')
ax2.set_title('Overfitting Analyse', fontweight='bold')
ax2.axhline(y=0, color='black', linestyle='--', linewidth=0.8)
ax2.grid(True, axis='y', alpha=0.3)
# Werte
for i, (bar, gap) in enumerate(zip(bars, overfitting)):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
             f'{gap:.1f}%', ha='center', va='bottom', fontsize=8)

# Plot 3: Training Zeit
ax3 = plt.subplot(2, 3, 3)
times = [r['metrics']['training_time'] for r in results]
colors = ['green' if t == min(times) else 'orange' for t in times]
bars = ax3.bar(range(len(names)), times, color=colors)
ax3.set_xticks(range(len(names)))
ax3.set_xticklabels(names, rotation=45, ha='right', fontsize=8)
ax3.set_ylabel('Zeit (Sekunden)')
ax3.set_title('Training Zeit Vergleich', fontweight='bold')
ax3.grid(True, axis='y', alpha=0.3)
# Werte
for i, (bar, t) in enumerate(zip(bars, times)):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
             f'{t:.0f}s', ha='center', va='bottom', fontsize=8)

# Plot 4: Precision vs Recall
ax4 = plt.subplot(2, 3, 4)
precisions = [r['metrics']['precision'] for r in results]
recalls = [r['metrics']['recall'] for r in results]
for i, (p, r, name) in enumerate(zip(precisions, recalls, names)):
    ax4.scatter(r, p, s=100, alpha=0.6)
    ax4.annotate(name, (r, p), fontsize=7, ha='right')
ax4.set_xlabel('Recall')
ax4.set_ylabel('Precision')
ax4.set_title('Precision vs Recall', fontweight='bold')
ax4.grid(True, alpha=0.3)
ax4.set_xlim([0.5, 1.0])
ax4.set_ylim([0.5, 1.0])

# Plot 5: F1-Score
ax5 = plt.subplot(2, 3, 5)
f1_scores = [r['metrics']['f1_score'] for r in results]
colors = ['green' if f1 == max(f1_scores) else 'plum' for f1 in f1_scores]
bars = ax5.bar(range(len(names)), f1_scores, color=colors)
ax5.set_xticks(range(len(names)))
ax5.set_xticklabels(names, rotation=45, ha='right', fontsize=8)
ax5.set_ylabel('F1-Score')
ax5.set_title('F1-Score Vergleich', fontweight='bold')
ax5.set_ylim([0.7, 0.9])
ax5.grid(True, axis='y', alpha=0.3)
# Werte
for i, (bar, f1) in enumerate(zip(bars, f1_scores)):
    ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
             f'{f1:.3f}', ha='center', va='bottom', fontsize=8)

# Plot 6: Gesamtscore (Radar Chart Alternative: Multi-Metrik)
ax6 = plt.subplot(2, 3, 6)
# Normalisiere Metriken
test_acc_norm = np.array(test_accs) / 100
overfitting_norm = 1 - (np.abs(overfitting) / 20)
f1_norm = np.array(f1_scores)
speed_norm = 1 - (np.array(times) / max(times))

# Gewichteter Score
scores = (test_acc_norm * 0.4 + overfitting_norm * 0.3 +
          f1_norm * 0.2 + speed_norm * 0.1)

colors = ['gold' if s == max(scores) else 'lightblue' for s in scores]
bars = ax6.bar(range(len(names)), scores, color=colors)
ax6.set_xticks(range(len(names)))
ax6.set_xticklabels(names, rotation=45, ha='right', fontsize=8)
ax6.set_ylabel('Gesamt-Score')
ax6.set_title('Gesamtbewertung (gewichtet)', fontweight='bold')
ax6.set_ylim([0.7, 1.0])
ax6.grid(True, axis='y', alpha=0.3)
# Werte
for i, (bar, score) in enumerate(zip(bars, scores)):
    ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
             f'{score:.3f}', ha='center', va='bottom', fontsize=8)

plt.suptitle('Abschlussprojekt: Vergleich aller 7 Konfigurationen',
             fontsize=16, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('abschlussprojekt_visualisierung.png', dpi=150, bbox_inches='tight')
print("\n✅ Visualisierung gespeichert: abschlussprojekt_visualisierung.png")

# Erstelle auch eine detaillierte Tabelle
print("\n" + "="*100)
print("DETAILLIERTE ERGEBNISTABELLE")
print("="*100)
print(f"{'Config':<40} {'Test Acc':<12} {'Overfit':<12} {'F1-Score':<12} {'Zeit (s)':<10}")
print("-"*100)

for r in results:
    name = r['model_name']
    test_acc = r['metrics']['test_accuracy'] * 100
    overfit = r['metrics']['overfitting_gap']
    f1 = r['metrics']['f1_score']
    time_s = r['metrics']['training_time']

    print(f"{name:<40} {test_acc:>6.2f}%     {overfit:>6.2f}%     {f1:>6.3f}      {time_s:>6.1f}s")

print("="*100)

# Finde und zeige Gewinner
best_idx = np.argmax(scores)
winner = results[best_idx]

print("\n" + "="*100)
print("🏆 GESAMTSIEGER")
print("="*100)
print(f"\n{winner['model_name']}")
print(f"\nTest Accuracy:    {winner['metrics']['test_accuracy']*100:.2f}%")
print(f"Overfitting Gap:  {winner['metrics']['overfitting_gap']:.2f}%")
print(f"F1-Score:         {winner['metrics']['f1_score']:.3f}")
print(f"Training Zeit:    {winner['metrics']['training_time']:.1f}s")
print(f"Gesamt-Score:     {scores[best_idx]:.3f}")
print("\n" + "="*100)

print("\n✅ Visualisierung und Analyse abgeschlossen!")
print("   Öffne: abschlussprojekt_visualisierung.png")

