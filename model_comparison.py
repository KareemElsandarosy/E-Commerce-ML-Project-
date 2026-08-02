# model_comparison.py - Compare Decision Tree vs Gradient Boosting
"""
Model Comparison Script
Compares performance metrics of different classifiers on test data.
"""

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import matplotlib.pyplot as plt

# =============================================================================
# Configuration
# =============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "data")
DT_MODEL_PATH = os.path.join(SCRIPT_DIR, "decision_tree", "models", "dt_model.joblib")
GB_MODEL_PATH = os.path.join(SCRIPT_DIR, "gradient_boosting", "models", "gb_model.joblib")

CATEGORY_NAMES = ['Apparel', 'Books', 'Electronics', 'Footwear', 'Home Appliances']

print("=" * 60)
print("Model Comparison: Decision Tree vs Gradient Boosting")
print("=" * 60)

# =============================================================================
# Load Test Data
# =============================================================================
test_df = pd.read_csv(os.path.join(DATA_DIR, "test_preprocessed.csv"))
X_test = test_df.drop("label", axis=1)
y_test = test_df["label"]
print(f"\nTest set: {len(y_test):,} samples")

# =============================================================================
# 1) Evaluate Decision Tree
# =============================================================================
print("\n[1] Evaluating Decision Tree...")
dt_model = joblib.load(DT_MODEL_PATH)
dt_pred = dt_model.predict(X_test)

dt_acc = accuracy_score(y_test, dt_pred)
dt_f1 = f1_score(y_test, dt_pred, average='weighted')
dt_precision = precision_score(y_test, dt_pred, average='weighted')
dt_recall = recall_score(y_test, dt_pred, average='weighted')

print(f"    Accuracy:  {dt_acc*100:.2f}%")
print(f"    F1 Score:  {dt_f1:.4f}")
print(f"    Precision: {dt_precision:.4f}")
print(f"    Recall:    {dt_recall:.4f}")

# =============================================================================
# 2) Evaluate Gradient Boosting
# =============================================================================
print("\n[2] Evaluating Gradient Boosting...")
gb_model = joblib.load(GB_MODEL_PATH)
gb_pred = gb_model.predict(X_test)

gb_acc = accuracy_score(y_test, gb_pred)
gb_f1 = f1_score(y_test, gb_pred, average='weighted')
gb_precision = precision_score(y_test, gb_pred, average='weighted')
gb_recall = recall_score(y_test, gb_pred, average='weighted')

print(f"    Accuracy:  {gb_acc*100:.2f}%")
print(f"    F1 Score:  {gb_f1:.4f}")
print(f"    Precision: {gb_precision:.4f}")
print(f"    Recall:    {gb_recall:.4f}")

# =============================================================================
# 3) Comparison Summary
# =============================================================================
print("\n" + "=" * 60)
print("COMPARISON SUMMARY")
print("=" * 60)

comparison = pd.DataFrame({
    'Metric': ['Accuracy', 'F1 Score', 'Precision', 'Recall'],
    'Decision Tree': [dt_acc, dt_f1, dt_precision, dt_recall],
    'Gradient Boosting': [gb_acc, gb_f1, gb_precision, gb_recall]
})

comparison['Difference'] = comparison['Gradient Boosting'] - comparison['Decision Tree']
comparison['Winner'] = comparison.apply(
    lambda row: 'Gradient Boosting' if row['Gradient Boosting'] > row['Decision Tree'] 
    else ('Decision Tree' if row['Decision Tree'] > row['Gradient Boosting'] else 'Tie'), 
    axis=1
)

# Format for display
display_df = comparison.copy()
display_df['Decision Tree'] = display_df['Decision Tree'].apply(lambda x: f"{x:.4f}")
display_df['Gradient Boosting'] = display_df['Gradient Boosting'].apply(lambda x: f"{x:.4f}")
display_df['Difference'] = display_df['Difference'].apply(lambda x: f"{x:+.4f}")

print(display_df.to_string(index=False))

# Determine overall winner
dt_wins = (comparison['Winner'] == 'Decision Tree').sum()
gb_wins = (comparison['Winner'] == 'Gradient Boosting').sum()

print("\n" + "-" * 60)
if gb_wins > dt_wins:
    print(f" WINNER: Gradient Boosting ({gb_wins}/4 metrics)")
    print(f"   Accuracy improvement: {(gb_acc - dt_acc)*100:+.2f}%")
elif dt_wins > gb_wins:
    print(f" WINNER: Decision Tree ({dt_wins}/4 metrics)")
    print(f"   Accuracy improvement: {(dt_acc - gb_acc)*100:+.2f}%")
else:
    print(" TIE: Both models perform equally!")
print("-" * 60)

# =============================================================================
# 4) Visualization
# =============================================================================
print("\n[3] Creating comparison visualization...")

metrics = ['Accuracy', 'F1 Score', 'Precision', 'Recall']
dt_scores = [dt_acc, dt_f1, dt_precision, dt_recall]
gb_scores = [gb_acc, gb_f1, gb_precision, gb_recall]

x = np.arange(len(metrics))
width = 0.35

fig, ax = plt.subplots(figsize=(12, 7))
bars1 = ax.bar(x - width/2, dt_scores, width, label='Decision Tree', color='#3498DB', edgecolor='black')
bars2 = ax.bar(x + width/2, gb_scores, width, label='Gradient Boosting', color='#E74C3C', edgecolor='black')

ax.set_ylabel('Score', fontsize=12)
ax.set_xlabel('Metric', fontsize=12)
ax.set_title('Model Comparison: Decision Tree vs Gradient Boosting\nE-Commerce Product Classification', 
             fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=11)
ax.legend(fontsize=11, loc='lower right')
ax.set_ylim(0, 1.15)
ax.grid(axis='y', alpha=0.3)

# Add value labels on bars
for bar in bars1:
    height = bar.get_height()
    ax.annotate(f'{height*100:.1f}%',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3), textcoords="offset points",
                ha='center', va='bottom', fontsize=10, fontweight='bold')

for bar in bars2:
    height = bar.get_height()
    ax.annotate(f'{height*100:.1f}%',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3), textcoords="offset points",
                ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(SCRIPT_DIR, 'model_comparison.png'), dpi=300, facecolor='white')
plt.close()
print("    ✓ model_comparison.png saved!")

# =============================================================================
# 5) Summary Statistics
# =============================================================================
print("\n" + "=" * 60)
print("FINAL SUMMARY")
print("=" * 60)
print(f"\n Dataset: 1,000,000 samples, 5 categories")
print(f" Test set: {len(y_test):,} samples (20%)")
print(f"\n Decision Tree:     {dt_acc*100:.2f}% accuracy")
print(f" Gradient Boosting: {gb_acc*100:.2f}% accuracy")
print(f"\n Best Model: {'Gradient Boosting' if gb_acc > dt_acc else 'Decision Tree'}")
print("=" * 60)
