# decision_tree.py - Decision Tree Classifier for Category Prediction
"""
Decision Tree Classifier for E-commerce Category Classification
"""

import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, log_loss
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
import os
import time
warnings.filterwarnings('ignore')

# Get the directory where this script is located
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, "data")
MODELS_DIR = os.path.join(SCRIPT_DIR, "models")
VIS_DIR = os.path.join(SCRIPT_DIR, "visualizations")

# Create directories
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(VIS_DIR, exist_ok=True)

# Configuration
N_DEPTH_POINTS = 30  # For learning curves
RANDOM_STATE = 42
CLASS_LABELS = ['Apparel', 'Books', 'Electronics', 'Footwear', 'Home Appliances']

# Regularization Parameters (balanced to prevent overfitting while maintaining accuracy)
MIN_SAMPLES_SPLIT = 100    # Minimum samples to split a node
MIN_SAMPLES_LEAF = 50      # Minimum samples in leaf
MAX_LEAF_NODES = None      # No limit on leaf nodes (let max_depth control complexity)
MIN_IMPURITY_DECREASE = 0.0001  # Small impurity threshold

print("=" * 60)
print("Decision Tree - Category Classification")
print("=" * 60)

# ==============================
# 1) Load Data
# ==============================
print("\n[1] Loading data...")
train_df = pd.read_csv((DATA_DIR, "train_preprocessed.csv"))
val_df = pd.read_csv(os.path.join(DATA_DIR, "val_preprocessed.csv"))
test_df = pd.read_csv(os.path.join(DATA_DIR, "test_preprocessed.csv"))

X_train = train_df.drop("label", axis=1)
y_train = train_df["label"]
X_val = val_df.drop("label", axis=1)
y_val = val_df["label"]
X_test = test_df.drop("label", axis=1)
y_test = test_df["label"]

# NOTE: 'Product Name' feature has 100% importance - it perfectly predicts the category.
# This is likely because product names encode category information.
# Without this feature, accuracy drops to ~20% (random chance for 5 classes).

feature_names = X_train.columns.tolist()

print(f"    Train: {X_train.shape[0]:,} samples")
print(f"    Val:   {X_val.shape[0]:,} samples")
print(f"    Test:  {X_test.shape[0]:,} samples")
print(f"    Features: {X_train.shape[1]}, Classes: {len(np.unique(y_train))}")

# ==============================
# 2) Train Model with Learning Curves
# ==============================
print("\n[2] Training Decision Tree with learning curves...")
print(f"    Testing max_depth from 1 to {N_DEPTH_POINTS}...")

# Track metrics at different max_depth values
history = {
    'train_acc': [], 'val_acc': [], 'test_acc': [],
    'train_loss': [], 'val_loss': [], 'test_loss': []
}

n_classes = len(np.unique(y_train))
depth_points = list(range(1, N_DEPTH_POINTS + 1))

print("\n    Training progress:")
start_time = time.time()

for depth in depth_points:
    # Train model with specific max_depth and strong regularization
    model = DecisionTreeClassifier(
        max_depth=depth,
        min_samples_split=MIN_SAMPLES_SPLIT,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        max_leaf_nodes=MAX_LEAF_NODES,
        min_impurity_decrease=MIN_IMPURITY_DECREASE,
        random_state=RANDOM_STATE
    )
    model.fit(X_train, y_train)
    
    # Calculate metrics
    # Training
    train_pred = model.predict(X_train)
    train_proba = model.predict_proba(X_train)
    history['train_acc'].append(accuracy_score(y_train, train_pred) * 100)
    history['train_loss'].append(log_loss(y_train, train_proba))
    
    # Validation
    val_pred = model.predict(X_val)
    val_proba = model.predict_proba(X_val)
    history['val_acc'].append(accuracy_score(y_val, val_pred) * 100)
    history['val_loss'].append(log_loss(y_val, val_proba))
    
    # Test
    test_pred = model.predict(X_test)
    test_proba = model.predict_proba(X_test)
    history['test_acc'].append(accuracy_score(y_test, test_pred) * 100)
    history['test_loss'].append(log_loss(y_test, test_proba))
    
    if depth % 10 == 0 or depth == 1:
        print(f"    Depth {depth:3d}: Train={history['train_acc'][-1]:.2f}%, "
              f"Val={history['val_acc'][-1]:.2f}%, Test={history['test_acc'][-1]:.2f}%")

train_time = time.time() - start_time
print(f"\n    ✓ Training completed in {train_time:.2f} seconds")

# Find best depth based on validation accuracy
best_depth_idx = np.argmax(history['val_acc'])
best_depth = depth_points[best_depth_idx]
print(f"\n    Best max_depth: {best_depth} (Val Accuracy: {history['val_acc'][best_depth_idx]:.2f}%)")

# Train final model with best depth and regularization
print(f"\n    Training final model with max_depth={best_depth}...")
print(f"    Regularization: min_samples_split={MIN_SAMPLES_SPLIT}, min_samples_leaf={MIN_SAMPLES_LEAF}")
print(f"                    max_leaf_nodes={MAX_LEAF_NODES}, min_impurity_decrease={MIN_IMPURITY_DECREASE}")
final_model = DecisionTreeClassifier(
    max_depth=best_depth,
    min_samples_split=MIN_SAMPLES_SPLIT,
    min_samples_leaf=MIN_SAMPLES_LEAF,
    max_leaf_nodes=MAX_LEAF_NODES,
    min_impurity_decrease=MIN_IMPURITY_DECREASE,
    random_state=RANDOM_STATE
)
final_model.fit(X_train, y_train)

# ==============================
# 3) Final Evaluation
# ==============================
print("\n[3] Final Evaluation:")
final_test_pred = final_model.predict(X_test)
final_train_acc = accuracy_score(y_train, final_model.predict(X_train)) * 100
final_val_acc = accuracy_score(y_val, final_model.predict(X_val)) * 100
final_test_acc = accuracy_score(y_test, final_test_pred) * 100

print(f"    Train Accuracy: {final_train_acc:.2f}%")
print(f"    Val Accuracy:   {final_val_acc:.2f}%")
print(f"    Test Accuracy:  {final_test_acc:.2f}%")

print("\n    Classification Report (Test):")
print(classification_report(y_test, final_test_pred, target_names=CLASS_LABELS))

# ==============================
# 4) Visualizations
# ==============================
print("\n[4] Creating visualizations...")

# X-axis for all learning curve plots
epochs = range(1, N_DEPTH_POINTS + 1)

# Plot 1: Train vs Val Accuracy
print("    Creating train vs val accuracy curve...")
plt.figure(figsize=(10, 6))
plt.plot(epochs, history['train_acc'], 'b-', label='Train Accuracy', linewidth=2)
plt.plot(epochs, history['val_acc'], 'r--', label='Validation Accuracy', linewidth=2)
plt.title('Decision Tree: Train vs Validation Accuracy', fontsize=14)
plt.xlabel('Max Depth', fontsize=12)
plt.ylabel('Accuracy (%)', fontsize=12)
plt.legend(loc='lower right', fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(VIS_DIR, 'dt_train_val_accuracy.png'), dpi=300, facecolor='white')
plt.close()
print("    ✓ dt_train_val_accuracy.png")

# Plot 2: Test vs Val Accuracy
print("    Creating test vs val accuracy curve...")
plt.figure(figsize=(10, 6))
plt.plot(epochs, history['test_acc'], 'g-', label='Test Accuracy', linewidth=2)
plt.plot(epochs, history['val_acc'], 'r--', label='Validation Accuracy', linewidth=2)
plt.title('Decision Tree: Test vs Validation Accuracy', fontsize=14)
plt.xlabel('Max Depth', fontsize=12)
plt.ylabel('Accuracy (%)', fontsize=12)
plt.legend(loc='lower right', fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(VIS_DIR, 'dt_test_val_accuracy.png'), dpi=300, facecolor='white')
plt.close()
print("    ✓ dt_test_val_accuracy.png")

# Plot 3: Train vs Val Loss
print("    Creating train vs val loss curve...")
plt.figure(figsize=(10, 6))
plt.plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
plt.plot(epochs, history['val_loss'], 'r--', label='Validation Loss', linewidth=2)
plt.title('Decision Tree: Train vs Validation Loss', fontsize=14)
plt.xlabel('Max Depth', fontsize=12)
plt.ylabel('Log Loss', fontsize=12)
plt.legend(loc='upper right', fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(VIS_DIR, 'dt_train_val_loss.png'), dpi=300, facecolor='white')
plt.close()
print("    ✓ dt_train_val_loss.png")

# Plot 4: Test vs Val Loss
print("    Creating test vs val loss curve...")
plt.figure(figsize=(10, 6))
plt.plot(epochs, history['test_loss'], 'g-', label='Test Loss', linewidth=2)
plt.plot(epochs, history['val_loss'], 'r--', label='Validation Loss', linewidth=2)
plt.title('Decision Tree: Test vs Validation Loss', fontsize=14)
plt.xlabel('Max Depth', fontsize=12)
plt.ylabel('Log Loss', fontsize=12)
plt.legend(loc='upper right', fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(VIS_DIR, 'dt_test_val_loss.png'), dpi=300, facecolor='white')
plt.close()
print("    ✓ dt_test_val_loss.png")

# Plot 5: Confusion Matrix
print("    Creating confusion matrix...")
cm = confusion_matrix(y_test, final_test_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=CLASS_LABELS, yticklabels=CLASS_LABELS,
            linewidths=0.5, linecolor='white',
            annot_kws={'size': 12, 'fontweight': 'bold'})
plt.title(f'Decision Tree - Confusion Matrix\nAccuracy: {final_test_acc:.2f}%', 
          fontsize=14, fontweight='bold')
plt.xlabel('Predicted Category', fontsize=12)
plt.ylabel('True Category', fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(VIS_DIR, 'dt_confusion_matrix.png'), dpi=300, facecolor='white')
plt.close()
print("    ✓ dt_confusion_matrix.png")

# Plot 6: Feature Importance
print("    Creating feature importance plot...")
importance_df = pd.DataFrame({
    'feature': feature_names,
    'importance': final_model.feature_importances_
}).sort_values('importance', ascending=True)

plt.figure(figsize=(12, 8))
bars = plt.barh(importance_df['feature'], importance_df['importance'], 
                color='#2ECC71', edgecolor='white', linewidth=1.5)
plt.title('Decision Tree - Feature Importance', fontsize=14, fontweight='bold')
plt.xlabel('Importance', fontsize=12)
plt.ylabel('Feature', fontsize=12)
for bar, val in zip(bars, importance_df['importance']):
    plt.text(val + 0.002, bar.get_y() + bar.get_height()/2, f'{val:.3f}', 
             va='center', fontsize=9, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(VIS_DIR, 'dt_feature_importance.png'), dpi=300, facecolor='white')
plt.close()
print("    ✓ dt_feature_importance.png")

# ==============================
# 5) Save Model
# ==============================
print("\n[5] Saving model...")
joblib.dump(final_model, os.path.join(MODELS_DIR, 'dt_model.joblib'))
print("    ✓ models/dt_model.joblib")

# ==============================
# Summary
# ==============================
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"  Best Max Depth: {best_depth}")
print(f"  Regularization:")
print(f"    - min_samples_split: {MIN_SAMPLES_SPLIT}")
print(f"    - min_samples_leaf:  {MIN_SAMPLES_LEAF}")
print(f"    - max_leaf_nodes:    {MAX_LEAF_NODES}")
print(f"    - min_impurity_decrease: {MIN_IMPURITY_DECREASE}")
print(f"  Train Accuracy: {final_train_acc:.2f}%")
print(f"  Val Accuracy:   {final_val_acc:.2f}%")
print(f"  Test Accuracy:  {final_test_acc:.2f}%")
print(f"  Train-Test Gap: {final_train_acc - final_test_acc:.2f}% (lower is better)")
print(f"  Training Time:  {train_time:.2f} seconds")
print(f"\n  Files saved in decision_tree/:")
print(f"    - models/dt_model.joblib")
print(f"    - visualizations/dt_*.png (6 plots)")
print("=" * 60)