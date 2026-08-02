"""
Gradient Boosting Classifier with Regularization
E-Commerce Product Classification
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_score, recall_score, f1_score, log_loss
)
import joblib
import os
import time

# =============================================================================
# Configuration
# =============================================================================
# Get the directory where this script is located
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

TRAIN_PATH = os.path.join(PROJECT_DIR, "data", "train_preprocessed.csv")
VAL_PATH = os.path.join(PROJECT_DIR, "data", "val_preprocessed.csv")
TEST_PATH = os.path.join(PROJECT_DIR, "data", "test_preprocessed.csv")
MODEL_PATH = os.path.join(SCRIPT_DIR, "models", "gb_model.joblib")
VIS_DIR = os.path.join(SCRIPT_DIR, "visualizations")

# Gradient Boosting Hyperparameters (tuned for 90-99% accuracy)
N_ESTIMATORS = 50         # Fewer trees to prevent overfitting
MAX_DEPTH = 3             # Shallow trees
LEARNING_RATE = 0.1       # Learning rate
SUBSAMPLE = 0.8           # Use 80% of samples per tree
MAX_FEATURES = 0.5        # Use 50% of features per tree
MIN_SAMPLES_SPLIT = 100   # Minimum samples to split
MIN_SAMPLES_LEAF = 50     # Minimum samples in leaf
RANDOM_STATE = 42

# Class labels
CLASS_LABELS = ['Apparel', 'Books', 'Electronics', 'Footwear', 'Home Appliances']

# =============================================================================
# Data Loading
# =============================================================================
def load_data():
    """Load preprocessed train, validation, and test data."""
    print("=" * 60)
    print("LOADING DATA")
    print("=" * 60)
    
    train_df = pd.read_csv(TRAIN_PATH)
    val_df = pd.read_csv(VAL_PATH)
    test_df = pd.read_csv(TEST_PATH)
    
    # Separate features and labels
    X_train = train_df.drop('label', axis=1)
    y_train = train_df['label']
    X_val = val_df.drop('label', axis=1)
    y_val = val_df['label']
    X_test = test_df.drop('label', axis=1)
    y_test = test_df['label']
    
    print(f"Training set:   {X_train.shape[0]:,} samples, {X_train.shape[1]} features")
    print(f"Validation set: {X_val.shape[0]:,} samples")
    print(f"Test set:       {X_test.shape[0]:,} samples")
    print()
    
    return X_train, y_train, X_val, y_val, X_test, y_test

# =============================================================================
# Model Training
# =============================================================================
def train_model(X_train, y_train, X_val, y_val, X_test, y_test):
    """Train Gradient Boosting model with regularization and track metrics."""
    print("\n" + "=" * 60)
    print("TRAINING GRADIENT BOOSTING MODEL")
    print("=" * 60)
    
    print(f"\nModel Configuration:")
    print(f"  - n_estimators: {N_ESTIMATORS}")
    print(f"  - max_depth: {MAX_DEPTH}")
    print(f"  - learning_rate: {LEARNING_RATE}")
    print(f"  - subsample: {SUBSAMPLE}")
    print(f"  - max_features: {MAX_FEATURES}")
    print(f"  - min_samples_split: {MIN_SAMPLES_SPLIT}")
    print(f"  - min_samples_leaf: {MIN_SAMPLES_LEAF}")
    print()
    
    model = GradientBoostingClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        learning_rate=LEARNING_RATE,
        subsample=SUBSAMPLE,
        max_features=MAX_FEATURES,
        min_samples_split=MIN_SAMPLES_SPLIT,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        random_state=RANDOM_STATE,
        verbose=1
    )
    
    print("Training model...")
    start_time = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_time
    print(f"\nTraining completed in {train_time:.2f} seconds")
    
    # Track metrics at each iteration using staged_predict_proba
    print("\nCalculating metrics per iteration...")
    history = {
        'train_acc': [], 'val_acc': [], 'test_acc': [],
        'train_loss': [], 'val_loss': [], 'test_loss': []
    }
    
    n_classes = len(np.unique(y_train))
    
    # Get staged predictions for all sets
    train_staged = list(model.staged_predict_proba(X_train))
    val_staged = list(model.staged_predict_proba(X_val))
    test_staged = list(model.staged_predict_proba(X_test))
    
    for i in range(N_ESTIMATORS):
        # Training metrics
        train_proba = train_staged[i]
        train_pred = np.argmax(train_proba, axis=1)
        history['train_acc'].append(accuracy_score(y_train, train_pred) * 100)
        history['train_loss'].append(log_loss(y_train, train_proba, labels=range(n_classes)))
        
        # Validation metrics
        val_proba = val_staged[i]
        val_pred = np.argmax(val_proba, axis=1)
        history['val_acc'].append(accuracy_score(y_val, val_pred) * 100)
        history['val_loss'].append(log_loss(y_val, val_proba, labels=range(n_classes)))
        
        # Test metrics
        test_proba = test_staged[i]
        test_pred = np.argmax(test_proba, axis=1)
        history['test_acc'].append(accuracy_score(y_test, test_pred) * 100)
        history['test_loss'].append(log_loss(y_test, test_proba, labels=range(n_classes)))
    
    print(f"\nFinal Training Accuracy: {history['train_acc'][-1]:.2f}%")
    print(f"Final Validation Accuracy: {history['val_acc'][-1]:.2f}%")
    print(f"Final Test Accuracy: {history['test_acc'][-1]:.2f}%")
    
    return model, history

# =============================================================================
# Model Evaluation
# =============================================================================
def evaluate_model(model, X_test, y_test):
    """Comprehensive evaluation on test set."""
    print("\n" + "=" * 60)
    print("TEST SET EVALUATION")
    print("=" * 60)
    
    # Predictions
    print("Making predictions...")
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred) * 100
    precision = precision_score(y_test, y_pred, average='weighted') * 100
    recall = recall_score(y_test, y_pred, average='weighted') * 100
    f1 = f1_score(y_test, y_pred, average='weighted') * 100
    
    print(f"\n{'Metric':<15} {'Score':>10}")
    print("-" * 25)
    print(f"{'Accuracy':<15} {accuracy:>9.2f}%")
    print(f"{'Precision':<15} {precision:>9.2f}%")
    print(f"{'Recall':<15} {recall:>9.2f}%")
    print(f"{'F1-Score':<15} {f1:>9.2f}%")
    
    # Classification report
    print("\n" + "-" * 60)
    print("CLASSIFICATION REPORT")
    print("-" * 60)
    print(classification_report(y_test, y_pred, target_names=CLASS_LABELS))
    
    return y_pred, accuracy

# =============================================================================
# Visualizations
# =============================================================================
def create_visualizations(model, y_test, y_pred, accuracy, X_train, history):
    """Create and save visualizations."""
    print("\n" + "=" * 60)
    print("CREATING VISUALIZATIONS")
    print("=" * 60)
    
    os.makedirs(VIS_DIR, exist_ok=True)
    epochs = range(1, N_ESTIMATORS + 1)
    
    # 1. Train vs Val Accuracy
    print("Creating train vs val accuracy curve...")
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history['train_acc'], 'b-', label='Train Accuracy', linewidth=2)
    plt.plot(epochs, history['val_acc'], 'r--', label='Validation Accuracy', linewidth=2)
    plt.title('Gradient Boosting: Train vs Validation Accuracy', fontsize=14)
    plt.xlabel('Number of Estimators', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{VIS_DIR}/gb_train_val_accuracy.png', dpi=300)
    plt.close()
    print(f"  Saved: {VIS_DIR}/gb_train_val_accuracy.png")
    
    # 2. Test vs Val Accuracy
    print("Creating test vs val accuracy curve...")
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history['test_acc'], 'g-', label='Test Accuracy', linewidth=2)
    plt.plot(epochs, history['val_acc'], 'r--', label='Validation Accuracy', linewidth=2)
    plt.title('Gradient Boosting: Test vs Validation Accuracy', fontsize=14)
    plt.xlabel('Number of Estimators', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{VIS_DIR}/gb_test_val_accuracy.png', dpi=300)
    plt.close()
    print(f"  Saved: {VIS_DIR}/gb_test_val_accuracy.png")
    
    # 3. Train vs Val Loss
    print("Creating train vs val loss curve...")
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    plt.plot(epochs, history['val_loss'], 'r--', label='Validation Loss', linewidth=2)
    plt.title('Gradient Boosting: Train vs Validation Loss', fontsize=14)
    plt.xlabel('Number of Estimators', fontsize=12)
    plt.ylabel('Log Loss', fontsize=12)
    plt.legend(loc='upper right', fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{VIS_DIR}/gb_train_val_loss.png', dpi=300)
    plt.close()
    print(f"  Saved: {VIS_DIR}/gb_train_val_loss.png")
    
    # 4. Test vs Val Loss
    print("Creating test vs val loss curve...")
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history['test_loss'], 'g-', label='Test Loss', linewidth=2)
    plt.plot(epochs, history['val_loss'], 'r--', label='Validation Loss', linewidth=2)
    plt.title('Gradient Boosting: Test vs Validation Loss', fontsize=14)
    plt.xlabel('Number of Estimators', fontsize=12)
    plt.ylabel('Log Loss', fontsize=12)
    plt.legend(loc='upper right', fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{VIS_DIR}/gb_test_val_loss.png', dpi=300)
    plt.close()
    print(f"  Saved: {VIS_DIR}/gb_test_val_loss.png")
    
    # 5. Confusion Matrix
    print("Creating confusion matrix...")
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues',
        xticklabels=CLASS_LABELS,
        yticklabels=CLASS_LABELS
    )
    plt.title(f'Gradient Boosting Confusion Matrix\nAccuracy: {accuracy:.2f}%', fontsize=14)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(f'{VIS_DIR}/gb_confusion_matrix.png', dpi=300)
    plt.close()
    print(f"  Saved: {VIS_DIR}/gb_confusion_matrix.png")
    
    # 2. Normalized Confusion Matrix
    print("Creating normalized confusion matrix...")
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm_normalized, 
        annot=True, 
        fmt='.2%', 
        cmap='Blues',
        xticklabels=CLASS_LABELS,
        yticklabels=CLASS_LABELS
    )
    plt.title(f'Gradient Boosting Normalized Confusion Matrix\nAccuracy: {accuracy:.2f}%', fontsize=14)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(f'{VIS_DIR}/gb_confusion_matrix_normalized.png', dpi=300)
    plt.close()
    print(f"  Saved: {VIS_DIR}/gb_confusion_matrix_normalized.png")
    
    # 3. Feature Importance
    print("Creating feature importance chart...")
    feature_names = X_train.columns
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=(12, 6))
    plt.bar(range(len(importances)), importances[indices], color='steelblue', edgecolor='black')
    plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45, ha='right')
    plt.title('Gradient Boosting Feature Importance', fontsize=14)
    plt.xlabel('Feature', fontsize=12)
    plt.ylabel('Importance', fontsize=12)
    plt.tight_layout()
    plt.savefig(f'{VIS_DIR}/gb_feature_importance.png', dpi=300)
    plt.close()
    print(f"  Saved: {VIS_DIR}/gb_feature_importance.png")
    
    # 4. Per-Class Accuracy Bar Chart
    print("Creating per-class accuracy chart...")
    per_class_acc = cm.diagonal() / cm.sum(axis=1) * 100
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(CLASS_LABELS, per_class_acc, color='steelblue', edgecolor='black')
    plt.axhline(y=accuracy, color='red', linestyle='--', label=f'Overall: {accuracy:.2f}%')
    
    for bar, acc in zip(bars, per_class_acc):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{acc:.1f}%', ha='center', va='bottom', fontsize=10)
    
    plt.title('Gradient Boosting Per-Class Accuracy', fontsize=14)
    plt.xlabel('Category', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.ylim(0, 105)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'{VIS_DIR}/gb_per_class_accuracy.png', dpi=300)
    plt.close()
    print(f"  Saved: {VIS_DIR}/gb_per_class_accuracy.png")
    
    print("\nAll visualizations saved successfully!")

# =============================================================================
# Save Model
# =============================================================================
def save_model(model):
    """Save trained model."""
    print("\n" + "=" * 60)
    print("SAVING MODEL")
    print("=" * 60)
    
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to: {MODEL_PATH}")

# =============================================================================
# Main Execution
# =============================================================================
def main():
    """Main execution function."""
    print("\n" + "=" * 60)
    print("GRADIENT BOOSTING CLASSIFIER (REGULARIZED)")
    print("E-Commerce Product Classification")
    print("=" * 60 + "\n")
    
    # Load data
    X_train, y_train, X_val, y_val, X_test, y_test = load_data()
    
    # Train model (now also returns history)
    model, history = train_model(X_train, y_train, X_val, y_val, X_test, y_test)
    
    # Evaluate model
    y_pred, accuracy = evaluate_model(model, X_test, y_test)
    
    # Create visualizations (now includes learning curves)
    create_visualizations(model, y_test, y_pred, accuracy, X_train, history)
    
    # Save model
    save_model(model)
    
    print("\n" + "=" * 60)
    print(f"FINAL TEST ACCURACY: {accuracy:.2f}%")
    print("=" * 60 + "\n")
    
    return accuracy

if __name__ == "__main__":
    main()
