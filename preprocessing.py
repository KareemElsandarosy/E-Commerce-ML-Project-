# preprocessing.py
"""
Preprocessing pipeline for E-commerce Category Classification.
Handles: train/val/test split, imputation, encoding, scaling.

Key principles:
- All transformers are fitted ONLY on training data (no data leakage)
- Validation and test sets are transformed using pre-fitted objects
- Safe DataFrame operations with .copy() to avoid in-place mutation issues
"""

import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

# =============================================================================
# STEP 1: Load Data
# =============================================================================
df = pd.read_csv("data/dataset_with_label.csv")
print(f"Loaded dataset: {df.shape[0]:,} rows, {df.shape[1]} columns")

# =============================================================================
# STEP 2: Split into Train/Val/Test (70/10/20)
# =============================================================================
X = df.drop("label", axis=1)
y = df["label"]

# First split: 70% train, 30% temp
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

# Second split: 10% val (1/3 of 30%), 20% test (2/3 of 30%)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=2/3, random_state=42, stratify=y_temp
)

print(f"Split sizes: Train={len(X_train):,}, Val={len(X_val):,}, Test={len(X_test):,}")

# =============================================================================
# STEP 3: Create Independent Copies (Avoid In-Place Mutation Issues)
# =============================================================================
X_train = X_train.copy()
X_val = X_val.copy()
X_test = X_test.copy()

y_train = y_train.copy()
y_val = y_val.copy()
y_test = y_test.copy()

# =============================================================================
# STEP 4: Identify Column Types
# =============================================================================
cat_cols = X_train.select_dtypes(include=['object']).columns.tolist()
num_cols = X_train.select_dtypes(exclude=['object']).columns.tolist()

print(f"Categorical columns ({len(cat_cols)}): {cat_cols}")
print(f"Numerical columns ({len(num_cols)}): {num_cols}")

# =============================================================================
# STEP 5: Initialize Preprocessing Objects
# =============================================================================
num_imputer = SimpleImputer(strategy="median")
cat_imputer = SimpleImputer(strategy="most_frequent")
scaler = StandardScaler()
label_encoders = {}  # One LabelEncoder per categorical column

# =============================================================================
# STEP 6: Fit on Training Data ONLY, Then Transform All Splits
# =============================================================================

# --- 6a: Numerical Imputation ---
# Fit on train, transform all
X_train[num_cols] = num_imputer.fit_transform(X_train[num_cols])
X_val[num_cols] = num_imputer.transform(X_val[num_cols])
X_test[num_cols] = num_imputer.transform(X_test[num_cols])

# --- 6b: Categorical Imputation ---
# Fit on train, transform all
X_train[cat_cols] = cat_imputer.fit_transform(X_train[cat_cols])
X_val[cat_cols] = cat_imputer.transform(X_val[cat_cols])
X_test[cat_cols] = cat_imputer.transform(X_test[cat_cols])

# --- 6c: Label Encoding for Categorical Columns ---
# NOTE: LabelEncoder will raise an error if val/test contain categories not seen in train.
# For production systems, consider using OrdinalEncoder with handle_unknown='use_encoded_value'
# or a custom solution that maps unknown categories to a special value.
for col in cat_cols:
    le = LabelEncoder()
    # Fit only on training data
    X_train[col] = le.fit_transform(X_train[col])
    # Transform val/test using the same encoder
    X_val[col] = le.transform(X_val[col])
    X_test[col] = le.transform(X_test[col])
    # Store encoder for potential future use
    label_encoders[col] = le

# --- 6d: Standard Scaling for Numerical Columns ---
# Fit on train, transform all
X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
X_val[num_cols] = scaler.transform(X_val[num_cols])
X_test[num_cols] = scaler.transform(X_test[num_cols])

# =============================================================================
# STEP 7: Concatenate Features and Labels (Safe Index Handling)
# =============================================================================
# Reset indices to ensure proper alignment when concatenating
train_df = pd.concat([X_train.reset_index(drop=True), y_train.reset_index(drop=True)], axis=1)
val_df = pd.concat([X_val.reset_index(drop=True), y_val.reset_index(drop=True)], axis=1)
test_df = pd.concat([X_test.reset_index(drop=True), y_test.reset_index(drop=True)], axis=1)

# =============================================================================
# STEP 8: Save Preprocessed Datasets
# =============================================================================
train_df.to_csv("data/train_preprocessed.csv", index=False)
val_df.to_csv("data/val_preprocessed.csv", index=False)
test_df.to_csv("data/test_preprocessed.csv", index=False)

print("\n✓ Preprocessing completed!")
print(f"  - data/train_preprocessed.csv ({len(train_df):,} rows)")
print(f"  - data/val_preprocessed.csv ({len(val_df):,} rows)")
print(f"  - data/test_preprocessed.csv ({len(test_df):,} rows)")