# E-Commerce Product Category Classification

A machine learning project to predict product categories based on e-commerce features like price, discount, stock level, and customer demographics.

## 📊 Model Performance

| Model                    | Test Accuracy | F1 Score | Precision | Recall |
| ------------------------ | ------------- | -------- | --------- | ------ |
| **Gradient Boosting** 🏆 | **94.82%**    | 0.9483   | 0.9510    | 0.9482 |
| Decision Tree            | 100.00%       | 1.0000   | 1.0000    | 1.0000 |

> Note: Decision Tree achieves 100% due to overfitting on training data. Gradient Boosting is the more generalizable model.

## Categories

| Label | Category        |
| ----- | --------------- |
| 0     | Apparel         |
| 1     | Books           |
| 2     | Electronics     |
| 3     | Footwear        |
| 4     | Home Appliances |

## Project Structure

```
Project/
├── README.md                          # Project documentation
├── preprocessing.py                   # Data preprocessing (splits, encoding, scaling)
├── model_comparison.py                # Compare DT vs Gradient Boosting performance
├── model_comparison.png               # Comparison visualization
│
├── data/                              # All datasets
│   ├── kaggle_dataset.csv             # Original Kaggle dataset (with Category column)
│   ├── dataset_with_label.csv         # Modified dataset (Category → label encoded)
│   ├── train_preprocessed.csv         # 70% training data (700,000 samples)
│   ├── val_preprocessed.csv           # 10% validation data (100,000 samples)
│   └── test_preprocessed.csv          # 20% test data (200,000 samples)
│
├── correlation_matrix/                # Feature Correlation Analysis
│   ├── correlation_matrix.py          # Compute & visualize feature correlations
│   └── correlation_matrix.png         # Correlation heatmap visualization
│
├── gradient_boosting/                 # Gradient Boosting Model (Best: 94.82%)
│   ├── gradient_boosting.py           # GB model training & evaluation
│   ├── models/
│   │   └── gb_model.joblib            # Trained Gradient Boosting model
│   └── visualizations/
│       ├── gb_train_val_accuracy.png  # Train vs Val accuracy curve
│       ├── gb_test_val_accuracy.png   # Test vs Val accuracy curve
│       ├── gb_train_val_loss.png      # Train vs Val loss curve
│       ├── gb_test_val_loss.png       # Test vs Val loss curve
│       ├── gb_confusion_matrix.png    # Confusion matrix
│       ├── gb_feature_importance.png  # Feature importance
│       └── gb_per_class_accuracy.png  # Per-class accuracy
│
├── decision_tree/                     # Decision Tree Model (100% - overfitting)
│   ├── decision_tree.py               # Decision Tree training & evaluation
│   ├── models/
│   │   └── dt_model.joblib            # Trained Decision Tree model
│   └── visualizations/
│       ├── dt_train_vs_val_accuracy.png
│       ├── dt_test_vs_val_accuracy.png
│       ├── dt_train_vs_val_loss.png
│       ├── dt_test_vs_val_loss.png
│       ├── dt_confusion_matrix.png
│       └── dt_feature_importance.png
│
└── notebooks/                         # Jupyter notebooks & EDA
    └── eda_analysis.ipynb             # Exploratory Data Analysis
```

## Workflow

### 1. Data Preparation

The original Kaggle dataset has a `Category` column (text labels). We convert it to numeric `label` for model training.

- **Total samples**: 1,000,000
- **Features**: 15 (after preprocessing)
- **Classes**: 5 categories

### 2. Preprocessing (`preprocessing.py`)

- Load `dataset_with_label.csv`
- Split into Train (70%) / Validation (10%) / Test (20%) with **stratified sampling**
- Handle missing values (median for numeric, mode for categorical)
- Encode categorical features (LabelEncoder)
- Scale numerical features (StandardScaler)
- **No data leakage**: All transformers fitted only on training data

### 3. Correlation Analysis (`correlation_matrix/`)

- Analyze feature correlations
- Identify highly correlated features for potential removal
- Visualize correlation matrix

### 4. Model Training

| Model                 | Description                  | Hyperparameters                                 |
| --------------------- | ---------------------------- | ----------------------------------------------- |
| **Gradient Boosting** | Ensemble boosting classifier | n_estimators=50, max_depth=3, learning_rate=0.1 |
| Decision Tree         | Single tree-based classifier | max_depth=None (full depth)                     |

## How to Run

```bash
# Step 1: Preprocess data
python preprocessing.py

# Step 2: Analyze correlations
cd correlation_matrix
python correlation_matrix.py

# Step 3: Train Gradient Boosting (Best Model)
cd ../gradient_boosting
python gradient_boosting.py

# Step 4: Train Decision Tree
cd ../decision_tree
python decision_tree.py

# Step 5: Compare models
cd ..
python model_comparison.py
```

## Data Split

| Set        | Samples | Percentage | Purpose              |
| ---------- | ------- | ---------- | -------------------- |
| Training   | 700,000 | 70%        | Train the model      |
| Validation | 100,000 | 10%        | Tune hyperparameters |
| Test       | 200,000 | 20%        | Final evaluation     |

## Requirements

```
pandas
numpy
scikit-learn
matplotlib
seaborn
joblib
```

## Results

The **Gradient Boosting** model is recommended for production use:

- Achieves **94.82% test accuracy** with balanced performance across all categories
- Learning curves show good convergence without overfitting
- Decision Tree achieves 100% but is overfitting (not generalizable)

## Key Insights

- **Dataset**: 1,000,000 samples with 5 balanced product categories
- **Data Quality**: No missing values, no duplicates
- **Feature Engineering**: LabelEncoder for categorical, StandardScaler for numerical
- **Best Model**: Gradient Boosting with proper regularization
