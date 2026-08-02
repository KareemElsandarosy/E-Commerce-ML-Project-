# correlation_matrix.py - Correlation Matrix Analysis
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(os.path.dirname(SCRIPT_DIR), "data", "train_preprocessed.csv")

# Load data
print("Loading data...")
df = pd.read_csv(DATA_FILE)
print(f"Shape: {df.shape}")

# Rename label to Category for display
df = df.rename(columns={'label': 'Category'})

# Compute correlation matrix
print("Computing correlation matrix...")
corr_matrix = df.corr()

# Create visualization
print("Creating visualization...")
plt.figure(figsize=(20, 18))
sns.heatmap(
    corr_matrix, 
    annot=True, 
    fmt='.4f', 
    cmap='RdBu_r',
    center=0, 
    vmin=-1, 
    vmax=1, 
    square=True,
    linewidths=0.5, 
    cbar_kws={"shrink": 0.8},
    annot_kws={"size": 9}
)
plt.title('Correlation Matrix', fontsize=16, fontweight='bold')
plt.xticks(rotation=45, ha='right', fontsize=11)
plt.yticks(rotation=0, fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(SCRIPT_DIR, 'correlation_matrix.png'), dpi=300, bbox_inches='tight')
plt.close()

print("✓ correlation_matrix.png saved!")
