# draw_tree.py - Visualize Decision Tree Model
"""
Visualizes the trained Decision Tree model structure.
"""

import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree, export_text
import os

# =============================================================================
# Configuration
# =============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
MODEL_PATH = os.path.join(SCRIPT_DIR, "models", "dt_model.joblib")
VIS_DIR = os.path.join(SCRIPT_DIR, "visualizations")
DATA_PATH = os.path.join(PROJECT_DIR, "data", "train_preprocessed.csv")

CLASS_LABELS = ['Apparel', 'Books', 'Electronics', 'Footwear', 'Home Appliances']

print("=" * 60)
print("Decision Tree - Tree Visualization")
print("=" * 60)

# =============================================================================
# Load Model and Data
# =============================================================================
print("\n[1] Loading model and data...")
model = joblib.load(MODEL_PATH)
train_df = pd.read_csv(DATA_PATH)
feature_names = train_df.drop('label', axis=1).columns.tolist()

print(f"    Model loaded successfully")
print(f"    Features: {len(feature_names)}")
print(f"    Tree depth: {model.get_depth()}")
print(f"    Number of leaves: {model.get_n_leaves()}")
print(f"    Total nodes: {model.tree_.node_count}")

# =============================================================================
# Draw Full Tree (Overview)
# =============================================================================
print("\n[2] Drawing full tree overview...")

# Calculate figure size based on tree complexity
depth = model.get_depth()
n_leaves = model.get_n_leaves()
fig_width = min(50, max(20, n_leaves * 2))
fig_height = min(30, max(10, depth * 3))

fig, ax = plt.subplots(figsize=(fig_width, fig_height), dpi=100)

plot_tree(
    model,
    feature_names=feature_names,
    class_names=CLASS_LABELS,
    filled=True,
    rounded=True,
    fontsize=8,
    ax=ax,
    impurity=True,
    proportion=True,
    max_depth=5  # Limit display depth for readability
)

ax.set_title(f"Decision Tree (showing depth ≤ 5)\n"
             f"Full tree: depth={depth}, leaves={n_leaves}, nodes={model.tree_.node_count}", 
             fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(VIS_DIR, 'dt_tree_overview.png'), dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print(f"    ✓ Saved: dt_tree_overview.png")

# =============================================================================
# Draw Top of Tree (First 3 Levels - Detailed)
# =============================================================================
print("\n[3] Drawing top 3 levels (detailed)...")

fig, ax = plt.subplots(figsize=(24, 12), dpi=100)

plot_tree(
    model,
    feature_names=feature_names,
    class_names=CLASS_LABELS,
    filled=True,
    rounded=True,
    fontsize=10,
    ax=ax,
    impurity=True,
    proportion=True,
    max_depth=3  # Show only top 3 levels
)

ax.set_title(f"Decision Tree - Top 3 Levels (Root Decisions)\n"
             f"These are the most important splits", 
             fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(VIS_DIR, 'dt_tree_top3.png'), dpi=200, bbox_inches='tight', facecolor='white')
plt.close()
print(f"    ✓ Saved: dt_tree_top3.png")

# =============================================================================
# Export Text Representation
# =============================================================================
print("\n[4] Exporting text representation...")

tree_text = export_text(
    model, 
    feature_names=feature_names,
    max_depth=10,
    show_weights=True
)

# Save to file
text_path = os.path.join(VIS_DIR, 'dt_tree_rules.txt')
with open(text_path, 'w') as f:
    f.write("Decision Tree Rules\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"Tree Statistics:\n")
    f.write(f"  - Depth: {model.get_depth()}\n")
    f.write(f"  - Leaves: {model.get_n_leaves()}\n")
    f.write(f"  - Nodes: {model.tree_.node_count}\n\n")
    f.write("Decision Rules (first 10 levels):\n")
    f.write("-" * 60 + "\n")
    f.write(tree_text)

print(f"    ✓ Saved: dt_tree_rules.txt")

# Print first few rules to console
print("\n    First few decision rules:")
rules_lines = tree_text.split('\n')[:20]
for line in rules_lines:
    print(f"    {line}")
if len(tree_text.split('\n')) > 20:
    print("    ... (see dt_tree_rules.txt for full rules)")

# =============================================================================
# Summary
# =============================================================================
print("\n" + "=" * 60)
print("VISUALIZATION COMPLETE")
print("=" * 60)
print(f"\nTree Statistics:")
print(f"  - Depth: {model.get_depth()}")
print(f"  - Leaves: {model.get_n_leaves()}")
print(f"  - Total nodes: {model.tree_.node_count}")
print(f"\nFiles saved in: {VIS_DIR}")
print("  - dt_tree_overview.png (full tree, max 5 levels shown)")
print("  - dt_tree_top3.png (detailed top 3 levels)")
print("  - dt_tree_rules.txt (text representation)")
print("=" * 60)
