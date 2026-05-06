"""
Step 1: Data Loading and Exploratory Data Analysis (EDA)
=========================================================
Kaggle Competition: Stock Market Signal - Predict Next-Day Returns
Authors: Aaditya Baniya, Prakriti Gautam

This script loads the dataset, inspects its structure, and generates
visualizations to understand the data before modeling.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import os
import warnings

warnings.filterwarnings("ignore")

# ── Output directory ──────────────────────────────────────────────────────────
os.makedirs("outputs/eda", exist_ok=True)

# ── 1. Load Data ──────────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 1: LOADING DATA")
print("=" * 60)

train = pd.read_csv("data/train.csv")
test  = pd.read_csv("data/test.csv")

print(f"Train shape : {train.shape}")
print(f"Test shape  : {test.shape}")
print(f"\nTrain columns ({len(train.columns)}):\n{list(train.columns)}")

# ── 2. Basic Info ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 2: BASIC DATASET INFO")
print("=" * 60)

print("\n--- Data Types ---")
print(train.dtypes.value_counts())

print("\n--- First 5 rows ---")
print(train.head())

print("\n--- Descriptive Statistics ---")
desc = train.describe()
print(desc)
desc.to_csv("outputs/eda/descriptive_statistics.csv")

# ── 3. Missing Values ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 3: MISSING VALUE ANALYSIS")
print("=" * 60)

missing_train = train.isnull().sum()
missing_pct   = (missing_train / len(train) * 100).round(2)
missing_df    = pd.DataFrame({"Missing Count": missing_train,
                               "Missing %":     missing_pct})
missing_df    = missing_df[missing_df["Missing Count"] > 0].sort_values(
                    "Missing %", ascending=False)

if missing_df.empty:
    print("No missing values in training data.")
else:
    print(missing_df.head(20))
    missing_df.to_csv("outputs/eda/missing_values.csv")

    # Plot top-20 missing features
    top_missing = missing_df.head(20)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x=top_missing["Missing %"], y=top_missing.index, ax=ax,
                palette="Reds_r")
    ax.set_title("Top 20 Features by Missing Value %", fontsize=13)
    ax.set_xlabel("Missing %")
    plt.tight_layout()
    plt.savefig("outputs/eda/missing_values.png", dpi=150)
    plt.close()
    print("Saved: outputs/eda/missing_values.png")

# ── 4. Target Distribution ────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 4: TARGET VARIABLE DISTRIBUTION")
print("=" * 60)

target_col = "label"  # adjust if different in actual CSV
if target_col not in train.columns:
    # Try common names
    for cand in ["target", "Target", "label", "Label", "y"]:
        if cand in train.columns:
            target_col = cand
            break

target_counts = train[target_col].value_counts()
target_pct    = train[target_col].value_counts(normalize=True) * 100

print(f"Target column : '{target_col}'")
print(target_counts)
print(f"\nClass balance:\n{target_pct.round(2)}")

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

# Bar chart
axes[0].bar(["Down (0)", "Up (1)"], target_counts.values,
            color=["#e74c3c", "#2ecc71"], edgecolor="white", linewidth=1.2)
axes[0].set_title("Class Distribution (Count)")
axes[0].set_ylabel("Count")
for i, v in enumerate(target_counts.values):
    axes[0].text(i, v + 200, f"{v:,}", ha="center", fontweight="bold")

# Pie chart
axes[1].pie(target_counts.values, labels=["Down (0)", "Up (1)"],
            autopct="%1.1f%%", colors=["#e74c3c", "#2ecc71"],
            startangle=90)
axes[1].set_title("Class Distribution (Proportion)")

plt.suptitle("Target Variable Distribution", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/eda/target_distribution.png", dpi=150)
plt.close()
print("Saved: outputs/eda/target_distribution.png")

# ── 5. Feature Distributions ──────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 5: FEATURE DISTRIBUTIONS (sample)")
print("=" * 60)

feature_cols = [c for c in train.columns if c != target_col]
numeric_cols = train[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
print(f"Total numeric features: {len(numeric_cols)}")

# Plot histograms for first 16 numeric features
sample_feats = numeric_cols[:16]
fig, axes = plt.subplots(4, 4, figsize=(16, 12))
axes = axes.flatten()
for i, col in enumerate(sample_feats):
    axes[i].hist(train[col].dropna(), bins=50, color="#3498db",
                 edgecolor="white", alpha=0.8)
    axes[i].set_title(col, fontsize=8)
    axes[i].set_xlabel("")
    axes[i].tick_params(labelsize=7)
plt.suptitle("Feature Distributions (First 16 Features)", fontsize=13,
             fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/eda/feature_distributions.png", dpi=150)
plt.close()
print("Saved: outputs/eda/feature_distributions.png")

# ── 6. Correlation Heatmap ────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 6: CORRELATION HEATMAP (top features)")
print("=" * 60)

# Use up to 30 features for readability
corr_cols = numeric_cols[:30] + [target_col]
corr_matrix = train[corr_cols].corr()

fig, ax = plt.subplots(figsize=(14, 11))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=False, fmt=".2f",
            cmap="coolwarm", center=0, linewidths=0.4, ax=ax,
            cbar_kws={"shrink": 0.8})
ax.set_title("Feature Correlation Heatmap (Top 30 + Target)", fontsize=13,
             fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/eda/correlation_heatmap.png", dpi=150)
plt.close()
print("Saved: outputs/eda/correlation_heatmap.png")

# ── 7. Feature-Target Correlation ────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 7: FEATURE CORRELATION WITH TARGET")
print("=" * 60)

target_corr = (train[numeric_cols]
               .corrwith(train[target_col])
               .abs()
               .sort_values(ascending=False))
top20_corr = target_corr.head(20)
print(top20_corr)
target_corr.to_csv("outputs/eda/feature_target_correlation.csv",
                   header=["abs_correlation"])

fig, ax = plt.subplots(figsize=(9, 7))
sns.barplot(x=top20_corr.values, y=top20_corr.index, ax=ax,
            palette="Blues_r")
ax.set_title("Top 20 Features by |Correlation| with Target", fontsize=13)
ax.set_xlabel("|Pearson Correlation|")
plt.tight_layout()
plt.savefig("outputs/eda/feature_target_correlation.png", dpi=150)
plt.close()
print("Saved: outputs/eda/feature_target_correlation.png")

# ── 8. Box Plots by Class ─────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 8: FEATURE BOX PLOTS BY CLASS (top 8)")
print("=" * 60)

top8_feats = top20_corr.head(8).index.tolist()
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes = axes.flatten()
for i, col in enumerate(top8_feats):
    train.boxplot(column=col, by=target_col, ax=axes[i], showfliers=False)
    axes[i].set_title(col, fontsize=9)
    axes[i].set_xlabel(f"Target ({target_col})")
    axes[i].tick_params(labelsize=8)
plt.suptitle("Feature Distribution by Target Class (Top 8 Correlated)",
             fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/eda/boxplots_by_class.png", dpi=150)
plt.close()
print("Saved: outputs/eda/boxplots_by_class.png")

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("EDA COMPLETE — outputs saved to outputs/eda/")
print("=" * 60)

# Save metadata for downstream scripts
meta = {
    "target_col":     target_col,
    "n_train":        len(train),
    "n_test":         len(test),
    "n_features":     len(feature_cols),
    "n_numeric":      len(numeric_cols),
    "class_0_count":  int(target_counts.get(0, 0)),
    "class_1_count":  int(target_counts.get(1, 0)),
}
import json
with open("outputs/eda/meta.json", "w") as f:
    json.dump(meta, f, indent=2)
print("\nMetadata saved to outputs/eda/meta.json")
print(json.dumps(meta, indent=2))
