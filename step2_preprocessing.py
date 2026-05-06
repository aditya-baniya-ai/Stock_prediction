"""
Step 2: Data Preprocessing & Feature Engineering
=================================================
Kaggle Competition: Stock Market Signal - Predict Next-Day Returns
Authors: Aaditya Baniya, Prakriti Gautam

This script:
  - Loads raw train/test CSV files
  - Handles missing values
  - Removes low-variance and highly-correlated features
  - Applies feature scaling
  - Saves processed arrays for use in model training
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
import warnings
import joblib

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.feature_selection import VarianceThreshold

warnings.filterwarnings("ignore")

# ── Output directory ──────────────────────────────────────────────────────────
os.makedirs("outputs/preprocessing", exist_ok=True)
os.makedirs("outputs/processed_data", exist_ok=True)

# ── Load metadata from EDA ────────────────────────────────────────────────────
with open("outputs/eda/meta.json") as f:
    meta = json.load(f)
TARGET = meta["target_col"]

# ── 1. Load Data ──────────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 2: PREPROCESSING & FEATURE ENGINEERING")
print("=" * 60)

train = pd.read_csv("data/train.csv")
test  = pd.read_csv("data/test.csv")

print(f"Train: {train.shape}  |  Test: {test.shape}")

# Separate features and target
X_train_raw = train.drop(columns=[TARGET])
y_train     = train[TARGET].values
X_test_raw  = test.copy()

# Remove any ID-like columns (non-numeric or constant)
id_cols = [c for c in X_train_raw.columns if X_train_raw[c].nunique() <= 1]
if id_cols:
    print(f"\nDropping constant columns: {id_cols}")
    X_train_raw.drop(columns=id_cols, inplace=True)
    X_test_raw.drop(columns=id_cols, errors="ignore", inplace=True)

# Keep only numeric features
X_train_raw = X_train_raw.select_dtypes(include=[np.number])
X_test_raw  = X_test_raw[X_train_raw.columns.intersection(X_test_raw.columns)]

print(f"\nNumeric features before selection: {X_train_raw.shape[1]}")

# ── 2. Missing Value Imputation ───────────────────────────────────────────────
print("\n--- Missing Value Imputation (median) ---")
imputer = SimpleImputer(strategy="median")
X_train_imp = imputer.fit_transform(X_train_raw)
X_test_imp  = imputer.transform(X_test_raw)

joblib.dump(imputer, "outputs/processed_data/imputer.pkl")
print(f"Imputed shape - Train: {X_train_imp.shape}  Test: {X_test_imp.shape}")

# ── 3. Variance Threshold (remove near-zero variance) ────────────────────────
print("\n--- Variance Threshold Feature Selection ---")
var_selector = VarianceThreshold(threshold=0.001)
X_train_var  = var_selector.fit_transform(X_train_imp)
X_test_var   = var_selector.transform(X_test_imp)
kept_mask    = var_selector.get_support()
feature_names = X_train_raw.columns[kept_mask].tolist()

removed_var = X_train_raw.shape[1] - X_train_var.shape[1]
print(f"Removed {removed_var} near-zero-variance features")
print(f"Remaining features: {X_train_var.shape[1]}")

joblib.dump(var_selector, "outputs/processed_data/var_selector.pkl")

# ── 4. Remove Highly Correlated Features ─────────────────────────────────────
print("\n--- Removing Highly Correlated Features (threshold=0.95) ---")

corr_df = pd.DataFrame(X_train_var, columns=feature_names).corr().abs()
upper   = corr_df.where(np.triu(np.ones(corr_df.shape), k=1).astype(bool))
drop_cols = [col for col in upper.columns if any(upper[col] > 0.95)]
keep_idx  = [i for i, c in enumerate(feature_names) if c not in drop_cols]

X_train_uncorr = X_train_var[:, keep_idx]
X_test_uncorr  = X_test_var[:, keep_idx]
feature_names  = [feature_names[i] for i in keep_idx]

print(f"Removed {len(drop_cols)} highly correlated features")
print(f"Remaining features: {X_train_uncorr.shape[1]}")

np.save("outputs/processed_data/keep_idx.npy", np.array(keep_idx))
pd.Series(feature_names).to_csv("outputs/processed_data/feature_names.csv",
                                 index=False, header=["feature"])

# Plot correlation heatmap of remaining features (sample 40)
sample_n  = min(40, len(feature_names))
sample_fn = feature_names[:sample_n]
corr_final = pd.DataFrame(X_train_uncorr[:, :sample_n],
                           columns=sample_fn).corr()
fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(corr_final, annot=False, cmap="coolwarm", center=0,
            linewidths=0.3, ax=ax, cbar_kws={"shrink": 0.8})
ax.set_title(f"Correlation Heatmap After Filtering (first {sample_n} features)",
             fontsize=12)
plt.tight_layout()
plt.savefig("outputs/preprocessing/correlation_after_filtering.png", dpi=150)
plt.close()
print("Saved: outputs/preprocessing/correlation_after_filtering.png")

# ── 5. Feature Scaling ────────────────────────────────────────────────────────
print("\n--- Feature Scaling (RobustScaler) ---")
# RobustScaler is better for financial data that may have outliers
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train_uncorr)
X_test_scaled  = scaler.transform(X_test_uncorr)

joblib.dump(scaler, "outputs/processed_data/scaler.pkl")
print("RobustScaler fitted and saved.")

# Also save StandardScaler version for models that need it
std_scaler = StandardScaler()
X_train_std = std_scaler.fit_transform(X_train_uncorr)
X_test_std  = std_scaler.transform(X_test_uncorr)
joblib.dump(std_scaler, "outputs/processed_data/std_scaler.pkl")

# ── 6. Distribution Check After Scaling ──────────────────────────────────────
print("\n--- Distribution Check After Scaling ---")
sample_feats = min(9, X_train_scaled.shape[1])
fig, axes = plt.subplots(3, 3, figsize=(12, 9))
axes = axes.flatten()
for i in range(sample_feats):
    axes[i].hist(X_train_scaled[:, i], bins=60, color="#3498db",
                 edgecolor="white", alpha=0.8)
    axes[i].set_title(feature_names[i], fontsize=8)
    axes[i].tick_params(labelsize=7)
plt.suptitle("Feature Distributions After RobustScaling (sample)", fontsize=12)
plt.tight_layout()
plt.savefig("outputs/preprocessing/scaled_distributions.png", dpi=150)
plt.close()
print("Saved: outputs/preprocessing/scaled_distributions.png")

# ── 7. Class Balance Check ────────────────────────────────────────────────────
print("\n--- Class Balance ---")
unique, counts = np.unique(y_train, return_counts=True)
for u, c in zip(unique, counts):
    print(f"  Class {u}: {c:,} ({c/len(y_train)*100:.2f}%)")

# Check if resampling is needed
imbalance_ratio = counts.max() / counts.min()
print(f"  Imbalance ratio: {imbalance_ratio:.3f}")
if imbalance_ratio > 1.5:
    print("  ⚠ Class imbalance detected — consider class_weight='balanced'")
else:
    print("  ✓ Classes are approximately balanced")

# ── 8. Save Processed Data ───────────────────────────────────────────────────
print("\n--- Saving Processed Data ---")
np.save("outputs/processed_data/X_train_scaled.npy", X_train_scaled)
np.save("outputs/processed_data/X_train_std.npy",    X_train_std)
np.save("outputs/processed_data/X_test_scaled.npy",  X_test_scaled)
np.save("outputs/processed_data/X_test_std.npy",     X_test_std)
np.save("outputs/processed_data/y_train.npy",         y_train)

# Save preprocessing summary
summary = {
    "original_features":    int(X_train_raw.shape[1]),
    "after_variance":       int(X_train_var.shape[1]),
    "after_corr_filter":    int(X_train_uncorr.shape[1]),
    "final_features":       int(X_train_scaled.shape[1]),
    "train_samples":        int(X_train_scaled.shape[0]),
    "test_samples":         int(X_test_scaled.shape[0]),
    "class_0":              int(counts[0]) if 0 in unique else 0,
    "class_1":              int(counts[1]) if 1 in unique else 0,
    "imbalance_ratio":      round(float(imbalance_ratio), 4),
    "scaler":               "RobustScaler",
    "imputer":              "SimpleImputer(median)",
}
with open("outputs/processed_data/preprocessing_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\nPreprocessing Summary:")
print(json.dumps(summary, indent=2))
print("\n✓ PREPROCESSING COMPLETE — data saved to outputs/processed_data/")
