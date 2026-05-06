"""
Step 3: Baseline Models — Logistic Regression & Decision Tree
=============================================================
Kaggle Competition: Stock Market Signal - Predict Next-Day Returns
Authors: Aaditya Baniya, Prakriti Gautam

This script trains and evaluates two baseline classifiers:
  1. Logistic Regression (with L2 regularization)
  2. Decision Tree Classifier

Evaluation metric: AUC-ROC (5-fold Stratified Cross-Validation)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import json
import os
import warnings
import joblib

from sklearn.linear_model   import LogisticRegression
from sklearn.tree           import DecisionTreeClassifier
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                      learning_curve)
from sklearn.metrics        import (roc_auc_score, roc_curve,
                                    confusion_matrix, classification_report,
                                    ConfusionMatrixDisplay)

warnings.filterwarnings("ignore")

# ── Output directory ──────────────────────────────────────────────────────────
os.makedirs("outputs/baseline", exist_ok=True)

# ── Load Processed Data ───────────────────────────────────────────────────────
print("=" * 60)
print("STEP 3: BASELINE MODELS")
print("=" * 60)

X_train = np.load("outputs/processed_data/X_train_scaled.npy")
X_std   = np.load("outputs/processed_data/X_train_std.npy")   # for LR
y_train = np.load("outputs/processed_data/y_train.npy")

with open("outputs/processed_data/preprocessing_summary.json") as f:
    pp_summary = json.load(f)

print(f"X_train shape : {X_train.shape}")
print(f"y_train shape : {y_train.shape}")
print(f"Features      : {pp_summary['final_features']}")

# Cross-validation setup
CV       = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
RESULTS  = {}          # store results for comparison

# ─────────────────────────────────────────────────────────────────────────────
# Helper: Full CV evaluation with ROC curve
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_model(model, X, y, name, cv=CV, color="#3498db"):
    """
    Run stratified K-fold CV, collect AUC scores, and plot ROC curves
    from each fold overlaid on a single axis.
    Returns dict with mean/std AUC.
    """
    print(f"\n{'─'*50}")
    print(f"  Evaluating: {name}")
    print(f"{'─'*50}")

    tprs, aucs = [], []
    mean_fpr   = np.linspace(0, 1, 100)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # --- ROC per fold ---
    for fold, (tr_idx, val_idx) in enumerate(cv.split(X, y)):
        model.fit(X[tr_idx], y[tr_idx])
        y_prob = model.predict_proba(X[val_idx])[:, 1]
        fpr, tpr, _ = roc_curve(y[val_idx], y_prob)
        auc_val     = roc_auc_score(y[val_idx], y_prob)
        aucs.append(auc_val)

        interp_tpr = np.interp(mean_fpr, fpr, tpr)
        interp_tpr[0] = 0.0
        tprs.append(interp_tpr)

        axes[0].plot(fpr, tpr, alpha=0.35, lw=1.2, color=color,
                     label=f"Fold {fold+1} (AUC={auc_val:.4f})" if fold < 3
                           else None)

    mean_tpr      = np.mean(tprs, axis=0)
    mean_tpr[-1]  = 1.0
    mean_auc      = np.mean(aucs)
    std_auc       = np.std(aucs)

    axes[0].plot(mean_fpr, mean_tpr, color=color, lw=2.5,
                 label=f"Mean ROC (AUC={mean_auc:.4f} ± {std_auc:.4f})")
    axes[0].fill_between(mean_fpr,
                          mean_tpr - np.std(tprs, axis=0),
                          mean_tpr + np.std(tprs, axis=0),
                          alpha=0.15, color=color)
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC=0.50)")
    axes[0].set(title=f"ROC Curve — {name}",
                xlabel="False Positive Rate",
                ylabel="True Positive Rate")
    axes[0].legend(fontsize=8)

    # --- AUC distribution per fold ---
    axes[1].bar(range(1, len(aucs)+1), aucs, color=color, edgecolor="white")
    axes[1].axhline(mean_auc, color="red", linestyle="--", linewidth=1.5,
                    label=f"Mean AUC = {mean_auc:.4f}")
    axes[1].axhline(0.5, color="gray", linestyle=":", linewidth=1.2,
                    label="Random baseline")
    axes[1].set(title=f"AUC per Fold — {name}",
                xlabel="Fold", ylabel="AUC-ROC",
                ylim=[max(0.45, mean_auc-0.05), min(1.0, mean_auc+0.05)])
    axes[1].legend(fontsize=9)
    axes[1].set_xticks(range(1, len(aucs)+1))

    plt.tight_layout()
    safe_name = name.lower().replace(" ", "_")
    plt.savefig(f"outputs/baseline/{safe_name}_roc.png", dpi=150)
    plt.close()
    print(f"  Saved: outputs/baseline/{safe_name}_roc.png")

    print(f"  AUC per fold: {[f'{a:.4f}' for a in aucs]}")
    print(f"  Mean AUC = {mean_auc:.4f}  |  Std = {std_auc:.4f}")

    return {"name": name, "aucs": aucs,
            "mean_auc": mean_auc, "std_auc": std_auc}


# ─────────────────────────────────────────────────────────────────────────────
# Helper: Confusion Matrix on last fold's predictions
# ─────────────────────────────────────────────────────────────────────────────
def plot_confusion(model, X, y, name, cv=CV):
    """Train on first 4 folds, evaluate on 5th fold, plot confusion matrix."""
    *_, (tr_idx, val_idx) = cv.split(X, y)     # use last fold
    model.fit(X[tr_idx], y[tr_idx])
    y_pred = model.predict(X[val_idx])
    y_prob = model.predict_proba(X[val_idx])[:, 1]

    cm   = confusion_matrix(y[val_idx], y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=["Down (0)", "Up (1)"])
    fig, ax = plt.subplots(figsize=(5, 4))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix — {name} (Fold 5)")
    plt.tight_layout()
    safe_name = name.lower().replace(" ", "_")
    plt.savefig(f"outputs/baseline/{safe_name}_confusion.png", dpi=150)
    plt.close()
    print(f"  Saved: outputs/baseline/{safe_name}_confusion.png")

    print(f"\n  Classification Report — {name}:")
    print(classification_report(y[val_idx], y_pred,
                                target_names=["Down", "Up"]))
    return model      # trained on last fold's train split


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL 1: Logistic Regression
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("MODEL 1: LOGISTIC REGRESSION")
print("=" * 60)

lr = LogisticRegression(
    C=0.1,                   # L2 regularization (1/lambda)
    penalty="l2",
    solver="lbfgs",
    max_iter=1000,
    class_weight="balanced", # handle any class imbalance
    random_state=42,
    n_jobs=-1
)

RESULTS["Logistic Regression"] = evaluate_model(
    lr, X_std, y_train, "Logistic Regression", color="#2980b9")
lr_trained = plot_confusion(lr, X_std, y_train, "Logistic Regression")
joblib.dump(lr_trained, "outputs/baseline/logistic_regression.pkl")

# Feature importance (coefficients)
feature_names = pd.read_csv("outputs/processed_data/feature_names.csv"
                             ).squeeze().tolist()
lr_coef = pd.Series(np.abs(lr_trained.coef_[0]),
                    index=feature_names).sort_values(ascending=False)
top_lr = lr_coef.head(20)

fig, ax = plt.subplots(figsize=(9, 7))
sns.barplot(x=top_lr.values, y=top_lr.index, ax=ax, palette="Blues_r")
ax.set_title("Logistic Regression — Top 20 Feature Importances (|coef|)",
             fontsize=12)
ax.set_xlabel("|Coefficient|")
plt.tight_layout()
plt.savefig("outputs/baseline/logistic_regression_feature_importance.png",
            dpi=150)
plt.close()
print("Saved: outputs/baseline/logistic_regression_feature_importance.png")


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL 2: Decision Tree
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("MODEL 2: DECISION TREE")
print("=" * 60)

dt = DecisionTreeClassifier(
    max_depth=5,             # shallow tree to avoid overfitting
    min_samples_split=100,
    min_samples_leaf=50,
    class_weight="balanced",
    criterion="gini",
    random_state=42
)

RESULTS["Decision Tree"] = evaluate_model(
    dt, X_train, y_train, "Decision Tree", color="#e67e22")
dt_trained = plot_confusion(dt, X_train, y_train, "Decision Tree")
joblib.dump(dt_trained, "outputs/baseline/decision_tree.pkl")

# Feature importance (Gini)
dt_imp  = pd.Series(dt_trained.feature_importances_,
                    index=feature_names).sort_values(ascending=False)
top_dt  = dt_imp.head(20)

fig, ax = plt.subplots(figsize=(9, 7))
sns.barplot(x=top_dt.values, y=top_dt.index, ax=ax, palette="Oranges_r")
ax.set_title("Decision Tree — Top 20 Feature Importances (Gini)",
             fontsize=12)
ax.set_xlabel("Feature Importance (Gini)")
plt.tight_layout()
plt.savefig("outputs/baseline/decision_tree_feature_importance.png", dpi=150)
plt.close()
print("Saved: outputs/baseline/decision_tree_feature_importance.png")

# Max-depth sensitivity
print("\n--- Decision Tree: Max-Depth Sensitivity ---")
depths = list(range(1, 16))
depth_aucs = []
for d in depths:
    dt_d = DecisionTreeClassifier(max_depth=d, min_samples_leaf=50,
                                  class_weight="balanced", random_state=42)
    scores = cross_val_score(dt_d, X_train, y_train, cv=CV,
                             scoring="roc_auc", n_jobs=-1)
    depth_aucs.append(scores.mean())
    print(f"  depth={d:2d}  AUC={scores.mean():.4f}")

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(depths, depth_aucs, marker="o", color="#e67e22", linewidth=2)
ax.axhline(0.5, color="gray", linestyle="--", linewidth=1)
ax.set(title="Decision Tree: AUC vs Max Depth",
       xlabel="Max Depth", ylabel="CV AUC-ROC")
ax.set_xticks(depths)
plt.tight_layout()
plt.savefig("outputs/baseline/decision_tree_depth_sensitivity.png", dpi=150)
plt.close()
print("Saved: outputs/baseline/decision_tree_depth_sensitivity.png")


# ═══════════════════════════════════════════════════════════════════════════════
# Baseline Comparison
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("BASELINE MODEL COMPARISON")
print("=" * 60)

comp_df = pd.DataFrame([
    {"Model": k, "Mean AUC": v["mean_auc"], "Std AUC": v["std_auc"]}
    for k, v in RESULTS.items()
])
comp_df.sort_values("Mean AUC", ascending=False, inplace=True)
print(comp_df.to_string(index=False))
comp_df.to_csv("outputs/baseline/baseline_comparison.csv", index=False)

fig, ax = plt.subplots(figsize=(7, 4))
colors = ["#2980b9", "#e67e22"]
ax.barh(comp_df["Model"], comp_df["Mean AUC"],
        xerr=comp_df["Std AUC"], color=colors[:len(comp_df)],
        align="center", edgecolor="white", capsize=5)
ax.axvline(0.5, color="red", linestyle="--", linewidth=1.2, label="Random")
ax.set(title="Baseline Model Comparison (CV AUC-ROC)",
       xlabel="Mean AUC-ROC")
ax.legend()
ax.set_xlim([0.48, max(comp_df["Mean AUC"]) + 0.03])
plt.tight_layout()
plt.savefig("outputs/baseline/baseline_comparison.png", dpi=150)
plt.close()
print("Saved: outputs/baseline/baseline_comparison.png")

# Save results
with open("outputs/baseline/baseline_results.json", "w") as f:
    json.dump({k: {"mean_auc": v["mean_auc"], "std_auc": v["std_auc"]}
               for k, v in RESULTS.items()}, f, indent=2)

print("\n✓ BASELINE COMPLETE")
