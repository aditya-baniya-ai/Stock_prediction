"""
Step 4: Advanced Models — Random Forest, XGBoost, LightGBM
===========================================================
Kaggle Competition: Stock Market Signal - Predict Next-Day Returns
Authors: Aaditya Baniya, Prakriti Gautam

This script trains and evaluates three powerful ensemble models:
  1. Random Forest
  2. XGBoost (Gradient Boosting)
  3. LightGBM (Light Gradient Boosting)

Each model is cross-validated with 5-fold Stratified KFold.
Feature importances are plotted for each model.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
import warnings
import joblib

from sklearn.ensemble        import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics         import roc_auc_score, roc_curve

import xgboost  as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")

# ── Output directory ──────────────────────────────────────────────────────────
os.makedirs("outputs/advanced", exist_ok=True)

# ── Load Data ─────────────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 4: ADVANCED ENSEMBLE MODELS")
print("=" * 60)

X_train      = np.load("outputs/processed_data/X_train_scaled.npy")
y_train      = np.load("outputs/processed_data/y_train.npy")
feature_names = pd.read_csv("outputs/processed_data/feature_names.csv"
                             ).squeeze().tolist()

print(f"X_train : {X_train.shape}")
print(f"y_train : {y_train.shape}")
print(f"Features: {len(feature_names)}")

CV      = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
RESULTS = {}

# ─────────────────────────────────────────────────────────────────────────────
# Helper: Cross-Validation ROC Evaluation
# ─────────────────────────────────────────────────────────────────────────────
def cv_evaluate(model, X, y, name, color="#3498db", line_color=None, cv=CV):
    """5-fold CV with ROC curve plot."""
    print(f"\n{'─'*50}")
    print(f"  Training: {name}")
    print(f"{'─'*50}")
    if line_color is None:
        line_color = color

    tprs, aucs = [], []
    mean_fpr   = np.linspace(0, 1, 100)

    fig, ax = plt.subplots(figsize=(7, 6))

    for fold, (tr_idx, val_idx) in enumerate(cv.split(X, y)):
        model.fit(X[tr_idx], y[tr_idx])
        y_prob       = model.predict_proba(X[val_idx])[:, 1]
        fpr, tpr, _  = roc_curve(y[val_idx], y_prob)
        auc_val      = roc_auc_score(y[val_idx], y_prob)
        aucs.append(auc_val)

        interp_tpr = np.interp(mean_fpr, fpr, tpr)
        interp_tpr[0] = 0.0
        tprs.append(interp_tpr)
        ax.plot(fpr, tpr, alpha=0.3, lw=1, color=line_color)

    mean_tpr     = np.mean(tprs, axis=0)
    mean_tpr[-1] = 1.0
    mean_auc = np.mean(aucs)
    std_auc  = np.std(aucs)

    ax.plot(mean_fpr, mean_tpr, color=line_color, lw=2.5,
            label=f"Mean ROC (AUC={mean_auc:.4f} ± {std_auc:.4f})")
    ax.fill_between(mean_fpr,
                    mean_tpr - np.std(tprs, axis=0),
                    mean_tpr + np.std(tprs, axis=0),
                    alpha=0.15, color=line_color)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC=0.50)")
    ax.set(title=f"ROC Curve — {name}",
           xlabel="False Positive Rate", ylabel="True Positive Rate")
    ax.legend(fontsize=9)
    plt.tight_layout()
    safe = name.lower().replace(" ", "_")
    plt.savefig(f"outputs/advanced/{safe}_roc.png", dpi=150)
    plt.close()
    print(f"  Saved: outputs/advanced/{safe}_roc.png")

    print(f"  AUC per fold : {[f'{a:.4f}' for a in aucs]}")
    print(f"  Mean AUC = {mean_auc:.4f}  |  Std = {std_auc:.4f}")

    return {"name": name, "aucs": aucs,
            "mean_auc": mean_auc, "std_auc": std_auc}


def plot_feature_importance(importances, feature_names, name, color, top_n=20):
    """Bar plot of top-N feature importances."""
    imp_s   = pd.Series(importances, index=feature_names
                        ).sort_values(ascending=False).head(top_n)
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.barplot(x=imp_s.values, y=imp_s.index, ax=ax,
                palette=f"{color}_r" if color else "Blues_r")
    ax.set_title(f"{name} — Top {top_n} Feature Importances", fontsize=12)
    ax.set_xlabel("Importance Score")
    plt.tight_layout()
    safe = name.lower().replace(" ", "_")
    plt.savefig(f"outputs/advanced/{safe}_feature_importance.png", dpi=150)
    plt.close()
    print(f"  Saved: outputs/advanced/{safe}_feature_importance.png")


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL 3: Random Forest
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("MODEL 3: RANDOM FOREST")
print("=" * 60)

rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    min_samples_split=50,
    min_samples_leaf=25,
    max_features="sqrt",
    class_weight="balanced",
    n_jobs=-1,
    random_state=42
)

RESULTS["Random Forest"] = cv_evaluate(
    rf, X_train, y_train, "Random Forest", color="Greens", line_color="#27ae60")

# Retrain on full training set for importances
print("  Retraining Random Forest on full training set...")
rf.fit(X_train, y_train)
joblib.dump(rf, "outputs/advanced/random_forest.pkl")
plot_feature_importance(rf.feature_importances_, feature_names,
                        "Random Forest", "Greens")

# N-estimators sensitivity
print("\n--- Random Forest: N-Estimators Sensitivity ---")
n_est_vals = [50, 100, 150, 200, 250, 300]
ne_aucs    = []
for ne in n_est_vals:
    rf_ne = RandomForestClassifier(n_estimators=ne, max_depth=10,
                                   min_samples_leaf=25, max_features="sqrt",
                                   class_weight="balanced", n_jobs=-1,
                                   random_state=42)
    scores = cross_val_score(rf_ne, X_train, y_train, cv=CV,
                             scoring="roc_auc", n_jobs=-1)
    ne_aucs.append(scores.mean())
    print(f"  n_estimators={ne:3d}  AUC={scores.mean():.4f}")

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(n_est_vals, ne_aucs, marker="o", color="green", linewidth=2)
ax.set(title="Random Forest: AUC vs N-Estimators",
       xlabel="N Estimators", ylabel="CV AUC-ROC")
plt.tight_layout()
plt.savefig("outputs/advanced/random_forest_n_estimators.png", dpi=150)
plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL 4: XGBoost
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("MODEL 4: XGBOOST")
print("=" * 60)

# Compute scale_pos_weight for class imbalance
neg = (y_train == 0).sum()
pos = (y_train == 1).sum()
spw = neg / pos
print(f"  scale_pos_weight = {spw:.4f} (neg/pos = {neg}/{pos})")

xgb_model = xgb.XGBClassifier(
    n_estimators=400,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=50,
    scale_pos_weight=spw,
    eval_metric="auc",
    tree_method="hist",      # faster training
    random_state=42,
    n_jobs=-1
)

RESULTS["XGBoost"] = cv_evaluate(
    xgb_model, X_train, y_train, "XGBoost", color="Reds", line_color="#e74c3c")

print("  Retraining XGBoost on full training set...")
xgb_model.fit(X_train, y_train)
joblib.dump(xgb_model, "outputs/advanced/xgboost.pkl")
plot_feature_importance(xgb_model.feature_importances_, feature_names,
                        "XGBoost", "Reds")

# Learning rate sensitivity
print("\n--- XGBoost: Learning Rate Sensitivity ---")
lrs     = [0.001, 0.01, 0.05, 0.1, 0.2, 0.3]
lr_aucs = []
for lr in lrs:
    xgb_lr = xgb.XGBClassifier(n_estimators=200, max_depth=4,
                                learning_rate=lr, subsample=0.8,
                                colsample_bytree=0.8, min_child_weight=50,
                                scale_pos_weight=spw,
                                tree_method="hist",
                                eval_metric="auc", random_state=42, n_jobs=-1)
    scores = cross_val_score(xgb_lr, X_train, y_train, cv=CV,
                             scoring="roc_auc", n_jobs=-1)
    lr_aucs.append(scores.mean())
    print(f"  lr={lr:.3f}  AUC={scores.mean():.4f}")

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(lrs, lr_aucs, marker="o", color="red", linewidth=2)
ax.set(title="XGBoost: AUC vs Learning Rate",
       xlabel="Learning Rate", ylabel="CV AUC-ROC",
       xscale="log")
plt.tight_layout()
plt.savefig("outputs/advanced/xgboost_lr_sensitivity.png", dpi=150)
plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL 5: LightGBM
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("MODEL 5: LIGHTGBM")
print("=" * 60)

lgb_model = lgb.LGBMClassifier(
    n_estimators=500,
    max_depth=5,
    learning_rate=0.05,
    num_leaves=31,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_samples=50,
    class_weight="balanced",
    metric="auc",
    random_state=42,
    n_jobs=-1,
    verbose=-1
)

RESULTS["LightGBM"] = cv_evaluate(
    lgb_model, X_train, y_train, "LightGBM", color="Purples", line_color="#8e44ad")

print("  Retraining LightGBM on full training set...")
lgb_model.fit(X_train, y_train)
joblib.dump(lgb_model, "outputs/advanced/lightgbm.pkl")
plot_feature_importance(lgb_model.feature_importances_, feature_names,
                        "LightGBM", "Purples")

# Num-leaves sensitivity
print("\n--- LightGBM: Num-Leaves Sensitivity ---")
leaf_vals  = [8, 16, 31, 64, 128, 256]
leaf_aucs  = []
for nl in leaf_vals:
    lgb_nl = lgb.LGBMClassifier(n_estimators=300, max_depth=-1,
                                 learning_rate=0.05, num_leaves=nl,
                                 subsample=0.8, colsample_bytree=0.8,
                                 min_child_samples=50,
                                 class_weight="balanced",
                                 random_state=42, n_jobs=-1, verbose=-1)
    scores = cross_val_score(lgb_nl, X_train, y_train, cv=CV,
                             scoring="roc_auc", n_jobs=-1)
    leaf_aucs.append(scores.mean())
    print(f"  num_leaves={nl:3d}  AUC={scores.mean():.4f}")

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(leaf_vals, leaf_aucs, marker="o", color="purple", linewidth=2)
ax.set(title="LightGBM: AUC vs Num Leaves",
       xlabel="Num Leaves", ylabel="CV AUC-ROC")
plt.tight_layout()
plt.savefig("outputs/advanced/lightgbm_num_leaves.png", dpi=150)
plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
# All-Model Comparison Chart
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("ALL MODEL COMPARISON")
print("=" * 60)

# Load baseline results
with open("outputs/baseline/baseline_results.json") as f:
    baseline_res = json.load(f)

all_results = {**baseline_res,
               **{k: {"mean_auc": v["mean_auc"], "std_auc": v["std_auc"]}
                  for k, v in RESULTS.items()}}

comp_df = pd.DataFrame([
    {"Model": k, "Mean AUC": v["mean_auc"], "Std AUC": v["std_auc"]}
    for k, v in all_results.items()
]).sort_values("Mean AUC", ascending=False)

print(comp_df.to_string(index=False))
comp_df.to_csv("outputs/advanced/all_model_comparison.csv", index=False)

palette = ["#2980b9", "#e67e22", "#27ae60", "#e74c3c", "#8e44ad"]
fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.barh(comp_df["Model"], comp_df["Mean AUC"],
               xerr=comp_df["Std AUC"],
               color=palette[:len(comp_df)],
               edgecolor="white", capsize=5)
ax.axvline(0.5, color="red", linestyle="--", linewidth=1.2, label="Random")
for bar, val in zip(bars, comp_df["Mean AUC"]):
    ax.text(val + 0.001, bar.get_y() + bar.get_height()/2,
            f"{val:.4f}", va="center", fontsize=9)
ax.set(title="All Models: Cross-Validated AUC-ROC Comparison",
       xlabel="Mean AUC-ROC (5-fold CV)")
ax.legend()
plt.tight_layout()
plt.savefig("outputs/advanced/all_model_comparison.png", dpi=150)
plt.close()
print("Saved: outputs/advanced/all_model_comparison.png")

# Save advanced results
with open("outputs/advanced/advanced_results.json", "w") as f:
    json.dump({k: {"mean_auc": v["mean_auc"], "std_auc": v["std_auc"]}
               for k, v in RESULTS.items()}, f, indent=2)

print("\n✓ ADVANCED MODELS COMPLETE")
