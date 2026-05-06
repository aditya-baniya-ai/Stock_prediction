"""
Step 6: Ensemble Methods & Final Predictions
=============================================
Kaggle Competition: Stock Market Signal - Predict Next-Day Returns
Authors: Aaditya Baniya, Prakriti Gautam

This script:
  1. Creates an ensemble of tuned models (Soft Voting + Stacking)
  2. Evaluates the ensemble via cross-validation
  3. Generates final test predictions and submission CSV
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
import os
import warnings
import joblib

import lightgbm as lgb
import xgboost  as xgb

from sklearn.ensemble        import (RandomForestClassifier,
                                      VotingClassifier, StackingClassifier)
from sklearn.linear_model   import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics         import roc_auc_score, roc_curve

warnings.filterwarnings("ignore")

# ── Output directory ──────────────────────────────────────────────────────────
os.makedirs("outputs/ensemble", exist_ok=True)
os.makedirs("outputs/submission", exist_ok=True)

# ── Load Data ─────────────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 6: ENSEMBLE & FINAL PREDICTIONS")
print("=" * 60)

X_train = np.load("outputs/processed_data/X_train_scaled.npy")
X_test  = np.load("outputs/processed_data/X_test_scaled.npy")
y_train = np.load("outputs/processed_data/y_train.npy")

print(f"X_train : {X_train.shape}")
print(f"X_test  : {X_test.shape}")

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# ── Load Tuned Hyperparameters ────────────────────────────────────────────────
with open("outputs/tuning/lgb_best_params.json") as f:
    lgb_params = json.load(f)
with open("outputs/tuning/xgb_best_params.json") as f:
    xgb_params = json.load(f)

neg = (y_train == 0).sum()
pos = (y_train == 1).sum()
spw = neg / pos

# ── Instantiate Base Models ───────────────────────────────────────────────────
lgb_m = lgb.LGBMClassifier(**lgb_params)
xgb_m = xgb.XGBClassifier(**xgb_params)
rf_m  = RandomForestClassifier(n_estimators=300, max_depth=10,
                                min_samples_leaf=25, max_features="sqrt",
                                class_weight="balanced", n_jobs=-1,
                                random_state=42)


# ═══════════════════════════════════════════════════════════════════════════════
# ENSEMBLE 1: Soft Voting
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("ENSEMBLE 1: SOFT VOTING (LGB + XGB + RF)")
print("=" * 60)

voting_clf = VotingClassifier(
    estimators=[("lgb", lgb_m), ("xgb", xgb_m), ("rf", rf_m)],
    voting="soft",
    n_jobs=-1
)

scores_vote = cross_val_score(voting_clf, X_train, y_train, cv=CV,
                              scoring="roc_auc", n_jobs=-1)
auc_vote    = scores_vote.mean()
std_vote    = scores_vote.std()
print(f"Soft Voting AUC: {auc_vote:.4f} ± {std_vote:.4f}")
print(f"Per fold       : {[f'{s:.4f}' for s in scores_vote]}")

# ROC curve (manual CV)
tprs, aucs = [], []
mean_fpr   = np.linspace(0, 1, 100)
fig, ax    = plt.subplots(figsize=(7, 6))

for fold, (tr, val) in enumerate(CV.split(X_train, y_train)):
    voting_clf.fit(X_train[tr], y_train[tr])
    y_prob       = voting_clf.predict_proba(X_train[val])[:, 1]
    fpr, tpr, _  = roc_curve(y_train[val], y_prob)
    auc_val      = roc_auc_score(y_train[val], y_prob)
    aucs.append(auc_val)
    interp_tpr   = np.interp(mean_fpr, fpr, tpr); interp_tpr[0] = 0.0
    tprs.append(interp_tpr)
    ax.plot(fpr, tpr, alpha=0.3, lw=1, color="#16a085")

mean_tpr      = np.mean(tprs, axis=0); mean_tpr[-1] = 1.0
mean_auc      = np.mean(aucs)
ax.plot(mean_fpr, mean_tpr, color="#16a085", lw=2.5,
        label=f"Mean ROC (AUC={mean_auc:.4f} ± {np.std(aucs):.4f})")
ax.fill_between(mean_fpr, mean_tpr - np.std(tprs, axis=0),
                mean_tpr + np.std(tprs, axis=0),
                alpha=0.15, color="#16a085")
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC=0.50)")
ax.set(title="Soft Voting Ensemble — ROC Curve",
       xlabel="False Positive Rate", ylabel="True Positive Rate")
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig("outputs/ensemble/soft_voting_roc.png", dpi=150)
plt.close()
print("Saved: outputs/ensemble/soft_voting_roc.png")


# ═══════════════════════════════════════════════════════════════════════════════
# ENSEMBLE 2: Stacking
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("ENSEMBLE 2: STACKING (LGB + XGB → Logistic Regression)")
print("=" * 60)

stacking_clf = StackingClassifier(
    estimators=[("lgb", lgb.LGBMClassifier(**lgb_params)),
                ("xgb", xgb.XGBClassifier(**xgb_params))],
    final_estimator=LogisticRegression(C=1.0, max_iter=500, random_state=42),
    cv=5,
    stack_method="predict_proba",
    n_jobs=-1
)

scores_stack = cross_val_score(stacking_clf, X_train, y_train, cv=CV,
                               scoring="roc_auc", n_jobs=-1)
auc_stack    = scores_stack.mean()
std_stack    = scores_stack.std()
print(f"Stacking AUC : {auc_stack:.4f} ± {std_stack:.4f}")
print(f"Per fold     : {[f'{s:.4f}' for s in scores_stack]}")


# ═══════════════════════════════════════════════════════════════════════════════
# Comparison: All Methods
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("FULL MODEL COMPARISON")
print("=" * 60)

# Load previous results
with open("outputs/baseline/baseline_results.json") as f:
    bl = json.load(f)
with open("outputs/advanced/advanced_results.json") as f:
    adv = json.load(f)
with open("outputs/tuning/tuning_summary.json") as f:
    tun = json.load(f)

all_models = {
    **{k: v for k, v in bl.items()},
    **{k: v for k, v in adv.items()},
    "LightGBM (tuned)": {"mean_auc": tun["lgb_best_auc"], "std_auc": 0.0},
    "XGBoost (tuned)":  {"mean_auc": tun["xgb_best_auc"], "std_auc": 0.0},
    "Soft Voting":      {"mean_auc": auc_vote,   "std_auc": std_vote},
    "Stacking":         {"mean_auc": auc_stack,  "std_auc": std_stack},
}

comp_df = pd.DataFrame([
    {"Model": k, "Mean AUC": v["mean_auc"], "Std AUC": v["std_auc"]}
    for k, v in all_models.items()
]).sort_values("Mean AUC", ascending=True)   # ascending for horizontal bar

comp_df.to_csv("outputs/ensemble/final_comparison.csv", index=False)
print(comp_df.sort_values("Mean AUC", ascending=False).to_string(index=False))

colors = plt.cm.RdYlGn(
    np.linspace(0.2, 0.8, len(comp_df)))[::-1]

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.barh(comp_df["Model"], comp_df["Mean AUC"],
               xerr=comp_df["Std AUC"],
               color=colors, edgecolor="white", capsize=4)
ax.axvline(0.5, color="red", linestyle="--", linewidth=1.2, label="Random")
for bar, val in zip(bars, comp_df["Mean AUC"]):
    ax.text(val + 0.0003, bar.get_y() + bar.get_height()/2,
            f"{val:.4f}", va="center", fontsize=8.5)
ax.set(title="Complete Model Comparison — CV AUC-ROC",
       xlabel="Mean AUC-ROC (5-fold CV)")
ax.legend()
plt.tight_layout()
plt.savefig("outputs/ensemble/final_comparison.png", dpi=150)
plt.close()
print("Saved: outputs/ensemble/final_comparison.png")


# ═══════════════════════════════════════════════════════════════════════════════
# Best Model — Out-of-Fold (OOF) Predictions
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("GENERATING OUT-OF-FOLD PREDICTIONS (best model)")
print("=" * 60)

# Identify best model
best_name = comp_df.sort_values("Mean AUC", ascending=False).iloc[0]["Model"]
print(f"Best model: {best_name}")

# Use Soft Voting or Stacking based on AUC
best_clf = stacking_clf if auc_stack >= auc_vote else voting_clf

oof_preds  = np.zeros(len(y_train))
test_preds = np.zeros(len(X_test))

for fold, (tr, val) in enumerate(CV.split(X_train, y_train)):
    best_clf.fit(X_train[tr], y_train[tr])
    oof_preds[val]  = best_clf.predict_proba(X_train[val])[:, 1]
    test_preds      += best_clf.predict_proba(X_test)[:, 1] / CV.get_n_splits()
    oof_auc = roc_auc_score(y_train[val], oof_preds[val])
    print(f"  Fold {fold+1}: val AUC = {oof_auc:.4f}")

final_oof_auc = roc_auc_score(y_train, oof_preds)
print(f"\nFinal OOF AUC : {final_oof_auc:.4f}")

np.save("outputs/ensemble/oof_predictions.npy", oof_preds)
np.save("outputs/ensemble/test_predictions.npy", test_preds)


# ═══════════════════════════════════════════════════════════════════════════════
# OOF Analysis Plot
# ═══════════════════════════════════════════════════════════════════════════════
fpr, tpr, _ = roc_curve(y_train, oof_preds)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# ROC
axes[0].plot(fpr, tpr, color="#16a085", lw=2.5,
             label=f"OOF ROC (AUC={final_oof_auc:.4f})")
axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="Random")
axes[0].fill_between(fpr, tpr, alpha=0.15, color="#16a085")
axes[0].set(title="OOF ROC Curve (Best Ensemble)",
            xlabel="FPR", ylabel="TPR")
axes[0].legend()

# Prediction distribution by class
axes[1].hist(oof_preds[y_train == 0], bins=80, alpha=0.6,
             label="Down (0)", color="#e74c3c", density=True)
axes[1].hist(oof_preds[y_train == 1], bins=80, alpha=0.6,
             label="Up (1)", color="#2ecc71", density=True)
axes[1].set(title="OOF Prediction Distribution by Class",
            xlabel="Predicted Probability", ylabel="Density")
axes[1].legend()

plt.suptitle("Out-of-Fold Analysis — Best Ensemble", fontsize=13,
             fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/ensemble/oof_analysis.png", dpi=150)
plt.close()
print("Saved: outputs/ensemble/oof_analysis.png")


# ═══════════════════════════════════════════════════════════════════════════════
# Final Submission File
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("GENERATING SUBMISSION FILE")
print("=" * 60)

test_raw = pd.read_csv("data/test.csv")

# The submission format: row id + predicted probability
# Adjust column name based on sample_submission.csv
sample_sub = pd.read_csv("data/sample_submission.csv")
id_col     = sample_sub.columns[0]
prob_col   = sample_sub.columns[1]

submission = pd.DataFrame({
    id_col:  test_raw[id_col] if id_col in test_raw.columns else np.arange(len(test_preds)),
    prob_col: test_preds
})

submission.to_csv("outputs/submission/submission.csv", index=False)
print(f"Submission saved: outputs/submission/submission.csv")
print(f"Shape: {submission.shape}")
print(submission.head(10))
print(f"\nPrediction stats:")
print(f"  Min  : {test_preds.min():.4f}")
print(f"  Max  : {test_preds.max():.4f}")
print(f"  Mean : {test_preds.mean():.4f}")
print(f"  Std  : {test_preds.std():.4f}")

# Test prediction distribution
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(test_preds, bins=100, color="#3498db", edgecolor="white", alpha=0.8)
ax.set(title="Test Prediction Probability Distribution",
       xlabel="Predicted Probability (Up)", ylabel="Count")
ax.axvline(0.5, color="red", linestyle="--", linewidth=1.5,
           label="Decision Boundary (0.5)")
ax.legend()
plt.tight_layout()
plt.savefig("outputs/submission/test_prediction_distribution.png", dpi=150)
plt.close()
print("Saved: outputs/submission/test_prediction_distribution.png")

# Save ensemble summary
ensemble_summary = {
    "best_model":      best_name,
    "oof_auc":         float(final_oof_auc),
    "soft_voting_auc": float(auc_vote),
    "stacking_auc":    float(auc_stack),
    "submission_file": "outputs/submission/submission.csv",
}
with open("outputs/ensemble/ensemble_summary.json", "w") as f:
    json.dump(ensemble_summary, f, indent=2)

print("\n" + "=" * 60)
print("ENSEMBLE SUMMARY")
print("=" * 60)
print(json.dumps(ensemble_summary, indent=2))
print("\n✓ ENSEMBLE & SUBMISSION COMPLETE")
