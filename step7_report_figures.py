"""
Step 7: Results Visualization & Report Figures
===============================================
Kaggle Competition: Stock Market Signal - Predict Next-Day Returns
Authors: Aaditya Baniya, Prakriti Gautam

This script generates all final publication-quality figures for the
technical report, including:
  - Full model comparison table
  - Combined ROC curves for all models
  - Learning curves for best models
  - Calibration curves
  - Feature importance aggregation across models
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

import lightgbm as lgb
import xgboost  as xgb

from sklearn.ensemble         import RandomForestClassifier
from sklearn.linear_model    import LogisticRegression
from sklearn.model_selection import (StratifiedKFold, learning_curve,
                                      cross_val_score)
from sklearn.metrics          import (roc_curve, roc_auc_score,
                                       brier_score_loss)
from sklearn.calibration      import calibration_curve

warnings.filterwarnings("ignore")

# ── Output directory ──────────────────────────────────────────────────────────
os.makedirs("outputs/report_figures", exist_ok=True)

# ── Load Data ─────────────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 7: REPORT FIGURES")
print("=" * 60)

X_train = np.load("outputs/processed_data/X_train_scaled.npy")
X_std   = np.load("outputs/processed_data/X_train_std.npy")
y_train = np.load("outputs/processed_data/y_train.npy")
feature_names = pd.read_csv("outputs/processed_data/feature_names.csv"
                             ).squeeze().tolist()

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

neg = (y_train == 0).sum(); pos = (y_train == 1).sum(); spw = neg / pos

with open("outputs/tuning/lgb_best_params.json") as f:
    lgb_params = json.load(f)
with open("outputs/tuning/xgb_best_params.json") as f:
    xgb_params = json.load(f)


# ── Define all models for combined plot ───────────────────────────────────────
MODELS = {
    "Logistic Regression": (LogisticRegression(C=0.1, max_iter=1000,
                             class_weight="balanced", random_state=42),
                            X_std,  "#2980b9"),
    "Decision Tree":       (joblib.load("outputs/baseline/decision_tree.pkl"),
                            X_train,"#e67e22"),
    "Random Forest":       (RandomForestClassifier(n_estimators=300,
                             max_depth=10, min_samples_leaf=25,
                             max_features="sqrt", class_weight="balanced",
                             n_jobs=-1, random_state=42),
                            X_train,"#27ae60"),
    "XGBoost (tuned)":     (xgb.XGBClassifier(**xgb_params),
                            X_train,"#e74c3c"),
    "LightGBM (tuned)":    (lgb.LGBMClassifier(**lgb_params),
                            X_train,"#8e44ad"),
}


# ── FIGURE 1: Combined ROC Curves ────────────────────────────────────────────
print("\n--- Figure 1: Combined ROC Curves ---")

fig, ax = plt.subplots(figsize=(8, 7))
summary_rows = []

for name, (model, X, color) in MODELS.items():
    aucs = []
    tprs = []
    mean_fpr = np.linspace(0, 1, 100)

    for tr, val in CV.split(X, y_train):
        model.fit(X[tr], y_train[tr])
        y_prob      = model.predict_proba(X[val])[:, 1]
        fpr, tpr, _ = roc_curve(y_train[val], y_prob)
        auc_val     = roc_auc_score(y_train[val], y_prob)
        aucs.append(auc_val)
        interp_tpr = np.interp(mean_fpr, fpr, tpr); interp_tpr[0] = 0.0
        tprs.append(interp_tpr)

    mean_tpr      = np.mean(tprs, axis=0); mean_tpr[-1] = 1.0
    mean_auc      = np.mean(aucs)
    std_auc       = np.std(aucs)

    ax.plot(mean_fpr, mean_tpr, color=color, lw=2.2,
            label=f"{name} (AUC={mean_auc:.4f} ± {std_auc:.4f})")
    summary_rows.append({"Model": name, "Mean AUC": mean_auc,
                          "Std AUC": std_auc})

ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Random (AUC=0.50)")
ax.set(title="ROC Curves — All Models (5-fold CV)",
       xlabel="False Positive Rate", ylabel="True Positive Rate",
       xlim=[-0.02, 1.02], ylim=[-0.02, 1.05])
ax.legend(fontsize=9, loc="lower right")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/report_figures/fig1_combined_roc.png", dpi=200)
plt.close()
print("Saved: outputs/report_figures/fig1_combined_roc.png")

# ── FIGURE 2: Model Comparison Bar Chart ─────────────────────────────────────
print("--- Figure 2: Model Comparison Bar Chart ---")

# Include ensemble results
with open("outputs/ensemble/ensemble_summary.json") as f:
    ens = json.load(f)

summary_rows.append({"Model": "Soft Voting",
                     "Mean AUC": ens["soft_voting_auc"], "Std AUC": 0.0})
summary_rows.append({"Model": "Stacking",
                     "Mean AUC": ens["stacking_auc"],    "Std AUC": 0.0})

comp_df = pd.DataFrame(summary_rows).sort_values("Mean AUC", ascending=False)
comp_df.to_csv("outputs/report_figures/model_comparison_table.csv", index=False)

print("\nFinal Model Comparison Table:")
print(comp_df.to_string(index=False))

palette = sns.color_palette("RdYlGn", len(comp_df))[::-1]
fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(comp_df["Model"], comp_df["Mean AUC"],
              yerr=comp_df["Std AUC"],
              color=palette, edgecolor="white", capsize=5)
ax.axhline(0.5, color="red", linestyle="--", linewidth=1.2,
           label="Random Baseline")
for bar, val in zip(bars, comp_df["Mean AUC"]):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
            f"{val:.4f}", ha="center", va="bottom", fontsize=8.5,
            fontweight="bold")
ax.set(title="Model Comparison — Cross-Validated AUC-ROC",
       ylabel="Mean AUC-ROC (5-fold CV)", ylim=[0.49, comp_df["Mean AUC"].max()+0.015])
ax.set_xticks(range(len(comp_df["Model"])))
ax.set_xticklabels(comp_df["Model"], rotation=20, ha="right", fontsize=9)
ax.legend()
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/report_figures/fig2_model_comparison.png", dpi=200)
plt.close()
print("Saved: outputs/report_figures/fig2_model_comparison.png")

# ── FIGURE 3: Learning Curves (Best Model = LightGBM tuned) ──────────────────
print("--- Figure 3: Learning Curves ---")

best_model = lgb.LGBMClassifier(**lgb_params)
train_sizes, train_scores, val_scores = learning_curve(
    best_model, X_train, y_train,
    cv=CV,
    scoring="roc_auc",
    train_sizes=np.linspace(0.1, 1.0, 10),
    n_jobs=-1,
    shuffle=True,
    random_state=42
)

train_mean = train_scores.mean(axis=1)
train_std  = train_scores.std(axis=1)
val_mean   = val_scores.mean(axis=1)
val_std    = val_scores.std(axis=1)

fig, ax = plt.subplots(figsize=(8, 5))
ax.fill_between(train_sizes, train_mean - train_std,
                train_mean + train_std, alpha=0.15, color="#8e44ad")
ax.fill_between(train_sizes, val_mean - val_std,
                val_mean + val_std, alpha=0.15, color="#16a085")
ax.plot(train_sizes, train_mean, "o-", color="#8e44ad", lw=2,
        label="Training AUC")
ax.plot(train_sizes, val_mean,   "s-", color="#16a085", lw=2,
        label="Validation AUC")
ax.axhline(0.5, color="gray", linestyle="--", linewidth=1)
ax.set(title="Learning Curve — LightGBM (Tuned)",
       xlabel="Training Set Size", ylabel="AUC-ROC")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/report_figures/fig3_learning_curve.png", dpi=200)
plt.close()
print("Saved: outputs/report_figures/fig3_learning_curve.png")

# ── FIGURE 4: Feature Importance Comparison ──────────────────────────────────
print("--- Figure 4: Feature Importance Comparison ---")

# Retrain LGB & XGB for importances
lgb_m = lgb.LGBMClassifier(**lgb_params)
lgb_m.fit(X_train, y_train)
xgb_m = xgb.XGBClassifier(**xgb_params)
xgb_m.fit(X_train, y_train)
rf_m  = RandomForestClassifier(n_estimators=300, max_depth=10,
                               min_samples_leaf=25, max_features="sqrt",
                               class_weight="balanced", n_jobs=-1,
                               random_state=42)
rf_m.fit(X_train, y_train)

top_n = 20
lgb_imp = pd.Series(lgb_m.feature_importances_, index=feature_names)
xgb_imp = pd.Series(xgb_m.feature_importances_, index=feature_names)
rf_imp  = pd.Series(rf_m.feature_importances_,  index=feature_names)

# Normalize each to 0-1
lgb_imp_n = lgb_imp / lgb_imp.sum()
xgb_imp_n = xgb_imp / xgb_imp.sum()
rf_imp_n  = rf_imp  / rf_imp.sum()

# Average rank
avg_imp = (lgb_imp_n + xgb_imp_n + rf_imp_n) / 3
top_feats = avg_imp.sort_values(ascending=False).head(top_n)

imp_df = pd.DataFrame({
    "LightGBM": lgb_imp_n[top_feats.index],
    "XGBoost":  xgb_imp_n[top_feats.index],
    "Random Forest": rf_imp_n[top_feats.index],
}).sort_values("LightGBM", ascending=True)

fig, ax = plt.subplots(figsize=(10, 8))
imp_df.plot(kind="barh", ax=ax, color=["#8e44ad", "#e74c3c", "#27ae60"],
            edgecolor="white", alpha=0.85)
ax.set(title=f"Top {top_n} Features — Normalized Importance Across Models",
       xlabel="Normalized Importance")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig("outputs/report_figures/fig4_feature_importance.png", dpi=200)
plt.close()
print("Saved: outputs/report_figures/fig4_feature_importance.png")

# ── FIGURE 5: Calibration Curves ─────────────────────────────────────────────
print("--- Figure 5: Calibration Curves ---")

# Use last fold for calibration (avoid refitting all)
*_, (tr, val) = CV.split(X_train, y_train)

fig, ax = plt.subplots(figsize=(7, 6))
ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect Calibration")

cal_models = {
    "LightGBM (tuned)": (lgb_m, X_train),
    "XGBoost (tuned)":  (xgb_m, X_train),
    "Random Forest":    (rf_m,  X_train),
}
for name, (model, X) in cal_models.items():
    color = {"LightGBM (tuned)": "#8e44ad",
             "XGBoost (tuned)":  "#e74c3c",
             "Random Forest":    "#27ae60"}[name]
    prob_pos = model.predict_proba(X[val])[:, 1]
    fraction_of_pos, mean_predicted = calibration_curve(
        y_train[val], prob_pos, n_bins=15)
    brier = brier_score_loss(y_train[val], prob_pos)
    ax.plot(mean_predicted, fraction_of_pos, marker="o", lw=2, color=color,
            label=f"{name} (Brier={brier:.4f})")

ax.set(title="Calibration Curves (Fold 5 Validation)",
       xlabel="Mean Predicted Probability",
       ylabel="Fraction of Positives")
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/report_figures/fig5_calibration.png", dpi=200)
plt.close()
print("Saved: outputs/report_figures/fig5_calibration.png")

# ── FIGURE 6: Prediction Probability Distributions ───────────────────────────
print("--- Figure 6: Prediction Distributions ---")

lgb_probs = lgb_m.predict_proba(X_train)[:, 1]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# By class
axes[0].hist(lgb_probs[y_train == 0], bins=80, alpha=0.6,
             label="Down (0)", color="#e74c3c", density=True)
axes[0].hist(lgb_probs[y_train == 1], bins=80, alpha=0.6,
             label="Up (1)", color="#2ecc71", density=True)
axes[0].set(title="LightGBM Predicted Probabilities by Class",
            xlabel="P(Up)", ylabel="Density")
axes[0].legend()

# Overall distribution
axes[1].hist(lgb_probs, bins=100, color="#3498db", edgecolor="white",
             alpha=0.8)
axes[1].axvline(0.5, color="red", linestyle="--", linewidth=1.5,
                label="Threshold=0.5")
axes[1].set(title="Overall Prediction Distribution (LightGBM tuned)",
            xlabel="P(Up)", ylabel="Count")
axes[1].legend()

plt.tight_layout()
plt.savefig("outputs/report_figures/fig6_prediction_distributions.png", dpi=200)
plt.close()
print("Saved: outputs/report_figures/fig6_prediction_distributions.png")

# ── Save Final Results Table ──────────────────────────────────────────────────
print("\n--- Final Results Summary ---")
print(comp_df.to_string(index=False))

with open("outputs/report_figures/final_results.json", "w") as f:
    json.dump(comp_df.to_dict(orient="records"), f, indent=2)

print("\n✓ ALL REPORT FIGURES GENERATED")
print("  Saved to: outputs/report_figures/")
