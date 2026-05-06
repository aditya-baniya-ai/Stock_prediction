"""
Step 5: Hyperparameter Tuning with Optuna
==========================================
Kaggle Competition: Stock Market Signal - Predict Next-Day Returns
Authors: Aaditya Baniya, Prakriti Gautam

This script uses Optuna (Bayesian optimization) to tune the best
performing model (LightGBM) hyperparameters and also provides a
manual grid-search reference for XGBoost as backup.

Usage:
    python step5_hyperparameter_tuning.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
import os
import warnings
import joblib

import optuna
from optuna.samplers import TPESampler

import lightgbm as lgb
import xgboost  as xgb

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics         import roc_auc_score

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ── Output directory ──────────────────────────────────────────────────────────
os.makedirs("outputs/tuning", exist_ok=True)

# ── Load Data ─────────────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 5: HYPERPARAMETER TUNING")
print("=" * 60)

X_train = np.load("outputs/processed_data/X_train_scaled.npy")
y_train = np.load("outputs/processed_data/y_train.npy")

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

neg = (y_train == 0).sum()
pos = (y_train == 1).sum()
spw = neg / pos
print(f"Training samples: {len(y_train)}")
print(f"Class imbalance (neg/pos): {spw:.4f}")


# ═══════════════════════════════════════════════════════════════════════════════
# TUNING 1: LightGBM with Optuna
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("TUNING 1: LIGHTGBM — OPTUNA BAYESIAN OPTIMIZATION")
print("=" * 60)

N_TRIALS = 50   # increase for better results; reduce for speed

def lgb_objective(trial):
    """Optuna objective: maximize mean CV AUC."""
    params = {
        "n_estimators":      trial.suggest_int("n_estimators", 100, 800),
        "max_depth":         trial.suggest_int("max_depth", 3, 9),
        "num_leaves":        trial.suggest_int("num_leaves", 16, 256),
        "learning_rate":     trial.suggest_float("learning_rate", 0.005, 0.3,
                                                  log=True),
        "subsample":         trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 200),
        "reg_alpha":         trial.suggest_float("reg_alpha", 1e-8, 10.0,
                                                  log=True),
        "reg_lambda":        trial.suggest_float("reg_lambda", 1e-8, 10.0,
                                                  log=True),
        "class_weight":      "balanced",
        "metric":            "auc",
        "random_state":      42,
        "n_jobs":            -1,
        "verbose":           -1,
    }
    model  = lgb.LGBMClassifier(**params)
    scores = cross_val_score(model, X_train, y_train, cv=CV,
                             scoring="roc_auc", n_jobs=-1)
    return scores.mean()


print(f"Running {N_TRIALS} Optuna trials for LightGBM...")
lgb_study = optuna.create_study(direction="maximize",
                                sampler=TPESampler(seed=42))
lgb_study.optimize(lgb_objective, n_trials=N_TRIALS, show_progress_bar=True)

lgb_best_params = lgb_study.best_params
lgb_best_auc    = lgb_study.best_value

print(f"\nBest LightGBM AUC  : {lgb_best_auc:.4f}")
print(f"Best LightGBM params:\n{json.dumps(lgb_best_params, indent=2)}")

lgb_best_params.update({"class_weight": "balanced", "metric": "auc",
                         "random_state": 42, "n_jobs": -1, "verbose": -1})

with open("outputs/tuning/lgb_best_params.json", "w") as f:
    json.dump(lgb_best_params, f, indent=2)

# Optuna optimization history
trials_df = lgb_study.trials_dataframe()
trials_df.to_csv("outputs/tuning/lgb_trials.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Optimization history
best_so_far = trials_df["value"].cummax()
axes[0].plot(trials_df.index, trials_df["value"], alpha=0.4, color="#8e44ad",
             linewidth=1, label="Trial AUC")
axes[0].plot(trials_df.index, best_so_far, color="#8e44ad", linewidth=2.5,
             label="Best AUC so far")
axes[0].axhline(0.5, color="gray", linestyle="--", linewidth=1)
axes[0].set(title="LightGBM Optuna Optimization History",
            xlabel="Trial", ylabel="CV AUC-ROC")
axes[0].legend()

# Param importance
try:
    imp = optuna.importance.get_param_importances(lgb_study)
    axes[1].barh(list(imp.keys()), list(imp.values()), color="#8e44ad")
    axes[1].set(title="LightGBM Hyperparameter Importance",
                xlabel="Relative Importance")
except Exception:
    axes[1].text(0.5, 0.5, "Importance\nnot available",
                 ha="center", va="center")

plt.tight_layout()
plt.savefig("outputs/tuning/lgb_optuna_history.png", dpi=150)
plt.close()
print("Saved: outputs/tuning/lgb_optuna_history.png")


# ═══════════════════════════════════════════════════════════════════════════════
# TUNING 2: XGBoost with Optuna
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("TUNING 2: XGBOOST — OPTUNA BAYESIAN OPTIMIZATION")
print("=" * 60)

def xgb_objective(trial):
    params = {
        "n_estimators":    trial.suggest_int("n_estimators", 100, 600),
        "max_depth":       trial.suggest_int("max_depth", 3, 8),
        "learning_rate":   trial.suggest_float("learning_rate", 0.005, 0.3,
                                                log=True),
        "subsample":       trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree":trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight":trial.suggest_int("min_child_weight", 10, 200),
        "gamma":           trial.suggest_float("gamma", 1e-8, 5.0, log=True),
        "reg_alpha":       trial.suggest_float("reg_alpha", 1e-8, 10.0,
                                                log=True),
        "reg_lambda":      trial.suggest_float("reg_lambda", 1e-8, 10.0,
                                                log=True),
        "scale_pos_weight":spw,
        "eval_metric":     "auc",
        "tree_method":     "hist",
        "random_state":    42,
        "n_jobs":          -1,
    }
    model  = xgb.XGBClassifier(**params)
    scores = cross_val_score(model, X_train, y_train, cv=CV,
                             scoring="roc_auc", n_jobs=-1)
    return scores.mean()


print(f"Running {N_TRIALS} Optuna trials for XGBoost...")
xgb_study = optuna.create_study(direction="maximize",
                                sampler=TPESampler(seed=42))
xgb_study.optimize(xgb_objective, n_trials=N_TRIALS, show_progress_bar=True)

xgb_best_params = xgb_study.best_params
xgb_best_auc    = xgb_study.best_value

print(f"\nBest XGBoost AUC  : {xgb_best_auc:.4f}")
print(f"Best XGBoost params:\n{json.dumps(xgb_best_params, indent=2)}")

xgb_best_params.update({"scale_pos_weight": float(spw),
                         "eval_metric": "auc",
                         "tree_method": "hist",
                         "random_state": 42, "n_jobs": -1})
with open("outputs/tuning/xgb_best_params.json", "w") as f:
    json.dump(xgb_best_params, f, indent=2)

xgb_trials_df = xgb_study.trials_dataframe()
xgb_trials_df.to_csv("outputs/tuning/xgb_trials.csv", index=False)

fig, ax = plt.subplots(figsize=(8, 4))
best_xgb = xgb_trials_df["value"].cummax()
ax.plot(xgb_trials_df.index, xgb_trials_df["value"],
        alpha=0.4, color="#e74c3c", linewidth=1, label="Trial AUC")
ax.plot(xgb_trials_df.index, best_xgb, color="#e74c3c", linewidth=2.5,
        label="Best AUC so far")
ax.axhline(0.5, color="gray", linestyle="--", linewidth=1)
ax.set(title="XGBoost Optuna Optimization History",
       xlabel="Trial", ylabel="CV AUC-ROC")
ax.legend()
plt.tight_layout()
plt.savefig("outputs/tuning/xgb_optuna_history.png", dpi=150)
plt.close()
print("Saved: outputs/tuning/xgb_optuna_history.png")


# ═══════════════════════════════════════════════════════════════════════════════
# Train Final Tuned Models on Full Data
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("TRAINING TUNED MODELS ON FULL DATA")
print("=" * 60)

# Tuned LightGBM
lgb_tuned = lgb.LGBMClassifier(**lgb_best_params)
lgb_tuned.fit(X_train, y_train)
joblib.dump(lgb_tuned, "outputs/tuning/lgb_tuned.pkl")
print(f"Saved: outputs/tuning/lgb_tuned.pkl  (AUC={lgb_best_auc:.4f})")

# Tuned XGBoost
xgb_tuned = xgb.XGBClassifier(**xgb_best_params)
xgb_tuned.fit(X_train, y_train)
joblib.dump(xgb_tuned, "outputs/tuning/xgb_tuned.pkl")
print(f"Saved: outputs/tuning/xgb_tuned.pkl  (AUC={xgb_best_auc:.4f})")

# Summary
tuning_summary = {
    "lgb_best_auc":    lgb_best_auc,
    "lgb_best_params": lgb_best_params,
    "xgb_best_auc":    xgb_best_auc,
    "xgb_best_params": xgb_best_params,
}
with open("outputs/tuning/tuning_summary.json", "w") as f:
    json.dump(tuning_summary, f, indent=2)

print("\n" + "=" * 60)
print("TUNING SUMMARY")
print("=" * 60)
print(f"  LightGBM  (tuned) AUC : {lgb_best_auc:.4f}")
print(f"  XGBoost   (tuned) AUC : {xgb_best_auc:.4f}")
print("\n✓ HYPERPARAMETER TUNING COMPLETE")
