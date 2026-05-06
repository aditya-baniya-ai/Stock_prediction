"""
run_all.py — Master Pipeline Script
=====================================
Kaggle Competition: Stock Market Signal - Predict Next-Day Returns
Authors: Aaditya Baniya, Prakriti Gautam

This script runs all pipeline steps in order:
  Step 1 → EDA
  Step 2 → Preprocessing & Feature Engineering
  Step 3 → Baseline Models (Logistic Regression, Decision Tree)
  Step 4 → Advanced Models (Random Forest, XGBoost, LightGBM)
  Step 5 → Hyperparameter Tuning (Optuna)
  Step 6 → Ensemble Methods & Submission Generation
  Step 7 → Report Figures

Usage:
    python run_all.py

Requirements:
    pip install pandas numpy matplotlib seaborn scikit-learn xgboost lightgbm optuna joblib

Data files expected in ./data/:
    data/train.csv
    data/test.csv
    data/sample_submission.csv
"""

import subprocess
import sys
import time
import os

STEPS = [
    ("step1_eda.py",                    "EDA & Data Exploration"),
    ("step2_preprocessing.py",          "Preprocessing & Feature Engineering"),
    ("step3_baseline_models.py",        "Baseline Models"),
    ("step4_advanced_models.py",        "Advanced Models"),
    ("step5_hyperparameter_tuning.py",  "Hyperparameter Tuning"),
    ("step6_ensemble_submission.py",    "Ensemble & Submission"),
    ("step7_report_figures.py",         "Report Figures"),
]


def run_step(script, description, step_num):
    print("\n" + "█" * 65)
    print(f"  STEP {step_num}: {description.upper()}")
    print(f"  Script: {script}")
    print("█" * 65)
    start = time.time()
    result = subprocess.run([sys.executable, script], capture_output=False)
    elapsed = time.time() - start
    if result.returncode != 0:
        print(f"\n❌ STEP {step_num} FAILED — {script} exited with code {result.returncode}")
        sys.exit(result.returncode)
    print(f"\n✓ Step {step_num} complete in {elapsed:.1f}s")
    return elapsed


def check_data():
    """Verify required data files exist before running pipeline."""
    required = ["data/train.csv", "data/test.csv", "data/sample_submission.csv"]
    missing  = [f for f in required if not os.path.exists(f)]
    if missing:
        print("❌ Missing data files:")
        for m in missing:
            print(f"   {m}")
        print("\nPlease download the dataset from:")
        print("  https://kaggle.com/competitions/stock-market-signal-predict-next-day-returns")
        print("And place the files in the ./data/ directory.\n")
        sys.exit(1)
    print("✓ Data files found:")
    for f in required:
        size_mb = os.path.getsize(f) / 1_000_000
        print(f"  {f} ({size_mb:.1f} MB)")


def main():
    print("=" * 65)
    print("  STOCK MARKET SIGNAL — FULL ML PIPELINE")
    print("  Kaggle Competition: Predict Next-Day Returns")
    print("  Authors: Aaditya Baniya, Prakriti Gautam")
    print("=" * 65)

    check_data()
    os.makedirs("data", exist_ok=True)

    total_start  = time.time()
    step_times   = {}

    for i, (script, desc) in enumerate(STEPS, start=1):
        elapsed = run_step(script, desc, i)
        step_times[f"Step {i}: {desc}"] = f"{elapsed:.1f}s"

    total = time.time() - total_start

    print("\n" + "=" * 65)
    print("  PIPELINE COMPLETE")
    print("=" * 65)
    for step, t in step_times.items():
        print(f"  {step:45s} {t}")
    print(f"\n  Total elapsed: {total/60:.1f} minutes")
    print("\n  Key outputs:")
    print("    outputs/submission/submission.csv   ← Upload to Kaggle")
    print("    outputs/report_figures/             ← Figures for report")
    print("    outputs/ensemble/oof_analysis.png   ← OOF analysis")
    print("    outputs/advanced/all_model_comparison.png")


if __name__ == "__main__":
    main()
