"""
Predictive Maintenance ML Pipeline
===================================
End-to-end pipeline: data generation -> preprocessing -> feature engineering
-> model training -> evaluation -> HTML report generation.

Usage:
    python main.py
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

# Ensure local modules are importable regardless of CWD
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from data.generate_data         import generate_sensor_data
from utils.feature_engineering   import FeatureEngineer  # type: ignore[reportMissingImports]
from models.trainer             import ModelTrainer
from reports.report_generator   import generate_html_report


def run_pipeline():
    print("\n" + "="*60)
    print("   PREDICTIVE MAINTENANCE — ML PIPELINE")
    print("="*60)

    # ── STEP 1: Generate / Load Data ─────────────────────────────────────────
    print("\n[1/5] Generating sensor data...")
    df = generate_sensor_data(n_samples=5000)
    print(f"      Samples    : {len(df):,}")
    print(f"      Features   : {[c for c in df.columns if c not in ['timestamp','machine_id','failure']]}")
    print(f"      Failure %  : {df['failure'].mean():.1%}")
    print(f"      Machines   : {sorted(df['machine_id'].unique())}")

    # ── STEP 2: Feature Engineering ──────────────────────────────────────────
    print("\n[2/5] Engineering features...")
    fe = FeatureEngineer(window_sizes=[5, 10, 20])
    X, y = fe.fit_transform(df)
    print(f"      Raw features    : {len([c for c in df.columns if c not in ['timestamp','machine_id','failure']])}")
    print(f"      Engineered feats: {X.shape[1]}")
    print(f"      Feature sample  : {X.columns[:5].tolist()} ...")

    # ── STEP 3: Train Models ──────────────────────────────────────────────────
    print("\n[3/5] Training models...")
    trainer = ModelTrainer(test_size=0.2, cv_folds=5)
    results = trainer.train_all(X, y)

    # ── STEP 4: Feature Importances ───────────────────────────────────────────
    print("\n[4/5] Computing feature importances...")
    fi = trainer.get_feature_importances(fe.feature_names_, top_n=20)
    if not fi.empty:
        print("      Top 10 features:")
        for _, row in fi.head(10).iterrows():
            bar = "█" * int(row['importance'] * 300)
            print(f"        {row['feature']:<35} {row['importance']:.4f}  {bar}")

    # ── STEP 5: Save model & generate report ─────────────────────────────────
    print("\n[5/5] Saving model and generating report...")
    os.makedirs(os.path.join(BASE_DIR, "models"),  exist_ok=True)
    os.makedirs(os.path.join(BASE_DIR, "reports"), exist_ok=True)

    trainer.save_best_model(os.path.join(BASE_DIR, "models", "best_model.pkl"))

    html = generate_html_report(
        results, fi, trainer.X_test, trainer.y_test, trainer.best_name_
    )
    report_path = os.path.join(BASE_DIR, "reports", "ml_report.html")
    with open(report_path, "w") as f:
        f.write(html)
    print(f"       Report saved → {report_path}")

    # ── Summary ───────────────────────────────────────────────────────────────
    best = results[trainer.best_name_]
    print("\n" + "="*60)
    print("   PIPELINE COMPLETE")
    print("="*60)
    print(f"   Best Model  : {trainer.best_name_}")
    print(f"   ROC-AUC     : {best['test_roc_auc']:.4f}")
    print(f"   F1 Score    : {best['f1_score']:.4f}")
    print(f"   Precision   : {best['precision']:.4f}")
    print(f"   Recall      : {best['recall']:.4f}")
    print(f"   Report      : reports/ml_report.html")
    print("="*60 + "\n")

    return results, fi, trainer


if __name__ == "__main__":
    run_pipeline()