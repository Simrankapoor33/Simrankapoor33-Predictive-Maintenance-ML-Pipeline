"""
Model Training & Evaluation for Predictive Maintenance
Trains and compares multiple ML classifiers with cross-validation.
"""

import numpy as np
import pandas as pd
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_val_score
)
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_recall_curve, average_precision_score, f1_score,
    roc_curve
)
from sklearn.calibration import CalibratedClassifierCV


# ── Model Registry ─────────────────────────────────────────────────────────────
MODELS = {
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=12, min_samples_leaf=5,
        class_weight='balanced', random_state=42, n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=150, max_depth=5, learning_rate=0.08,
        subsample=0.8, random_state=42
    ),
    "Extra Trees": ExtraTreesClassifier(
        n_estimators=200, max_depth=12, class_weight='balanced',
        random_state=42, n_jobs=-1
    ),
    "Logistic Regression": LogisticRegression(
        C=1.0, class_weight='balanced', max_iter=500, random_state=42
    ),
}


class ModelTrainer:
    """
    Trains, evaluates, and selects the best predictive maintenance model.
    """

    def __init__(self, test_size=0.2, cv_folds=5):
        self.test_size  = test_size
        self.cv_folds   = cv_folds
        self.results_   = {}
        self.best_model_= None
        self.best_name_ = None

    def train_all(self, X, y):
        """Train all registered models and evaluate them."""
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=42, stratify=y
        )

        print(f"\n{'='*60}")
        print("  PREDICTIVE MAINTENANCE — MODEL TRAINING")
        print(f"{'='*60}")
        print(f"  Training samples : {len(self.X_train):,}")
        print(f"  Test samples     : {len(self.X_test):,}")
        print(f"  Features         : {X.shape[1]}")
        print(f"  Failure rate     : {y.mean():.1%}")
        print(f"{'='*60}\n")

        skf = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=42)

        for name, model in MODELS.items():
            print(f"  ▶  Training {name}...")

            # Cross-validation
            cv_scores = cross_val_score(
                model, self.X_train, self.y_train,
                cv=skf, scoring='roc_auc', n_jobs=-1
            )

            # Fit on full training set
            model.fit(self.X_train, self.y_train)

            # Test set evaluation
            y_pred  = model.predict(self.X_test)
            y_proba = model.predict_proba(self.X_test)[:, 1]

            roc_auc = roc_auc_score(self.y_test, y_proba)
            avg_prec= average_precision_score(self.y_test, y_proba)
            f1      = f1_score(self.y_test, y_pred)
            cm      = confusion_matrix(self.y_test, y_pred)
            tn, fp, fn, tp = cm.ravel()

            self.results_[name] = {
                'model':        model,
                'cv_auc_mean':  cv_scores.mean(),
                'cv_auc_std':   cv_scores.std(),
                'test_roc_auc': roc_auc,
                'avg_precision':avg_prec,
                'f1_score':     f1,
                'y_pred':       y_pred,
                'y_proba':      y_proba,
                'confusion_matrix': cm,
                'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp,
                'precision':    tp / (tp + fp + 1e-6),
                'recall':       tp / (tp + fn + 1e-6),
                'specificity':  tn / (tn + fp + 1e-6),
            }

            print(f"     CV AUC:    {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
            print(f"     Test AUC:  {roc_auc:.4f}  |  F1: {f1:.4f}  |  Avg Prec: {avg_prec:.4f}")
            print(f"     TP={tp}  FP={fp}  FN={fn}  TN={tn}\n")

        self._select_best()
        return self.results_

    def _select_best(self):
        """Pick best model by test ROC-AUC."""
        best = max(self.results_, key=lambda n: self.results_[n]['test_roc_auc'])
        self.best_name_  = best
        self.best_model_ = self.results_[best]['model']

        print(f"\n{'='*60}")
        print(f"  🏆  BEST MODEL: {best}")
        print(f"      ROC-AUC : {self.results_[best]['test_roc_auc']:.4f}")
        print(f"      F1 Score: {self.results_[best]['f1_score']:.4f}")
        print(f"{'='*60}\n")

    def get_feature_importances(self, feature_names, top_n=20):
        """Return top feature importances for tree-based models."""
        model = self.best_model_
        if hasattr(model, 'feature_importances_'):
            imp = pd.Series(model.feature_importances_, index=feature_names)
            return imp.nlargest(top_n).reset_index().rename(
                columns={'index': 'feature', 0: 'importance'}
            )
        return pd.DataFrame()

    def save_best_model(self, path="models/best_model.pkl"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({
                'model':        self.best_model_,
                'name':         self.best_name_,
                'metrics':      {k: v for k, v in self.results_[self.best_name_].items()
                                 if k != 'model'},
            }, f)
        print(f"  ✅  Model saved → {path}")

    def load_model(self, path="models/best_model.pkl"):
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.best_model_ = data['model']
        self.best_name_  = data['name']
        return data