"""Model training and evaluation with imbalance-aware weighting and experiment logging.

- Imbalance: positive-class sample weights derived from training statistics.
- Leakage prevention: all fitting happens on the training split (see run_pipeline.py).
- Experiment tracking: parameters/metrics appended to experiments/experiments.jsonl;
  this layer can be replaced by MLflow (log_params / log_metrics) in production.
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
EXP_DIR = ROOT / "experiments"


def sample_weights(y):
    """Positive-class weighting (neg/pos ratio) computed from the training split only."""
    y = np.asarray(y)
    pos = max(int(y.sum()), 1)
    neg = max(int(len(y) - pos), 1)
    return np.where(y == 1, neg / pos, 1.0)


def evaluate(model, X, y, threshold=0.5):
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y, proba)), 4),
        "pr_auc": round(float(average_precision_score(y, proba)), 4),
        "f1": round(float(f1_score(y, pred)), 4),
    }


def log_experiment(name, params, metrics):
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    record = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": name,
        "params": params,
        "metrics": metrics,
    }
    with open(EXP_DIR / "experiments.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def train_and_select(X_tr, y_tr, X_va, y_va):
    """Train candidate models and persist the best one by validation ROC-AUC."""
    candidates = {
        "logreg_baseline": (
            LogisticRegression(max_iter=1000, class_weight="balanced"),
            {"C": 1.0, "class_weight": "balanced"},
        ),
        "hist_gbm": (
            HistGradientBoostingClassifier(
                max_iter=200, learning_rate=0.1, random_state=42
            ),
            {"max_iter": 200, "learning_rate": 0.1},
        ),
    }
    w_tr = sample_weights(y_tr)
    best = {"name": None, "model": None, "metrics": None, "auc": -1.0}
    for name, (model, params) in candidates.items():
        if name == "hist_gbm":
            model.fit(X_tr, y_tr, sample_weight=w_tr)
        else:
            model.fit(X_tr, y_tr)
        metrics = evaluate(model, X_va, y_va)
        log_experiment(name, params, metrics)
        print(f"[train] {name}: {metrics}")
        if metrics["roc_auc"] > best["auc"]:
            best = {"name": name, "model": model, "metrics": metrics, "auc": metrics["roc_auc"]}
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best["model"], MODEL_DIR / "model.joblib")
    print(f"[train] Best model '{best['name']}' saved to models/model.joblib")
    return best["name"], best["model"], best["metrics"]
