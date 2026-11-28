"""Production monitoring: PSI-based feature drift detection.

PSI < 0.1: stable; 0.1-0.25: moderate drift; > 0.25: significant drift
(investigate upstream data or trigger retraining).
"""
import numpy as np
import pandas as pd


def psi(expected, actual, bins=10):
    """Population Stability Index for a single feature."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    breakpoints = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(breakpoints) < 3:
        return 0.0
    e_hist, _ = np.histogram(expected, bins=breakpoints)
    a_hist, _ = np.histogram(actual, bins=breakpoints)
    e_pct = np.clip(e_hist / max(len(expected), 1), 1e-4, None)
    a_pct = np.clip(a_hist / max(len(actual), 1), 1e-4, None)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def drift_report(reference_df, current_df, feature_cols):
    """Per-feature PSI with severity level, sorted by PSI descending."""
    rows = []
    for c in feature_cols:
        score = psi(reference_df[c], current_df[c])
        level = "stable" if score < 0.1 else ("moderate" if score < 0.25 else "significant")
        rows.append({"feature": c, "psi": round(score, 4), "level": level})
    return pd.DataFrame(rows).sort_values("psi", ascending=False)
