"""Feature engineering: derived business features and a reusable scaling pipeline.

The same transformer is shared between training and serving to avoid
train/serving skew.
"""
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def add_business_features(df):
    """Derived features: interaction term and log transform (abs keeps log1p valid)."""
    df = df.copy()
    df["f00_x_f01"] = df["f00"] * df["f01"]
    df["f02_log1p"] = np.log1p(np.abs(df["f02"]))
    return df


def build_feature_pipeline():
    """Scaling pipeline; callers must fit on the training split only."""
    return Pipeline([("scaler", StandardScaler())])


def feature_columns(df):
    return [c for c in df.columns if c != "label"]
