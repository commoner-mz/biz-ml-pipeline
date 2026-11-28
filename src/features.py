"""特征工程模块：业务衍生特征 + 标准化流水线。

对应岗位职责 1：特征变换封装为可复用的 Pipeline，
训练与线上推理共用同一套变换，避免训练- serving 不一致。
"""
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def add_business_features(df):
    """衍生特征示例：交叉项与对数变换（取绝对值保证 log1p 合法）。"""
    df = df.copy()
    df["f00_x_f01"] = df["f00"] * df["f01"]
    df["f02_log1p"] = np.log1p(np.abs(df["f02"]))
    return df


def build_feature_pipeline():
    """标准化流水线；调用方必须只在训练集上 fit。"""
    return Pipeline([("scaler", StandardScaler())])


def feature_columns(df):
    return [c for c in df.columns if c != "label"]
