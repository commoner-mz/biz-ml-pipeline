"""线上监控模块：PSI 数据漂移检测。

对应岗位职责 4：监控数据漂移与效果衰减。
PSI < 0.1 分布稳定；0.1 ~ 0.25 轻度漂移；> 0.25 显著漂移，应触发排查/重训。
"""
import numpy as np
import pandas as pd


def psi(expected, actual, bins=10):
    """计算单特征 PSI（Population Stability Index）。"""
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
    """逐特征输出 PSI 与漂移等级，按 PSI 降序排列。"""
    rows = []
    for c in feature_cols:
        score = psi(reference_df[c], current_df[c])
        level = "稳定" if score < 0.1 else ("轻度漂移" if score < 0.25 else "显著漂移")
        rows.append({"feature": c, "psi": round(score, 4), "level": level})
    return pd.DataFrame(rows).sort_values("psi", ascending=False)
