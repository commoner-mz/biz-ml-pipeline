"""一键跑通：数据 -> 特征 -> 训练评估 -> 漂移监控演示。

用法：python run_pipeline.py
"""
import joblib
import numpy as np

from src.data import build_dataset, split_and_save
from src.features import add_business_features, build_feature_pipeline, feature_columns
from src.monitor import drift_report
from src.train import MODEL_DIR, train_and_select


def main():
    # 1. 数据处理：生成、清洗、分层划分
    df = build_dataset()
    train, valid = split_and_save(df)

    # 2. 特征工程：衍生特征 + 标准化（只在训练集 fit，防数据泄露）
    train = add_business_features(train)
    valid = add_business_features(valid)
    cols = feature_columns(train)
    scaler = build_feature_pipeline()
    X_tr = scaler.fit_transform(train[cols])
    X_va = scaler.transform(valid[cols])
    y_tr, y_va = train["label"].values, valid["label"].values

    # 3. 训练与评估：多候选模型择优保存
    name, model, metrics = train_and_select(X_tr, y_tr, X_va, y_va)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, MODEL_DIR / "scaler.joblib")

    # 4. 漂移监控演示：给验证集加扰动，模拟上线一段时间后的分布变化
    drifted = valid.copy()
    rng = np.random.default_rng(0)
    drifted["f00"] = drifted["f00"] + rng.normal(1.5, 0.5, size=len(drifted))
    report = drift_report(train[cols], drifted[cols], cols[:4])
    print("[monitor] 漂移检测（前 4 个特征）：")
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
