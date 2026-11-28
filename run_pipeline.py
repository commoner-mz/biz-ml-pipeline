"""Pipeline entry point: data -> features -> training/evaluation -> drift monitoring.

Usage: python run_pipeline.py
"""
import joblib
import numpy as np

from src.data import build_dataset, split_and_save
from src.features import add_business_features, build_feature_pipeline, feature_columns
from src.monitor import drift_report
from src.train import MODEL_DIR, train_and_select


def main():
    # 1. Data processing: build, clean, stratified split
    df = build_dataset()
    train, valid = split_and_save(df)

    # 2. Feature engineering: derived features + scaling (fit on training split only)
    train = add_business_features(train)
    valid = add_business_features(valid)
    cols = feature_columns(train)
    scaler = build_feature_pipeline()
    X_tr = scaler.fit_transform(train[cols])
    X_va = scaler.transform(valid[cols])
    y_tr, y_va = train["label"].values, valid["label"].values

    # 3. Training and evaluation: select the best candidate and persist artifacts
    name, model, metrics = train_and_select(X_tr, y_tr, X_va, y_va)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, MODEL_DIR / "scaler.joblib")

    # 4. Drift monitoring check: inject a controlled distribution shift into the
    #    validation split to verify the detector behaves as expected
    drifted = valid.copy()
    rng = np.random.default_rng(0)
    drifted["f00"] = drifted["f00"] + rng.normal(1.5, 0.5, size=len(drifted))
    report = drift_report(train[cols], drifted[cols], cols[:4])
    print("[monitor] Drift report (first 4 features):")
    print(report.to_string(index=False))
    report_path = MODEL_DIR / "drift_report.csv"
    report.to_csv(report_path, index=False)
    print(f"[monitor] Drift report saved to {report_path.relative_to(MODEL_DIR.parent)}")


if __name__ == "__main__":
    main()
