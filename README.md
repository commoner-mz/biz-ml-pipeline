# biz-ml-pipeline

An end-to-end machine learning pipeline for business classification workloads, covering data processing, feature engineering, model training and evaluation, and production drift monitoring.

## Overview

biz-ml-pipeline provides a reproducible path from raw tabular data to a deployable model artifact:

1. **Data processing** — dataset construction, deduplication, stratified train/validation split.
2. **Feature engineering** — derived business features and a reusable scaling pipeline shared between training and serving.
3. **Training & evaluation** — multiple candidate models, imbalance-aware training, metric-based selection, artifact persistence.
4. **Monitoring** — Population Stability Index (PSI) drift detection over feature distributions.

## Key capabilities

| Concern | Approach |
| --- | --- |
| Class imbalance | Positive-class sample weighting derived from training-set statistics (no resampling) |
| Data leakage | Scaler fitted on the training split only; stratified split preserves the label distribution |
| Data drift | Per-feature PSI with severity levels (stable / moderate / significant) |
| Experiment tracking | Append-only JSONL records of parameters and metrics; drop-in replacement path to MLflow |
| Model candidates | Logistic regression baseline and histogram gradient boosting (interchangeable with XGBoost / LightGBM / PyTorch estimators) |

## Quickstart

```bash
pip install -r requirements.txt
python run_pipeline.py
```

Artifacts (git-ignored):

- `data/train.csv`, `data/valid.csv` — cleaned, stratified splits
- `models/model.joblib`, `models/scaler.joblib` — selected model and feature transformer
- `experiments/experiments.jsonl` — experiment records

## Project layout

```text
biz-ml-pipeline/
├── run_pipeline.py      # Pipeline entry point
├── src/
│   ├── data.py          # Dataset construction, cleaning, stratified split
│   ├── features.py      # Derived features + scaling pipeline
│   ├── train.py         # Training, evaluation, experiment logging, persistence
│   └── monitor.py       # PSI drift detection
├── requirements.txt
├── CHANGELOG.md
└── .gitignore
```

## Design notes

- **Imbalance handling.** The positive rate is measured on the training split; sample weights are set to the negative/positive ratio. The sampling distribution is left untouched so evaluation metrics remain comparable.
- **Leakage prevention.** All fitting (scaler, models) happens on the training split only; the validation split is transform-only.
- **Drift thresholds.** PSI < 0.1: stable; 0.1–0.25: moderate drift; > 0.25: significant drift — investigate upstream data or trigger retraining.
- **Experiment records.** Each training run appends one JSON line (timestamp, parameters, metrics). In production this layer can be replaced by MLflow (`log_params` / `log_metrics`) without changing training code.
- **Data source.** The bundled dataset builder produces a reproducible imbalanced binary-classification dataset so the pipeline runs without external dependencies. Replace `build_dataset` with a production data connector when integrating a real source.

## Roadmap

- Model serving (FastAPI / ONNX) with latency and throughput benchmarks
- Online performance-decay monitoring and A/B testing support
- Integration with external data sources and a feature store
