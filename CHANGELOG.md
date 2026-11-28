# Changelog

## v3

- Persist the drift report to `models/drift_report.csv` for downstream monitoring integration

## v2

- Standardized all documentation, source comments, and runtime output in English
- Clarified pipeline usage, design notes, and drift-monitoring semantics

## v1

- Initial end-to-end pipeline: data processing, feature engineering, training/evaluation, PSI drift monitoring
- Imbalance-aware training via sample weights; leakage-safe scaling
- Append-only JSONL experiment records
