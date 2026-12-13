@'
# FaultLens-ai

App Store Release-Regression & Bug Telemetry Platform built with **FastAPI**, **Scikit-learn**, **SQLite**, and a developer telemetry dashboard.

## Problem Statement
Following mobile app updates, critical functional regressions (login crashes, payment loops, UI freezes) are often buried inside hundreds of generic star ratings, delaying hotfixes. **FaultLens-ai** combines calibrated multi-class NLP classification with version-aware live review ingestion to isolate software bugs per release, explain token-level predictions, and trigger bug spike alerts.

## Planned Structure
- `ml/` — Data preparation (`prepare_data.py`) and calibrated baseline training (`train_baseline.py`)
- `artifacts/` — Saved evaluation metrics (`metrics_report.json`) and serialized model pipeline
- `app/` — FastAPI backend, iTunes RSS review ingestion, SQLite storage, and alert service
- `frontend/` — Telemetry dashboard UI with KPI strip, version spike chart, and explainability drawer
