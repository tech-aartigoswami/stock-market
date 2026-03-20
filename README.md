# SILVERBEES Forecasting

Lightweight forecasting toolkit plus Streamlit dashboard for SILVERBEES daily data. Core logic lives in `app.py`; UI lives in `streamlit_app.py`.

## Project layout
- `app.py` — reusable data loading, feature engineering, and model training utilities (UI-free).
- `streamlit_app.py` — Streamlit UI that previews data, shows model metrics, and returns predictions for a user-entered date.
- `Cleaned_SILVERBEES_Data-1.csv` — input dataset (must stay in repo root).

## Setup
```bash
pip install streamlit scikit-learn pandas numpy
```

## How to run
```bash
streamlit run streamlit_app.py
```
The app retrains models on startup using the CSV, then lets you select a date and model (Linear Regression, Ridge, Decision Tree, Random Forest) to see:
- `open_pred`, `close_pred`
- Absolute % change in `no_of_trades` vs the latest known value
- Quick EDA (head, stats, correlations) and a test-set metrics table (R², MAE, RMSE)

## Current model snapshot (computed 2026-03-20)
Test split = last 20% of timeline; lower RMSE is better.

| target        | model             | R²       | MAE       | RMSE    |
|---------------|-------------------|----------|-----------|---------|
| open          | Linear Regression | -3.44    | 9.16      | 10.70   |
| open          | Ridge             | -5.36    | 11.88     | 12.81   |
| open          | Random Forest     | -7.71    | 14.01     | 14.99   |
| open          | Decision Tree     | -7.97    | 14.28     | 15.20   |
| close         | Linear Regression | -3.45    | 9.33      | 10.87   |
| close         | Ridge             | -5.31    | 11.99     | 12.94   |
| close         | Random Forest     | -7.50    | 14.04     | 15.02   |
| close         | Decision Tree     | -8.10    | 14.57     | 15.54   |
| no_of_trades  | Decision Tree     | -0.06    | 5266.0    | 6144.27 |
| no_of_trades  | Linear Regression | -0.69    | 6898.33   | 7755.53 |
| no_of_trades  | Random Forest     | -0.84    | 7084.60   | 8099.34 |
| no_of_trades  | Ridge             | -1.67    | 8515.05   | 9764.72 |

## Notes
- Features are purely calendar-based to allow future-date inference. Add lags/rolling stats or exogenous signals if you need higher accuracy.
- Models retrain on each app start; for faster startup, cache trained artifacts to disk.
