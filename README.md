# Retail Predictive Analytics Engine

An end-to-end ML engineering project that forecasts daily sales, predicts customer churn, and flags unusual transactions. Includes data validation, repeatable training, evaluation reports, a FastAPI service, a Streamlit dashboard, prediction persistence, and tests.

> **Data note:** The default dataset is synthetic and intended for development/demo use. Reported scores are not evidence of real retail performance. Replace the CSVs with appropriately governed real data and re-evaluate before operational use.

## Architecture

1. **Ingestion and quality:** six CSV tables (`orders`, `order_items`, `customers`, `products`, `stores`, `transactions`), schema checks, duplicates, missing cells, invalid dates, impossible quantities, price/discount checks.
2. **Feature engineering:** store-day sales and lag/rolling features; customer activity features calculated at a historical snapshot, with churn labels in the following 60-day window.
3. **Sales forecasting:** seasonal-naïve lag-7 baseline vs Random Forest candidate; chronological holdout; MAE, RMSE, WAPE.
4. **Churn:** class-weighted logistic-regression baseline vs class-weighted Random Forest; precision, recall, F1, ROC-AUC. Threshold is configurable at inference time.
5. **Anomalies:** Isolation Forest over transaction amount features; scores are review signals, not proof of fraud. Human review status is persisted.
6. **Serving and operations:** validated, versioned FastAPI endpoints; SQLite prediction event log; Streamlit UI; tests; JSON reports.

## Quick start (Windows PowerShell)

Install Python 3.11 or 3.12. From the project directory:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
Copy-Item .env.example .env
python -m retail_ml.train --generate-data
```

If PowerShell blocks activation, use Command Prompt with `.venv\Scripts\activate.bat`, or run `.venv\Scripts\python.exe -m pip install -r requirements.txt` and `.venv\Scripts\python.exe -m retail_ml.train --generate-data` directly.

## Run the API and dashboard

Open two terminals in the activated environment.

Terminal 1:

```powershell
uvicorn retail_ml.api:app --reload
```

Terminal 2:

```powershell
streamlit run app.py
```

Open `http://127.0.0.1:8501` for the dashboard and `http://127.0.0.1:8000/docs` for interactive API documentation. Health check: `http://127.0.0.1:8000/health`.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Service/model readiness |
| GET | `/v1/metadata` | API and model version metadata |
| POST | `/v1/forecast` | Forecast sales for a store, 1–28 days |
| POST | `/v1/churn/score` | Estimate churn probability from snapshot features |
| POST | `/v1/anomalies/score` | Flag an amount for review |
| POST | `/v1/anomalies/review` | Save human review status and note |
| GET | `/v1/predictions/recent?limit=50` | Read persisted recent prediction events |

Example requests:

```json
POST /v1/forecast
{"store_id":"S01","horizon_days":7}
```

```json
POST /v1/churn/score
{"recency_days":45,"orders_90d":2,"orders_365d":8,"customer_tenure_days":400,"avg_days_between_orders":30,"threshold":0.5}
```

```json
POST /v1/anomalies/score
{"transaction_id":"TX-1001","amount":25000}
```

All responses include a UTC prediction timestamp and model version. The demo stores events in `retail_predictions.db` (SQLite). This single-process persistence is suitable for a local demo, not high-availability production use.

## Use your own data

Replace the six CSVs in `data/` with files having the columns below, then run `python -m retail_ml.train` (without `--generate-data`). Keep identifiers consistent across files. `order_items` currently models one item row per order in generated demo data, but supports multiple item rows per order.

- `orders.csv`: `order_id, customer_id, store_id, order_date`
- `order_items.csv`: `order_id, product_id, quantity, unit_price, discount`
- `customers.csv`: `customer_id, signup_date`
- `products.csv`: `product_id, category, unit_cost`
- `stores.csv`: `store_id, region`
- `transactions.csv`: `transaction_id, order_id, amount, transaction_date`

Dates should be parseable. Quantities should be positive, discounts should be in `[0,1]`, and monetary values should be in the same currency. Check `reports/data_quality_report.json`. The current training path checks required schema and reports quality issues; review and clean bad records rather than assuming all issues are automatically repaired.

## Outputs

- `models/sales_forecast.joblib`, `models/churn.joblib`, `models/anomaly.joblib`
- `reports/data_quality_report.json`
- `reports/evaluation.json`
- `data/*.csv`

## Tests

```powershell
pytest -q
```

Tests cover data schema, feature/label shape, and API request validation. Run training before manually exercising model inference endpoints. Do not load model artifacts from untrusted sources; joblib/pickle artifacts can execute code during deserialization.

## Leakage, fairness, and monitoring notes

- Sales evaluation uses a chronological holdout. Lag and rolling features use past values only; forecast inference rolls predictions forward recursively.
- Churn features are computed through a historical snapshot, and the churn label is inactivity in the next 60 days. A stratified random split evaluates this one-snapshot classification task; for production, evaluate on later snapshot dates too.
- Anomaly detection is unsupervised. Review the flagged transaction against business context; an anomaly score is not a fraud verdict.
- Inspect metrics by store, region, customer tenure, and other lawful, relevant segments. Avoid using sensitive attributes for adverse decisions without a documented legal and fairness review.
- Monitor input schema, missingness, feature distributions, prediction freshness, API error rates, and delayed labels. Re-evaluate on recent labelled data and retrain when agreed drift/performance thresholds are crossed.

## Known limitations / production hardening

- Synthetic data has artificial distributions and injected high-amount transactions; model performance may not generalize.
- This starter reports data-quality issues but does not implement a complete automatic cleaning policy or SQL ingestion connector.
- SHAP is an optional dependency, not yet wired into the serving endpoints; the next enhancement should add persisted global/local explanations and segment fairness reports.
- SQLite and local joblib files are single-node demo choices. Production should use managed SQL/object storage, artifact registry, authentication, authorization, secrets management, rate limiting, CI, and monitored deployment.
- Churn threshold must be selected using business costs; accuracy alone is not reported as the decision metric.

## Suggested next steps

1. Replace synthetic data with a documented dataset and confirm business definitions.
2. Add repeated temporal backtesting and segment-level metrics.
3. Add SHAP explanations and an anomaly review queue UI.
4. Configure deployment secrets and a managed database; enable authentication before exposing the API publicly.
