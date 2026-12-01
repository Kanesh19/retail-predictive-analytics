"""FastAPI service for forecasts, churn scores, and anomaly review."""
from __future__ import annotations
import json, logging, sqlite3
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Literal
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from .config import MODEL_DIR, MODEL_VERSION

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("retail_ml.api")
app = FastAPI(title="Retail Predictive Analytics API", version=MODEL_VERSION, description="Retail sales forecasting, churn scoring, and anomaly triage.")
DB_PATH = Path("retail_predictions.db")

class ForecastRequest(BaseModel):
    store_id: str = Field(min_length=1, max_length=50)
    horizon_days: int = Field(default=7, ge=1, le=28)

class ChurnRequest(BaseModel):
    recency_days: int = Field(ge=0, le=5000)
    orders_90d: int = Field(ge=0, le=10000)
    orders_365d: int = Field(ge=0, le=50000)
    customer_tenure_days: int = Field(ge=0, le=20000)
    avg_days_between_orders: float = Field(ge=0, le=10000)
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)

class AnomalyRequest(BaseModel):
    transaction_id: str = Field(min_length=1, max_length=100)
    amount: float = Field(ge=0, le=1_000_000_000)

class ReviewRequest(BaseModel):
    transaction_id: str = Field(min_length=1, max_length=100)
    review_status: Literal["pending", "reviewed", "cleared", "escalated"]
    reviewer_note: str = Field(default="", max_length=1000)


def _load(name):
    path = MODEL_DIR / f"{name}.joblib"
    if not path.exists():
        raise HTTPException(status_code=503, detail=f"Model '{name}' is not trained. Run `python -m retail_ml.train --generate-data` first.")
    return joblib.load(path)


def _persist(kind: str, payload: dict):
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS prediction_events (id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, created_at TEXT NOT NULL, model_version TEXT NOT NULL, payload_json TEXT NOT NULL)")
        conn.execute("INSERT INTO prediction_events(kind, created_at, model_version, payload_json) VALUES (?, ?, ?, ?)", (kind, datetime.now(timezone.utc).isoformat(), MODEL_VERSION, json.dumps(payload, default=str)))

@app.get("/health")
def health():
    available = {n: (MODEL_DIR / f"{n}.joblib").exists() for n in ("sales_forecast", "churn", "anomaly")}
    return {"status": "ok" if all(available.values()) else "models_not_ready", "api_version": MODEL_VERSION, "models": available, "timestamp": datetime.now(timezone.utc).isoformat()}

@app.get("/v1/metadata")
def metadata():
    return {"api_version": MODEL_VERSION, "model_version": MODEL_VERSION, "timestamp": datetime.now(timezone.utc).isoformat()}

@app.post("/v1/forecast")
def sales_forecast(req: ForecastRequest):
    bundle = _load("sales_forecast")
    hist = pd.DataFrame(bundle["sales_history"])
    hist["order_date"] = pd.to_datetime(hist.order_date)
    store = hist[hist.store_id == req.store_id].sort_values("order_date")
    if store.empty:
        raise HTTPException(status_code=404, detail=f"Unknown store_id '{req.store_id}'.")
    series = store.set_index("order_date").sales.astype(float).to_dict()
    last_date = max(series)
    output = []
    for offset in range(1, req.horizon_days + 1):
        d = last_date + pd.Timedelta(days=offset)
        def lag(n): return float(series.get(d - pd.Timedelta(days=n), 0.0))
        past = [float(v) for k, v in series.items() if k < d]
        row = {"store_id": req.store_id, "dow": d.dayofweek, "month": d.month, "day_of_year": d.dayofyear, "is_weekend": int(d.dayofweek >= 5),
               "lag_1": lag(1), "lag_7": lag(7), "lag_14": lag(14), "lag_28": lag(28),
               "rolling_mean_7": float(np.mean([lag(i) for i in range(1, 8)])),
               "rolling_mean_28": float(np.mean([lag(i) for i in range(1, 29)]))}
        value = max(0.0, float(bundle["pipeline"].predict(pd.DataFrame([row]))[0]))
        series[d] = value
        output.append({"date": str(d.date()), "predicted_sales": round(value, 2)})
    result = {"store_id": req.store_id, "forecast": output, "model_version": bundle["version"], "prediction_timestamp": datetime.now(timezone.utc).isoformat(), "note": "Forecasts are estimates; unexpected promotions, stock-outs, holidays, and data shifts can reduce accuracy."}
    _persist("sales_forecast", result)
    return result

@app.post("/v1/churn/score")
def churn_score(req: ChurnRequest):
    bundle = _load("churn")
    row = {k: getattr(req, k) for k in bundle["features"]}
    probability = float(bundle["pipeline"].predict_proba(pd.DataFrame([row]))[0, 1])
    result = {"churn_probability": round(probability, 6), "threshold": req.threshold, "predicted_churn": probability >= req.threshold,
              "model_version": bundle["version"], "prediction_timestamp": datetime.now(timezone.utc).isoformat(),
              "note": "Use a threshold calibrated to retention costs and validate subgroup performance before operational decisions."}
    _persist("churn", result)
    return result

@app.post("/v1/anomalies/score")
def anomaly_score(req: AnomalyRequest):
    bundle = _load("anomaly")
    frame = pd.DataFrame([{"amount": req.amount, "log_amount": float(np.log1p(req.amount))}])
    model = bundle["pipeline"]
    decision = int(model.predict(frame)[0])
    score = float(-model.decision_function(frame)[0])
    result = {"transaction_id": req.transaction_id, "amount": req.amount, "flagged_for_review": decision == -1,
              "anomaly_score": round(score, 6), "review_status": "pending" if decision == -1 else "not_flagged",
              "model_version": bundle["version"], "prediction_timestamp": datetime.now(timezone.utc).isoformat(),
              "warning": "An anomaly score indicates unusualness, not proof of fraud."}
    _persist("anomaly", result)
    return result

@app.post("/v1/anomalies/review")
def update_review(req: ReviewRequest):
    payload = {"transaction_id": req.transaction_id, "review_status": req.review_status, "reviewer_note": req.reviewer_note,
               "prediction_timestamp": datetime.now(timezone.utc).isoformat(), "model_version": MODEL_VERSION}
    _persist("anomaly_review", payload)
    return {"saved": True, **payload}

@app.get("/v1/predictions/recent")
def recent_predictions(limit: int = 50):
    if limit < 1 or limit > 500:
        raise HTTPException(status_code=422, detail="limit must be between 1 and 500")
    if not DB_PATH.exists(): return {"items": []}
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute("SELECT kind, created_at, model_version, payload_json FROM prediction_events ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return {"items": [{"kind": r[0], "created_at": r[1], "model_version": r[2], "payload": json.loads(r[3])} for r in rows]}
