"""Model training and evaluation utilities."""
from __future__ import annotations
import json
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from .config import MODEL_DIR, MODEL_VERSION, RANDOM_SEED, REPORT_DIR
from .features import daily_sales, churn_dataset

FORECAST_FEATURES = ["store_id", "dow", "month", "day_of_year", "is_weekend", "lag_1", "lag_7", "lag_14", "lag_28", "rolling_mean_7", "rolling_mean_28"]


def wape(y_true, y_pred):
    denom = np.abs(np.asarray(y_true)).sum()
    return float(np.abs(np.asarray(y_true) - np.asarray(y_pred)).sum() / denom) if denom else None


def train_all(tables: dict[str, pd.DataFrame]) -> dict:
    MODEL_DIR.mkdir(parents=True, exist_ok=True); REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report = {"model_version": MODEL_VERSION, "data_note": "Metrics are from generated/demo data unless replaced with real input files."}

    # Forecast: chronological holdout, no random split. Seasonal-naive baseline is lag_7.
    sales = daily_sales(tables)
    split_date = sales.order_date.quantile(0.80)
    train = sales[sales.order_date <= split_date]
    test = sales[sales.order_date > split_date]
    if len(train) < 100 or len(test) < 10:
        raise ValueError("Not enough sales history for chronological training and evaluation.")
    pre = ColumnTransformer([("store", OneHotEncoder(handle_unknown="ignore"), ["store_id"]),
                             ("num", Pipeline([("impute", SimpleImputer(strategy="median"))]), [c for c in FORECAST_FEATURES if c != "store_id"])])
    forecast = Pipeline([("prep", pre), ("model", RandomForestRegressor(n_estimators=180, min_samples_leaf=2, random_state=RANDOM_SEED, n_jobs=-1))])
    forecast.fit(train[FORECAST_FEATURES], train.sales)
    pred = np.maximum(0, forecast.predict(test[FORECAST_FEATURES]))
    baseline = test.lag_7.to_numpy()
    report["sales_forecast"] = {
        "algorithm": "RandomForestRegressor with one-hot store encoding",
        "baseline": {"name": "seasonal-naive (sales 7 days earlier)", "MAE": round(float(mean_absolute_error(test.sales, baseline)), 4), "RMSE": round(float(np.sqrt(mean_squared_error(test.sales, baseline))), 4), "WAPE": round(wape(test.sales, baseline), 4)},
        "candidate": {"MAE": round(float(mean_absolute_error(test.sales, pred)), 4), "RMSE": round(float(np.sqrt(mean_squared_error(test.sales, pred))), 4), "WAPE": round(wape(test.sales, pred), 4)},
        "train_rows": int(len(train)), "test_rows": int(len(test)), "split_date": str(pd.Timestamp(split_date).date()),
        "limitations": "Sparse store-day sales and synthetic data may not represent real promotions, stock-outs, holidays, or price changes."
    }
    try:
        names = forecast.named_steps["prep"].get_feature_names_out()
        importances = forecast.named_steps["model"].feature_importances_
        report["sales_forecast"]["global_feature_importance"] = sorted([{"feature": str(n), "importance": float(v)} for n, v in zip(names, importances)], key=lambda z: z["importance"], reverse=True)[:20]
    except Exception as exc:
        report["sales_forecast"]["global_feature_importance_note"] = f"Could not extract feature importances: {exc}"
    joblib.dump({"pipeline": forecast, "features": FORECAST_FEATURES, "version": MODEL_VERSION, "trained_at": pd.Timestamp.now(tz="UTC").isoformat(), "last_date": str(sales.order_date.max().date()), "sales_history": sales[["order_date", "store_id", "sales"]].to_dict("records")}, MODEL_DIR / "sales_forecast.joblib")

    # Churn: snapshot features end before the future label window.
    Xc, yc = churn_dataset(tables)
    cut = max(1, int(len(Xc) * .8))
    # Churn rows are not temporal by customer ID, so use a deterministic held-out split for evaluation.
    from sklearn.model_selection import train_test_split
    Xtr, Xte, ytr, yte = train_test_split(Xc, yc, test_size=.2, random_state=RANDOM_SEED, stratify=yc)
    baseline_model = Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED))])
    churn = Pipeline([("scale", StandardScaler()), ("model", RandomForestClassifier(n_estimators=220, min_samples_leaf=3, class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1))])
    baseline_model.fit(Xtr, ytr); churn.fit(Xtr, ytr)
    def class_metrics(model):
        pp = model.predict_proba(Xte)[:, 1]; yy = (pp >= .5).astype(int)
        return {"precision": round(float(precision_score(yte, yy, zero_division=0)), 4), "recall": round(float(recall_score(yte, yy, zero_division=0)), 4), "F1": round(float(f1_score(yte, yy, zero_division=0)), 4), "ROC_AUC": round(float(roc_auc_score(yte, pp)), 4)}
    baseline_metrics = class_metrics(baseline_model)
    candidate_metrics = class_metrics(churn)
    # Select the deployed classifier using held-out ROC-AUC; keep both metrics visible in the report.
    deployed = churn if candidate_metrics["ROC_AUC"] >= baseline_metrics["ROC_AUC"] else baseline_model
    deployed_name = "class-weighted random forest" if deployed is churn else "class-weighted logistic regression"
    report["churn"] = {"definition": "No purchase in the 60-day label window after a historical feature snapshot.", "baseline": {"algorithm": "class-weighted logistic regression", **baseline_metrics}, "candidate": {"algorithm": "class-weighted random forest", **candidate_metrics}, "deployed_model": deployed_name, "selection_rule": "Choose the model with higher held-out ROC-AUC; in this run the simpler baseline may win.", "train_rows": int(len(Xtr)), "test_rows": int(len(Xte)), "threshold": .5, "threshold_note": "Default threshold only; tune using outreach cost and retention value before business use."}
    # Global model-level explanations: absolute standardized logistic coefficients or RF feature importances.
    inner = deployed.named_steps["model"]
    if hasattr(inner, "coef_"):
        importance = np.abs(inner.coef_[0])
    else:
        importance = inner.feature_importances_
    report["churn"]["global_feature_importance"] = sorted([{"feature": f, "importance": float(v)} for f, v in zip(Xc.columns, importance)], key=lambda z: z["importance"], reverse=True)
    joblib.dump({"pipeline": deployed, "features": list(Xc.columns), "version": MODEL_VERSION, "trained_at": pd.Timestamp.now(tz="UTC").isoformat(), "threshold": .5, "algorithm": deployed_name}, MODEL_DIR / "churn.joblib")

    # Anomaly model; unsupervised score is for review, not proof of fraud.
    tx = tables["transactions"].copy()
    tx["amount"] = pd.to_numeric(tx.amount, errors="coerce")
    tx = tx.dropna(subset=["amount"])
    tx_features = pd.DataFrame({"amount": tx.amount.clip(lower=0), "log_amount": np.log1p(tx.amount.clip(lower=0))})
    anomaly = Pipeline([("scale", StandardScaler()), ("model", IsolationForest(n_estimators=200, contamination=.02, random_state=RANDOM_SEED))])
    anomaly.fit(tx_features)
    joblib.dump({"pipeline": anomaly, "features": list(tx_features.columns), "version": MODEL_VERSION, "trained_at": pd.Timestamp.now(tz="UTC").isoformat(), "contamination": .02}, MODEL_DIR / "anomaly.joblib")
    report["anomaly"] = {"algorithm": "IsolationForest", "training_rows": int(len(tx_features)), "contamination_setting": .02, "interpretation": "Flags unusual amounts for review; anomaly score is not evidence of fraud."}
    (REPORT_DIR / "evaluation.json").write_text(json.dumps(report, indent=2, default=str))
    return report
