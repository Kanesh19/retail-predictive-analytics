"""Leakage-conscious features for daily sales and customer churn."""
import numpy as np
import pandas as pd


def daily_sales(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    orders = tables["orders"].copy()
    items = tables["order_items"].copy()
    orders["order_date"] = pd.to_datetime(orders.order_date, errors="coerce")
    merged = orders.merge(items, on="order_id", how="inner", validate="one_to_many")
    merged["sales"] = merged.quantity * merged.unit_price * (1 - merged.discount)
    result = merged.groupby([pd.Grouper(key="order_date", freq="D"), "store_id"], as_index=False).agg(
        sales=("sales", "sum"), order_count=("order_id", "nunique"), units=("quantity", "sum"))
    full_dates = pd.date_range(result.order_date.min(), result.order_date.max(), freq="D")
    stores = sorted(orders.store_id.dropna().unique())
    grid = pd.MultiIndex.from_product([full_dates, stores], names=["order_date", "store_id"]).to_frame(index=False)
    result = grid.merge(result, on=["order_date", "store_id"], how="left")
    for col in ["sales", "order_count", "units"]:
        result[col] = result[col].fillna(0)
    result = result.sort_values(["store_id", "order_date"]).reset_index(drop=True)
    result["dow"] = result.order_date.dt.dayofweek
    result["month"] = result.order_date.dt.month
    result["day_of_year"] = result.order_date.dt.dayofyear
    result["is_weekend"] = (result.dow >= 5).astype(int)
    for lag in (1, 7, 14, 28):
        result[f"lag_{lag}"] = result.groupby("store_id").sales.shift(lag)
    for window in (7, 28):
        result[f"rolling_mean_{window}"] = result.groupby("store_id").sales.transform(lambda s: s.shift(1).rolling(window, min_periods=window).mean())
    return result.dropna().reset_index(drop=True)


def churn_dataset(tables: dict[str, pd.DataFrame], horizon_days: int = 60) -> tuple[pd.DataFrame, pd.Series]:
    """Use a historical snapshot; label future inactivity only after feature cutoff."""
    orders = tables["orders"].copy()
    orders["order_date"] = pd.to_datetime(orders.order_date, errors="coerce")
    orders = orders.dropna(subset=["customer_id", "order_date"])
    max_date = orders.order_date.max().normalize()
    snapshot = max_date - pd.Timedelta(days=horizon_days)
    history = orders[orders.order_date <= snapshot]
    future = orders[(orders.order_date > snapshot) & (orders.order_date <= max_date)]
    customers = tables["customers"].copy()
    customers["signup_date"] = pd.to_datetime(customers.signup_date, errors="coerce")
    rows = []
    for cid in customers.customer_id:
        h = history[history.customer_id == cid]
        if h.empty:
            continue
        last = h.order_date.max()
        rows.append({"customer_id": cid, "recency_days": int((snapshot - last).days),
                     "orders_90d": int((h.order_date > snapshot - pd.Timedelta(days=90)).sum()),
                     "orders_365d": int((h.order_date > snapshot - pd.Timedelta(days=365)).sum()),
                     "customer_tenure_days": int((snapshot - customers.loc[customers.customer_id == cid, "signup_date"].iloc[0]).days),
                     "avg_days_between_orders": float(h.sort_values("order_date").order_date.diff().dt.days.mean()) if len(h) > 1 else float(horizon_days),
                     "churn": int(not (future.customer_id == cid).any())})
    ds = pd.DataFrame(rows)
    if ds.empty or ds.churn.nunique() < 2:
        raise ValueError("Churn dataset needs customers with both churn and non-churn outcomes; provide a larger or longer dataset.")
    X = ds[["recency_days", "orders_90d", "orders_365d", "customer_tenure_days", "avg_days_between_orders"]].replace([np.inf, -np.inf], np.nan).fillna(0)
    y = ds["churn"].astype(int)
    return X, y
