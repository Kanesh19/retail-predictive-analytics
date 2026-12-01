"""Synthetic retail data generation and repeatable input validation."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .config import DATA_DIR, RANDOM_SEED

REQUIRED = {
    "orders": {"order_id", "customer_id", "store_id", "order_date"},
    "order_items": {"order_id", "product_id", "quantity", "unit_price", "discount"},
    "customers": {"customer_id", "signup_date"},
    "products": {"product_id", "category", "unit_cost"},
    "stores": {"store_id", "region"},
    "transactions": {"transaction_id", "order_id", "amount", "transaction_date"},
}


def generate_synthetic_data(n_customers: int = 800, n_orders: int = 6500, seed: int = RANDOM_SEED) -> dict[str, pd.DataFrame]:
    """Generate deterministic demo data; it is not a substitute for production data."""
    rng = np.random.default_rng(seed)
    end = pd.Timestamp.today().normalize() - pd.Timedelta(days=1)
    start = end - pd.Timedelta(days=729)
    customers = pd.DataFrame({
        "customer_id": [f"C{i:05d}" for i in range(n_customers)],
        "signup_date": rng.choice(pd.date_range(start - pd.Timedelta(days=250), start), n_customers),
    })
    stores = pd.DataFrame({"store_id": [f"S{i:02d}" for i in range(1, 9)], "region": ["North", "South", "East", "West"] * 2})
    categories = ["Grocery", "Home", "Electronics", "Clothing", "Beauty"]
    products = pd.DataFrame({
        "product_id": [f"P{i:04d}" for i in range(1, 101)],
        "category": rng.choice(categories, 100),
        "unit_cost": np.round(rng.uniform(2, 80, 100), 2),
    })
    customer_weights = rng.lognormal(0, 0.7, n_customers); customer_weights /= customer_weights.sum()
    dates = pd.to_datetime(rng.integers(start.value // 10**9, end.value // 10**9, n_orders), unit="s")
    order_ids = [f"O{i:07d}" for i in range(n_orders)]
    orders = pd.DataFrame({
        "order_id": order_ids,
        "customer_id": rng.choice(customers.customer_id, n_orders, p=customer_weights),
        "store_id": rng.choice(stores.store_id, n_orders),
        "order_date": dates,
    }).sort_values("order_date").reset_index(drop=True)
    order_items = pd.DataFrame({
        "order_id": orders.order_id,
        "product_id": rng.choice(products.product_id, n_orders),
        "quantity": rng.integers(1, 6, n_orders),
        "unit_price": np.round(rng.lognormal(3.1, 0.7, n_orders), 2),
        "discount": rng.choice([0, 0.05, 0.10, 0.15, 0.20], n_orders, p=[.48, .15, .18, .12, .07]),
    })
    amount = (order_items.quantity * order_items.unit_price * (1 - order_items.discount)).round(2)
    transactions = pd.DataFrame({
        "transaction_id": [f"T{i:07d}" for i in range(n_orders)],
        "order_id": order_ids,
        "amount": amount,
        "transaction_date": dates,
    })
    # Add a small number of intentionally unusual transactions for demo review.
    anomaly_idx = rng.choice(n_orders, max(1, n_orders // 100), replace=False)
    transactions.loc[anomaly_idx, "amount"] *= rng.uniform(8, 15, len(anomaly_idx))
    return {"orders": orders, "order_items": order_items, "customers": customers,
            "products": products, "stores": stores, "transactions": transactions}


def validate_tables(tables: dict[str, pd.DataFrame]) -> dict:
    """Validate expected columns and report quality problems without silently hiding them."""
    report = {"tables": {}, "errors": []}
    for name, required in REQUIRED.items():
        if name not in tables:
            report["errors"].append(f"Missing table: {name}")
            continue
        df = tables[name]
        missing_cols = sorted(required - set(df.columns))
        if missing_cols:
            report["errors"].append(f"{name}: missing columns {missing_cols}")
            continue
        details = {
            "rows": int(len(df)), "columns": int(len(df.columns)),
            "duplicate_rows": int(df.duplicated().sum()),
            "missing_cells": int(df.isna().sum().sum()),
            "missing_by_column": {k: int(v) for k, v in df.isna().sum().items() if v},
        }
        if name in ("orders", "transactions"):
            col = "order_date" if name == "orders" else "transaction_date"
            parsed = pd.to_datetime(df[col], errors="coerce")
            details["invalid_dates"] = int(parsed.isna().sum())
        if name == "order_items":
            details["nonpositive_quantities"] = int((pd.to_numeric(df.quantity, errors="coerce") <= 0).sum())
            details["negative_prices"] = int((pd.to_numeric(df.unit_price, errors="coerce") < 0).sum())
            details["invalid_discounts"] = int((~pd.to_numeric(df.discount, errors="coerce").between(0, 1)).sum())
        if name == "transactions":
            details["negative_amounts"] = int((pd.to_numeric(df.amount, errors="coerce") < 0).sum())
        report["tables"][name] = details
    report["passed_schema"] = not report["errors"]
    return report


def save_tables(tables: dict[str, pd.DataFrame], directory: Path = DATA_DIR) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(directory / f"{name}.csv", index=False)
    (directory / "data_quality_report.json").write_text(json.dumps(validate_tables(tables), indent=2, default=str))


def load_tables(directory: Path = DATA_DIR) -> dict[str, pd.DataFrame]:
    tables = {}
    for name in REQUIRED:
        path = directory / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Required data file not found: {path}. Run `python -m retail_ml.train --generate-data` first.")
        tables[name] = pd.read_csv(path)
    for name, col in (("orders", "order_date"), ("customers", "signup_date"), ("transactions", "transaction_date")):
        tables[name][col] = pd.to_datetime(tables[name][col], errors="coerce")
    return tables
