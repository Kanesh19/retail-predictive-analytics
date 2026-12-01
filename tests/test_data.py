import pandas as pd
from retail_ml.data import generate_synthetic_data, validate_tables
from retail_ml.features import daily_sales, churn_dataset


def test_synthetic_data_has_required_schema():
    tables = generate_synthetic_data(n_customers=100, n_orders=1200, seed=7)
    report = validate_tables(tables)
    assert report["passed_schema"]
    assert set(tables) == {"orders", "order_items", "customers", "products", "stores", "transactions"}


def test_sales_features_do_not_use_same_day_target_in_lags():
    tables = generate_synthetic_data(n_customers=100, n_orders=1200, seed=9)
    features = daily_sales(tables)
    row = features.iloc[30]
    store = row.store_id
    prior = features[(features.store_id == store) & (features.order_date == row.order_date - pd.Timedelta(days=7))]
    if len(prior):
        assert abs(row.lag_7 - prior.iloc[0].sales) < 1e-8


def test_churn_labels_are_binary_and_features_numeric():
    tables = generate_synthetic_data(n_customers=200, n_orders=2500, seed=11)
    X, y = churn_dataset(tables)
    assert set(y.unique()).issubset({0, 1})
    assert all(pd.api.types.is_numeric_dtype(X[c]) for c in X.columns)
    assert not X.isna().any().any()
