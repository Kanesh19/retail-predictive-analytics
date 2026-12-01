"""Streamlit demo dashboard. Start after training and launching the API."""
import os
import requests
import pandas as pd
import streamlit as st

API_URL = os.getenv("RETAIL_API_URL", "http://127.0.0.1:8000")
st.set_page_config(page_title="Retail Predictive Analytics", page_icon="📊", layout="wide")
st.title("Retail Predictive Analytics Engine")
st.caption("Sales forecasting · Customer churn · Transaction anomaly review")
try:
    health = requests.get(f"{API_URL}/health", timeout=3).json()
    st.success(f"API status: {health['status']} · model version {health['api_version']}")
except requests.RequestException:
    st.error("API is not reachable. Start it with: uvicorn retail_ml.api:app --reload")
    st.stop()

forecast_tab, churn_tab, anomaly_tab, history_tab = st.tabs(["Sales forecast", "Churn scoring", "Anomaly scoring", "Recent predictions"])
with forecast_tab:
    st.subheader("Forecast store sales")
    store_id = st.text_input("Store ID", "S01")
    horizon = st.slider("Days to forecast", 1, 28, 7)
    if st.button("Generate forecast"):
        r = requests.post(f"{API_URL}/v1/forecast", json={"store_id": store_id, "horizon_days": horizon}, timeout=30)
        if r.ok:
            df = pd.DataFrame(r.json()["forecast"])
            st.line_chart(df.set_index("date")["predicted_sales"])
            st.dataframe(df, use_container_width=True)
        else: st.error(r.text)
with churn_tab:
    st.subheader("Score a customer's churn risk")
    c1, c2 = st.columns(2)
    with c1:
        recency = st.number_input("Days since last purchase", 0, 5000, 45)
        orders90 = st.number_input("Orders in last 90 days", 0, 10000, 2)
        orders365 = st.number_input("Orders in last 365 days", 0, 50000, 8)
    with c2:
        tenure = st.number_input("Customer tenure (days)", 0, 20000, 400)
        interval = st.number_input("Average days between orders", 0.0, 10000.0, 30.0)
        threshold = st.slider("Churn decision threshold", 0.0, 1.0, .5, .05)
    if st.button("Score churn risk"):
        payload = {"recency_days": recency, "orders_90d": orders90, "orders_365d": orders365, "customer_tenure_days": tenure, "avg_days_between_orders": interval, "threshold": threshold}
        r = requests.post(f"{API_URL}/v1/churn/score", json=payload, timeout=30)
        if r.ok:
            out = r.json(); st.metric("Churn probability", f"{out['churn_probability']:.1%}"); st.write("Predicted churn:", out["predicted_churn"]); st.caption(out["note"])
        else: st.error(r.text)
with anomaly_tab:
    st.subheader("Flag unusual transaction amounts")
    txid = st.text_input("Transaction ID", "DEMO-TX-001")
    amount = st.number_input("Transaction amount", min_value=0.0, value=1000.0, step=100.0)
    if st.button("Score transaction"):
        r = requests.post(f"{API_URL}/v1/anomalies/score", json={"transaction_id": txid, "amount": amount}, timeout=30)
        if r.ok:
            out = r.json(); st.write(out); st.warning(out["warning"])
            if out["flagged_for_review"]:
                status = st.selectbox("Review status", ["pending", "reviewed", "cleared", "escalated"], key="review_status")
                note = st.text_input("Reviewer note", key="review_note")
                if st.button("Save review"):
                    rr = requests.post(f"{API_URL}/v1/anomalies/review", json={"transaction_id": txid, "review_status": status, "reviewer_note": note}, timeout=10)
                    st.success("Review saved") if rr.ok else st.error(rr.text)
        else: st.error(r.text)
with history_tab:
    if st.button("Refresh recent predictions"):
        r = requests.get(f"{API_URL}/v1/predictions/recent", timeout=10)
        if r.ok: st.dataframe(pd.json_normalize(r.json()["items"]), use_container_width=True)
        else: st.error(r.text)
