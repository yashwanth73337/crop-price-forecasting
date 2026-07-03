import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from xgboost import XGBRegressor

st.set_page_config(page_title="AP & Telangana Crop Price Forecast", layout="wide")

@st.cache_data
def load_data():
    hist = pd.read_csv("data/processed/cleaned_prices.csv")
    hist["date"] = pd.to_datetime(hist["date"])
    features = pd.read_csv("data/processed/features.csv")
    features["date"] = pd.to_datetime(features["date"])
    return hist, features

@st.cache_resource
def load_model():
    model = XGBRegressor()
    model.load_model("data/processed/xgb_model.json")
    return model

hist, features = load_data()
model = load_model()

FEATURE_COLS = [
    "price_lag_1", "price_lag_7", "price_lag_30",
    "rolling_mean_7", "rolling_mean_30",
    "month_sin", "month_cos", "doy_sin", "doy_cos",
    "crop_Cotton", "crop_Paddy", "st_Andhra Pradesh", "st_Telangana"
]

st.title("🌾 AP & Telangana Crop Price Forecast")
st.caption("Mandi price trends and 7-day-ahead forecasts for Paddy and Cotton, built on 2010–2025 CEDA Agmarknet data.")
st.caption(f"📅 Data current as of **{features['date'].max().date()}** (source: CEDA Agmarknet API, subject to reporting lag)")

col1, col2 = st.columns(2)
with col1:
    crop = st.selectbox("Crop", ["Paddy", "Cotton"])
with col2:
    state = st.selectbox("State", ["Andhra Pradesh", "Telangana"])

series = hist[(hist["commodity"] == crop) & (hist["state"] == state)].sort_values("date")
feat_series = features[(features["commodity"] == crop) & (features["state"] == state)].sort_values("date")

if len(series) == 0:
    st.warning("No data for this combination.")
    st.stop()

latest_row = feat_series.iloc[-1]
latest_date = latest_row["date"]
latest_price = latest_row["modal_price"]

# Build feature vector for the live forecast, matching training-time encoding
x_live = pd.DataFrame([{
    "price_lag_1": latest_row["price_lag_1"],
    "price_lag_7": latest_row["price_lag_7"],
    "price_lag_30": latest_row["price_lag_30"],
    "rolling_mean_7": latest_row["rolling_mean_7"],
    "rolling_mean_30": latest_row["rolling_mean_30"],
    "month_sin": latest_row["month_sin"],
    "month_cos": latest_row["month_cos"],
    "doy_sin": latest_row["doy_sin"],
    "doy_cos": latest_row["doy_cos"],
    "crop_Cotton": 1 if crop == "Cotton" else 0,
    "crop_Paddy": 1 if crop == "Paddy" else 0,
    "st_Andhra Pradesh": 1 if state == "Andhra Pradesh" else 0,
    "st_Telangana": 1 if state == "Telangana" else 0,
}])[FEATURE_COLS]

pred_delta = model.predict(x_live)[0]
forecast_price = latest_price + pred_delta
forecast_date = latest_date + pd.Timedelta(days=7)

# --- Metrics row ---
m1, m2, m3 = st.columns(3)
m1.metric("Latest available price", f"₹{latest_price:,.0f}", help=f"As of {latest_date.date()} — most recent data available from source")
m2.metric("7-day forecast", f"₹{forecast_price:,.0f}", delta=f"{pred_delta:+.0f}")
m3.metric("Model MAPE (test set)", "2.29%", help="Comparable naive baseline (yesterday's price): 2.19%")

# --- Chart ---
fig = go.Figure()
recent = series[series["date"] >= (latest_date - pd.Timedelta(days=365))]
fig.add_trace(go.Scatter(x=recent["date"], y=recent["modal_price"], name="Historical price", line=dict(color="#1f77b4")))
fig.add_trace(go.Scatter(
    x=[latest_date, forecast_date],
    y=[latest_price, forecast_price],
    name="7-day forecast",
    line=dict(color="orange", dash="dash"),
    marker=dict(size=10)
))
fig.update_layout(
    title=f"{crop} — {state}: Last 12 Months + 7-Day Forecast",
    xaxis_title="Date", yaxis_title="Modal Price (₹/quintal)",
    hovermode="x unified", height=500
)
st.plotly_chart(fig, use_container_width=True)

st.info(
    "⚠️ **Honest accuracy note:** This model's 7-day forecast (2.29% MAPE) performs "
    "roughly on par with a naive 'tomorrow = today' baseline (2.19% MAPE) — a well-documented "
    "characteristic of short-horizon commodity price series, where persistence dominates. "
    "This forecast should be read as a trend indicator, not a precise prediction."
)