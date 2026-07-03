# Crop Price Forecasting — Andhra Pradesh & Telangana

A 7-day-ahead mandi (wholesale market) price forecasting tool for Paddy and Cotton across Andhra Pradesh and Telangana, built on 16 years of historical price data. Includes a full data pipeline (fetch → clean → feature engineer → train → serve) and an interactive Streamlit dashboard.

**Live demo:** `streamlit run app.py`

---

## Problem Statement

Farmers and traders in AP/Telangana need visibility into short-term price trends for key crops to make better sell/hold decisions. This project forecasts modal (most common) mandi price 7 days ahead for Paddy and Cotton, using historical price patterns, recent trend, and seasonality — built as a portfolio project demonstrating a complete, honestly-evaluated ML pipeline rather than a toy notebook.

---

## Data Source

Data comes from the **CEDA Agri Market Data API** (`api.ceda.ashoka.edu.in`), built on Government of India Agmarknet records, covering **2010–2025** for Andhra Pradesh and **2014–2025** for Telangana (Telangana's data correctly starts exactly on its 2014-06-02 formation date — a good sign of data integrity, not a gap).

**Why this source, and not others:** several alternatives were evaluated and rejected first:
- `data.gov.in`'s official "current daily price" API only returns a rolling recent snapshot (confirmed by direct query — every record was from the last few days), not historical data, despite its name.
- The raw Agmarknet.gov.in portal only supports single-date queries — no bulk date-range export.
- A Kaggle mirror ("Indian Agricultural Mandi Prices 2023-2025") was tested but found to have severe crop coverage bias (93% of its AP records were Potato/Onion; Paddy/Cotton were near-absent for our target districts) and incorrectly merged pre-2014 Telangana districts under "Andhra Pradesh."

CEDA's API was the only source offering genuine multi-year daily coverage with correct AP/Telangana state separation.

### Reproducing the data pull
The trained model (`data/processed/xgb_model.json`) is committed to this repo, so the dashboard runs out of the box without needing fresh data. To re-run the full pipeline from scratch:
1. Register for a free API key at `api.ceda.ashoka.edu.in` (email + OTP verification, no approval wait)
2. Create `config.py` in the project root: `API_KEY = "your_key_here"`
3. Run the pipeline in order: `fetch_ceda_data.py` → `clean_data.py` → `build_features.py` → `build_target.py` → `train_model.py`

---

## Pipeline & Key Technical Decisions

**1. Cleaning (`clean_data.py`):** Rather than blindly removing outliers or interpolating across gaps, each anomaly was investigated against real-world events before deciding how to handle it:
- A 734-day Cotton-AP gap (Dec 2019–Jan 2022) and several shorter gaps across 2020-2021 align with COVID-19 mandi disruptions — treated as genuine missing data, not interpolated (interpolating would fabricate two years of fake smooth trend).
- A sharp Paddy-AP price spike on 2020-03-24/25 lines up almost exactly with India's national COVID lockdown announcement — kept as real signal, not removed.
- Cotton-AP price spikes clustering Jan-Sep 2022 align with the documented global cotton price surge from post-COVID supply chain disruption.
- A `gap_flag` column marks rows immediately following a >10 day reporting gap, so lag/rolling features never silently bridge a real discontinuity. A separate `modal_price_capped` column (day-over-day change capped at 25%) is used only for rolling averages, so a single spike doesn't distort a week's trend — while the true uncapped price remains untouched for display and lag features.

**2. Feature engineering (`build_features.py`):** Lag features (1/7/30 day), rolling averages (7/30 day, on capped price), and cyclically-encoded seasonality (`sin`/`cos` of month and day-of-year, so December and January read as numerically adjacent rather than maximally different).

**3. Time-based train/test split:** Standard random shuffling would leak future information into training (a 2015 row training a model tested on 2014 is invalid). Instead, the most recent ~15% of each series' date range is held out as test data, simulating the real forecasting scenario honestly.

**4. Model choice — XGBoost over Prophet:** Prophet handles missing dates and seasonality natively but can't easily consume engineered features (lags, rolling stats) and models one series at a time. XGBoost was chosen because it directly uses the engineered features (the actual point of building them) and trains a single model across all 4 crop×state combinations, letting it learn shared seasonal structure while still differentiating series via one-hot encoded `commodity`/`state` columns.

**5. Target reframing — absolute price → price delta:** Initial models predicting absolute future price essentially just copied `price_lag_1` (yesterday's price) and looked "accurate" by riding on price persistence rather than learning real drivers. Reframing the target as the **change** in price over the horizon forced the model to rely on trend/seasonality features instead — feature importance shifted from being lag-dominated to seasonality-dominated after this change, confirming the reframe worked as intended.

---

## Results — an honest finding

| Metric | XGBoost (7-day) | Naive baseline (persistence) |
|---|---|---|
| MAPE | 2.29% | 2.19% |
| MAE | ₹112.95 | ₹110.44 |

**The model performs roughly on par with a naive "tomorrow's price = today's price" baseline.** A 30-day horizon was also tested on the hypothesis that a longer window would let the model's edge show more clearly (naive persistence typically weakens over longer horizons) — but the gap widened *against* the model instead (3.43% vs. naive's 2.74% at 30 days), so the 7-day horizon was kept as the better-performing option.

This is a genuine, examined characteristic of short-horizon agricultural commodity prices, not a pipeline failure: **short-term mandi prices are dominated by persistence**, and 9-16 years of price/seasonality history alone isn't enough signal to clearly beat "yesterday's price is a good guess for tomorrow's" at this horizon. The dashboard states this limitation directly rather than presenting the forecast as more reliable than it is.

**What this project demonstrates instead:** a complete, correctly-validated ML pipeline — proper time-based splitting, gap-aware feature engineering, honest baseline comparison, and transparent communication of a null-ish result — which is arguably a stronger signal of real ML competency than a cherry-picked "our model wins" number would have been.

---

## Limitations & Future Work

- **Data recency lag:** CEDA's most recent data point is from Oct 2025 (as of this writing) — the source has inherent reporting lag, not a live feed. The dashboard surfaces the actual "as of" date rather than implying real-time data.
- **No weather/rainfall features:** originally scoped but deferred due to timeline; monsoon timing likely explains meaningful price variance not currently captured.
- **Single-point forecast, not a distribution:** XGBoost doesn't natively provide uncertainty intervals; a quantile regression or Prophet-based interval estimate would be a natural next step.
- **State-level only:** CEDA's data supports district-level granularity; this project aggregates to state level for simplicity, but district-level models could capture more local variation.

---

## Tech Stack
Python, pandas, XGBoost, scikit-learn, Streamlit, Plotly, CEDA Agmarknet API

## Setup
```bash
python -m venv crop-forecast-venv
crop-forecast-venv\Scripts\activate.bat
pip install pandas xgboost scikit-learn streamlit plotly requests
streamlit run app.py
```