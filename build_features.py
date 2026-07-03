import pandas as pd
import numpy as np

df = pd.read_csv("data/processed/cleaned_prices.csv")
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values(["commodity", "state", "date"]).reset_index(drop=True)

grouped = df.groupby(["commodity", "state"])

# --- Lag features (on real price - a lag is a known historical fact, not an average) ---
for lag in [1, 7, 30]:
    df[f"price_lag_{lag}"] = grouped["modal_price"].shift(lag)
    lag_date = grouped["date"].shift(lag)
    actual_gap_days = (df["date"] - lag_date).dt.days
    # Invalidate the lag if the "previous" row is much further back than expected
    # (means a real reporting gap sits between them - don't let the model see across it)
    invalid = actual_gap_days > (lag * 3 + 10)
    df.loc[invalid, f"price_lag_{lag}"] = np.nan

# --- Rolling averages (on capped price, so one spike doesn't distort the whole window) ---
df["gap_flag_int"] = df["gap_flag"].astype(int)
for window in [7, 30]:
    df[f"rolling_mean_{window}"] = (
        grouped["modal_price_capped"]
        .transform(lambda s: s.rolling(window, min_periods=max(3, window // 3)).mean())
    )
    # If a real gap happened inside this window, the average is mixing pre/post-disruption
    # prices - flag it as unreliable rather than silently using it
    gap_in_window = (
        grouped["gap_flag_int"]
        .transform(lambda s: s.rolling(window, min_periods=1).max())
    )
    df.loc[gap_in_window == 1, f"rolling_mean_{window}"] = np.nan

df = df.drop(columns=["gap_flag_int"])

# --- Seasonality features ---
df["month"] = df["date"].dt.month
df["day_of_year"] = df["date"].dt.dayofyear

# Cyclical encoding so December and January read as numerically close
df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
df["doy_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365.25)
df["doy_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365.25)

print("Total rows:", len(df))
print("Columns:", list(df.columns))
print("\nMissing values per column:")
print(df.isna().sum())
print("\nSample (a row with full history available):")
print(df.iloc[100])

df.to_csv("data/processed/features.csv", index=False)
print("\nSaved to data/processed/features.csv")