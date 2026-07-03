import pandas as pd
import numpy as np

df = pd.read_csv("data/raw/ceda_paddy_cotton_ap_telangana.csv")
df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)  # drop UTC tz, keep plain dates
df = df.sort_values(["queried_commodity", "queried_state", "date"]).reset_index(drop=True)

# Rename for clarity
df = df.rename(columns={
    "queried_commodity": "commodity",
    "queried_state": "state"
})

# Keep only columns we actually need going forward
df = df[["date", "commodity", "state", "min_price", "max_price", "modal_price"]]

# --- Flag large date gaps (>10 days) so downstream lag features don't cross them ---
df["days_since_prev"] = df.groupby(["commodity", "state"])["date"].diff().dt.days
df["gap_flag"] = df["days_since_prev"] > 10  # True = a real season/disruption break happened right before this row

# --- Winsorized price for feature engineering (caps extreme day-over-day jumps) ---
# Raw modal_price is untouched - this is a SEPARATE column used only for rolling/lag features later
df["pct_change"] = df.groupby(["commodity", "state"])["modal_price"].pct_change()
CAP = 0.25  # cap day-over-day change at 25% - keeps real spikes visible but stops them wrecking rolling averages

def cap_series(group):
    prices = group["modal_price"].copy()
    for i in range(1, len(prices)):
        change = (prices.iloc[i] - prices.iloc[i-1]) / prices.iloc[i-1]
        if abs(change) > CAP:
            direction = 1 if change > 0 else -1
            prices.iloc[i] = prices.iloc[i-1] * (1 + direction * CAP)
    return prices

df["modal_price_capped"] = df.groupby(["commodity", "state"], group_keys=False).apply(cap_series)

df = df.drop(columns=["pct_change"])

print("Cleaned rows:", len(df))
print("\nGap flags per series (rows immediately after a >10 day gap):")
print(df[df["gap_flag"]].groupby(["commodity", "state"]).size())
print("\nSample:")
print(df.head())

df.to_csv("data/processed/cleaned_prices.csv", index=False)
print("\nSaved to data/processed/cleaned_prices.csv")