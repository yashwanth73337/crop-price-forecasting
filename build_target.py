import pandas as pd
import numpy as np

df = pd.read_csv("data/processed/features.csv")
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values(["commodity", "state", "date"]).reset_index(drop=True)

HORIZON = 7  # predicting 7 days ahead

grouped = df.groupby(["commodity", "state"])
df["target"] = grouped["modal_price"].shift(-HORIZON)

# Also invalidate target if a real gap sits between today and the target date
# (same reasoning as lag features - don't train on a "prediction" that secretly
# jumps across a 2-year COVID gap)
target_date = grouped["date"].shift(-HORIZON)
gap_to_target = (target_date - df["date"]).dt.days
df.loc[gap_to_target > (HORIZON * 3 + 5), "target"] = np.nan

# Drop rows with no target (end of each series) or missing key features
before = len(df)
df_model = df.dropna(subset=["target", "price_lag_1", "price_lag_7", "price_lag_30",
                               "rolling_mean_7", "rolling_mean_30"]).copy()
print(f"Dropped {before - len(df_model)} rows with missing target/features, {len(df_model)} remain")

# --- Time-based split: last 15% of each series' date range becomes test ---
# --- Time-based split: last 15% of each series' date range becomes test ---
df_model["cutoff_date"] = df_model.groupby(["commodity", "state"])["date"].transform(lambda s: s.quantile(0.85))
df_model["split"] = np.where(df_model["date"] <= df_model["cutoff_date"], "train", "test")
df_model = df_model.drop(columns=["cutoff_date"])

print("\nTrain/test sizes per series:")
print(df_model.groupby(["commodity", "state", "split"]).size())
print("\nTest date ranges per series:")
print(df_model[df_model["split"] == "test"].groupby(["commodity", "state"])["date"].agg(["min", "max"]))

df_model.to_csv("data/processed/model_ready.csv", index=False)
print("\nSaved to data/processed/model_ready.csv")