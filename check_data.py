import pandas as pd

df = pd.read_csv("data/raw/ceda_paddy_cotton_ap_telangana.csv")

print("Total rows:", len(df))
print("\nColumns:", list(df.columns))

print("\nRows per crop-state combination:")
print(df.groupby(["queried_commodity", "queried_state"]).size())

df["date"] = pd.to_datetime(df["date"])
print("\nDate range per combination:")
print(df.groupby(["queried_commodity", "queried_state"])["date"].agg(["min", "max"]))

print("\nAny missing modal_price?", df["modal_price"].isna().sum())
print("\nSample row:")
print(df.iloc[0])