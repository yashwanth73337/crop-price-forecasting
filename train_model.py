import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error

df = pd.read_csv("data/processed/model_ready.csv")
df["date"] = pd.to_datetime(df["date"])

# One-hot encode commodity/state so the model can distinguish series
df = pd.get_dummies(df, columns=["commodity", "state"], prefix=["crop", "st"])

feature_cols = [
    "price_lag_1", "price_lag_7", "price_lag_30",
    "rolling_mean_7", "rolling_mean_30",
    "month_sin", "month_cos", "doy_sin", "doy_cos",
] + [c for c in df.columns if c.startswith("crop_") or c.startswith("st_")]

train = df[df["split"] == "train"].copy()
test = df[df["split"] == "test"].copy()

X_train = train[feature_cols]
X_test = test[feature_cols]

# --- Reframe target as price CHANGE, not absolute price ---
# Forces the model to learn actual drivers of movement, not just copy price_lag_1
train["target_delta"] = train["target"] - train["price_lag_1"]
test["target_delta"] = test["target"] - test["price_lag_1"]

y_train_delta = train["target_delta"]
y_test = test["target"]  # keep true absolute target for final evaluation

model = XGBRegressor(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)
model.fit(X_train, y_train_delta)

pred_delta = model.predict(X_test)
preds = test["price_lag_1"].values + pred_delta  # reconstruct absolute price prediction

mae = mean_absolute_error(y_test, preds)
mape = mean_absolute_percentage_error(y_test, preds)
print(f"Overall MAE (delta-based model): ₹{mae:.2f}")
print(f"Overall MAPE (delta-based model): {mape*100:.2f}%")

# Break down by series - overall average can hide a series that's performing badly
test["pred"] = preds
test["abs_error"] = (test["target"] - test["pred"]).abs()
test["pct_error"] = (test["abs_error"] / test["target"]) * 100

print("\nMAE and MAPE per series:")
for crop_col in [c for c in df.columns if c.startswith("crop_")]:
    for st_col in [c for c in df.columns if c.startswith("st_")]:
        subset = test[(test[crop_col] == 1) & (test[st_col] == 1)]
        if len(subset) > 0:
            crop_name = crop_col.replace("crop_", "")
            state_name = st_col.replace("st_", "")
            print(f"  {crop_name} - {state_name}: MAE=₹{subset['abs_error'].mean():.2f}, MAPE={subset['pct_error'].mean():.2f}%")

# --- Sanity check: naive baseline (predict "no change" from today's price) ---
naive_preds = test["price_lag_1"]
naive_mae = mean_absolute_error(y_test, naive_preds)
naive_mape = mean_absolute_percentage_error(y_test, naive_preds)
print(f"\n--- Naive baseline (persistence model) ---")
print(f"Naive MAE: ₹{naive_mae:.2f}")
print(f"Naive MAPE: {naive_mape*100:.2f}%")
print(f"\nOur model improvement over naive: {(naive_mape - mape)*100:.2f} percentage points")

# Feature importance - which features is the model actually relying on
print("\nFeature importance (predicting price DELTA):")
importance = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
print(importance)

model.save_model("data/processed/xgb_model.json")
print("\nModel saved.")