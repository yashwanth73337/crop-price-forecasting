import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/raw/ceda_paddy_cotton_ap_telangana.csv")
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date")

# Check for duplicate date entries within the same crop-state group
dupes = df.duplicated(subset=["queried_commodity", "queried_state", "date"]).sum()
print("Duplicate date entries:", dupes)

# Plot all 4 series in a 2x2 grid
fig, axes = plt.subplots(2, 2, figsize=(14, 8))
combos = df.groupby(["queried_commodity", "queried_state"])

for ax, ((crop, state), group) in zip(axes.flat, combos):
    ax.plot(group["date"], group["modal_price"])
    ax.set_title(f"{crop} - {state}")
    ax.set_ylabel("Modal Price (₹)")

# Find the largest gaps between consecutive dates, per series
print("=== Largest date gaps per series ===")
for (crop, state), group in df.groupby(["queried_commodity", "queried_state"]):
    group = group.sort_values("date")
    gaps = group["date"].diff().dt.days
    top_gaps = gaps.nlargest(5)
    print(f"\n{crop} - {state}:")
    for idx in top_gaps.index:
        gap_days = gaps[idx]
        gap_end = group.loc[idx, "date"]
        gap_start = gap_end - pd.Timedelta(days=int(gap_days))
        print(f"  {gap_days} day gap: {gap_start.date()} -> {gap_end.date()}")

# Find suspicious single-day price spikes (day-over-day % change > 30%)
print("\n=== Suspicious single-day price jumps (>30% change) ===")
for (crop, state), group in df.groupby(["queried_commodity", "queried_state"]):
    group = group.sort_values("date").copy()
    group["pct_change"] = group["modal_price"].pct_change().abs()
    spikes = group[group["pct_change"] > 0.30]
    if len(spikes) > 0:
        print(f"\n{crop} - {state}: {len(spikes)} spike(s)")
        print(spikes[["date", "modal_price", "pct_change"]])

plt.tight_layout()
plt.savefig("data/raw_price_trends.png")
print("Saved plot to data/raw_price_trends.png")
plt.show()