import requests
import pandas as pd
import time
from config import API_KEY

BASE_URL = "https://api.ceda.ashoka.edu.in/v1/agmarknet/prices"

HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
    "Accept": "application/json"
}

COMMODITIES = {"Paddy": 2, "Cotton": 15}
STATES = {"Andhra Pradesh": 28, "Telangana": 36}

FROM_DATE = "2010-01-01"
TO_DATE = "2026-07-01"

all_records = []

for crop_name, commodity_id in COMMODITIES.items():
    for state_name, state_id in STATES.items():
        print(f"Fetching {crop_name} - {state_name}...")

        payload = {
            "commodity_id": commodity_id,
            "state_id": state_id,
            "from_date": FROM_DATE,
            "to_date": TO_DATE
        }

        response = requests.post(BASE_URL, headers=HEADERS, json=payload)

        if response.status_code == 200:
            body = response.json()
            # Response wrapper shape matches the commodities endpoint: output -> data
            records = body.get("output", {}).get("data", [])
            print(f"  Got {len(records)} records")
            for r in records:
                r["queried_commodity"] = crop_name
                r["queried_state"] = state_name
            all_records.extend(records)
        elif response.status_code == 429:
            print("  Rate limited, waiting 10s...")
            time.sleep(10)
        else:
            print(f"  Error {response.status_code}: {response.text[:300]}")

        time.sleep(2)  # be polite between requests

df = pd.DataFrame(all_records)
print(f"\nTotal records: {len(df)}")
print(df.head())

df.to_csv("data/raw/ceda_paddy_cotton_ap_telangana.csv", index=False)
print("Saved.")