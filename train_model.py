import json
import numpy as np
import xgboost as xgb

with open("complaints.json", "r", encoding="utf-8") as f:
    items = json.load(f)

X, y = [], []
for item in items:
    count = float(item.get("complaint_count", item.get("report_count", 1)) or 0)
    freq = min(count / 10.0, 1.0)
    repeat = min(float(item.get("repeat_failures", 0) or 0) / 3.0, 1.0)
    age = min(float(item.get("asset_age_years", 6) or 0) / 15.0, 1.0)
    rain = min(float(item.get("rainfall_mm", 40) or 0) / 100.0, 1.0)
    sensitive = 1.0 if item.get("near_school_or_hospital") else 0.0
    score = min(30 * freq + 25 * repeat + 20 * age + 15 * rain + 10 * sensitive, 100.0)
    X.append([freq, repeat, age, rain, sensitive])
    y.append(score)

X_arr = np.array(X if X else [[0.5, 0.3, 0.5, 0.5, 0.0]], dtype=float)
y_arr = np.array(y if y else [50.0], dtype=float)

model = xgb.XGBRegressor(n_estimators=50, max_depth=3, learning_rate=0.1, random_state=42)
model.fit(X_arr, y_arr)
model.save_model("risk_model.json")
print("Saved risk_model.json")