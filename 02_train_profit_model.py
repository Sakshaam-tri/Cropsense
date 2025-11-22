# 02_train_profit_model.py
# Train RandomForestRegressor to predict profit_per_ha WITHOUT leakage

import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import json
import numpy as np

# ---------------------------------------------------
# 1. PATHS
# ---------------------------------------------------

BASE_DIR = Path(r"C:\Users\skhmt\OneDrive\Desktop\crop-project")

DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------
# 2. LOAD DATA
# ---------------------------------------------------

csv_path = DATA_DIR / "crop_profit_dataset.csv"
df = pd.read_csv(csv_path)

print(f"Loaded dataset from: {csv_path}")
print("Shape:", df.shape)
print("Columns:", list(df.columns))

if "profit_per_ha" not in df.columns:
    raise ValueError("Column 'profit_per_ha' not found in crop_profit_dataset.csv")

# ---------------------------------------------------
# 3. ENCODE CATEGORICALS (CROP, SEASON)
# ---------------------------------------------------

# Encode Crop
crop_le = LabelEncoder()
df["Crop_id"] = crop_le.fit_transform(df["Crop"].astype(str))

# Encode Season (if available)
if "Season" in df.columns:
    season_le = LabelEncoder()
    df["Season_id"] = season_le.fit_transform(df["Season"].astype(str))
else:
    season_le = None
    df["Season_id"] = 0  # constant if Season not present

# Save encoders
joblib.dump(crop_le, MODEL_DIR / "crop_encoder.pkl")
if season_le is not None:
    joblib.dump(season_le, MODEL_DIR / "season_encoder.pkl")

print("Saved label encoders to:", MODEL_DIR)

# ---------------------------------------------------
# 4. FEATURE COLUMNS (NO LEAKAGE)
# ---------------------------------------------------
# IMPORTANT: Do NOT include:
# - yield_kg_per_ha
# - price_rs_per_kg
# - revenue_per_ha
# - cost_per_ha
# because they directly determine profit_per_ha.

feature_cols = [
    "Year",
    "Crop_id",
    "Season_id",
    "Area",
    "rain_annual_normal",
    "rain_monsoon_normal",
    "rain_janfeb_normal",
    "rain_marmay_normal",
    "rain_octdec_normal",
    "soil_SML",
    "soil_SMV",
    "soil_SDN",
    "soil_SDP",
    "soil_SDK",
]

target_col = "profit_per_ha"

missing_features = [c for c in feature_cols if c not in df.columns]
if missing_features:
    raise ValueError(f"Missing feature columns in dataset: {missing_features}")

# Keep only rows that have all features + target
df_model = df.dropna(subset=feature_cols + [target_col])

X = df_model[feature_cols]
y = df_model[target_col]

print(f"Using {X.shape[0]} rows for training after dropping NaNs.")

# ---------------------------------------------------
# 5. TRAIN / TEST SPLIT
# ---------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    shuffle=False,  # temporal consistency; you can set True if you want random
)

print("Train size:", X_train.shape[0], " Test size:", X_test.shape[0])

# ---------------------------------------------------
# 6. MODEL: RANDOM FOREST REGRESSOR
# ---------------------------------------------------

model = RandomForestRegressor(
    n_estimators=300,
    max_depth=20,
    min_samples_leaf=3,
    random_state=42,
    n_jobs=-1,
)

model.fit(X_train, y_train)

# ---------------------------------------------------
# 7. EVALUATION
# ---------------------------------------------------

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

# Baseline: always predict mean of training profit
baseline_pred = np.full_like(y_test, y_train.mean(), dtype=float)
baseline_mae = mean_absolute_error(y_test, baseline_pred)

improvement_pct = (
    ((baseline_mae - mae) / baseline_mae) * 100 if baseline_mae != 0 else 0.0
)

print("\n================ PROFIT MODEL METRICS ================")
print(f"Target: {target_col}")
print(f"MAE              : {mae:.2f}")
print(f"RMSE             : {rmse:.2f}")
print(f"R²               : {r2:.4f}")
print(f"Baseline MAE     : {baseline_mae:.2f}  (predict mean profit)")
print(f"Improvement over baseline: {improvement_pct:.2f}%")
print("======================================================\n")

# ---------------------------------------------------
# 8. SAVE MODEL + FEATURE LIST
# ---------------------------------------------------

model_path = MODEL_DIR / "profit_model.pkl"
joblib.dump(model, model_path)

features_path = MODEL_DIR / "profit_features.json"
with open(features_path, "w") as f:
    json.dump(feature_cols, f)

print("Saved trained profit model to:", model_path)
print("Saved feature list to        :", features_path)
