# 03_train_price_model.py

import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import joblib
import json
import numpy as np

# ---------- PATHS ----------

# Project base folder
BASE_DIR = Path(r"C:\Users\skhmt\OneDrive\Desktop\crop-project")

# crop_profit_dataset is inside "processed"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

# Price data is inside "data"
DATA_DIR = BASE_DIR / "data"

# Folder where models will be saved
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ---------- LOAD DATA ----------

df_profit = pd.read_csv(PROCESSED_DIR / "crop_profit_dataset.csv")
df_price = pd.read_csv(DATA_DIR / "Price_Agriculture_commodities_Week.csv")

print("Loaded profit and price datasets successfully.")

# ---------- CLEAN PRICE DATA ----------

df_price["STATE_U"] = df_price["State"].astype(str).str.upper()
df_price["DISTRICT_U"] = df_price["District"].astype(str).str.upper()
df_price["CROP_U"] = df_price["Commodity"].astype(str).str.upper()

# ---------- CLEAN PROFIT DATA ----------

df_profit["STATE_U"] = df_profit["State"].astype(str).str.upper()
df_profit["DISTRICT_U"] = df_profit["District"].astype(str).str.upper()
df_profit["CROP_U"] = df_profit["Crop"].astype(str).str.upper()

# ---------- MERGE USING matching crop/state/district ----------

merged_df = pd.merge(
    df_profit,
    df_price,
    on=["STATE_U", "DISTRICT_U", "CROP_U"],
    how="inner",
)

print(f"Merged dataset size: {merged_df.shape}")

# ---------- DETECT PRICE COLUMN ----------

price_col = None
if "avg_modal_price" in df_profit.columns:
    price_col = "avg_modal_price"
elif "Modal Price" in df_price.columns:
    price_col = "Modal Price"
else:
    raise ValueError("No price column found in datasets.")

if "profit_per_ha" not in df_profit.columns:
    raise ValueError("Column 'profit_per_ha' not found in crop_profit_dataset.csv")

# ---------- ENCODE CROP ----------

crop_le = LabelEncoder()
merged_df["Crop_id"] = crop_le.fit_transform(merged_df["Crop"].astype(str))
joblib.dump(crop_le, MODEL_DIR / "crop_encoder_price.pkl")

# ---------- SEASON ENCODING (optional) ----------

if "Season" in df_profit.columns:
    season_le = LabelEncoder()
    merged_df["Season_id"] = season_le.fit_transform(merged_df["Season"].astype(str))
    joblib.dump(season_le, MODEL_DIR / "season_encoder_price.pkl")
else:
    merged_df["Season_id"] = 0

# ---------- FEATURE SET ----------

feature_cols = [
    "Year",
    "Crop_id",
    "Season_id",
    "profit_per_ha",  # Train price based on profit
]

merged_df = merged_df.dropna(subset=feature_cols + [price_col])
X = merged_df[feature_cols]
y = merged_df[price_col]

print(f"Training with {X.shape[0]} records.")

# ---------- TRAIN-TEST SPLIT ----------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)

# ---------- TRAIN MODEL ----------

model = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# ---------- EVALUATION ----------

y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("=== Price Model (Trained According to Profit) ===")
print(f"MAE : {mae}")
print(f"RMSE: {rmse}")
print(f"R²  : {r2}")

# ---------- SAVE MODEL ----------

joblib.dump(model, MODEL_DIR / "price_model.pkl")

with open(MODEL_DIR / "price_features.json", "w") as f:
    json.dump(feature_cols, f)

print("\nPrice model saved to:", MODEL_DIR)
