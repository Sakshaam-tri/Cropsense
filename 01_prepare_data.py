# 01_prepare_data.py
# Build crop_profit_dataset.csv + soil/rain feature tables

import pandas as pd
from pathlib import Path

# -----------------------------------------------------------------------------
# 1. PATHS
# -----------------------------------------------------------------------------
BASE_DIR = Path(r"C:\Users\skhmt\OneDrive\Desktop\crop-project")

DATA_DIR = BASE_DIR / "data"
OUT_DIR = DATA_DIR / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------------------------
# 2. LOAD RAW DATASETS
# -----------------------------------------------------------------------------
apy_path = DATA_DIR / "APY.csv"
soil_path = DATA_DIR / "Indian_Agriculture_Data.csv"
rain_path = DATA_DIR / "district wise rainfall normal.csv"
price_path = DATA_DIR / "Price_Agriculture_commodities_Week.csv"
cost_path = DATA_DIR / "Cost_of_cultivation.csv"  # not used for numeric cost

apy = pd.read_csv(apy_path)
soil = pd.read_csv(soil_path)
rain_norm = pd.read_csv(rain_path)
price = pd.read_csv(price_path)

if cost_path.exists():
    cost = pd.read_csv(cost_path)
else:
    cost = pd.DataFrame(columns=["State", "Crop"])

print("APY:", apy.shape)
print("Soil:", soil.shape)
print("Rain_norm:", rain_norm.shape)
print("Price:", price.shape)
print("Cost (dummy):", cost.shape)

# -----------------------------------------------------------------------------
# 3. CLEAN COLUMN NAMES
# -----------------------------------------------------------------------------
def clean_cols(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [c.strip().replace("\u00a0", " ") for c in df.columns]
    return df

apy = clean_cols(apy)
soil = clean_cols(soil)
rain_norm = clean_cols(rain_norm)
price = clean_cols(price)
cost = clean_cols(cost)

# drop any old cost_per_ha if present
apy = apy.drop(columns=["cost_per_ha"], errors="ignore")

# -----------------------------------------------------------------------------
# 4. STANDARDIZE STATE / DISTRICT KEYS
# -----------------------------------------------------------------------------
# APY
apy = apy.rename(
    columns={
        "District ": "District",
        "Area ": "Area",
        "Crop_Year": "Year",
        "State_Name": "State_Name",
        "District_Name": "District_Name",
    }
)

if "State_Name" in apy.columns and "State" not in apy.columns:
    apy["State"] = apy["State_Name"]
if "District_Name" in apy.columns and "District" not in apy.columns:
    apy["District"] = apy["District_Name"]

apy["State"] = apy["State"].astype(str).str.strip()
apy["District"] = apy["District"].astype(str).str.strip()
apy["STATE_U"] = apy["State"].str.upper()
apy["DISTRICT_U"] = apy["District"].str.upper()

print("APY year range:", apy["Year"].min(), "to", apy["Year"].max())

# Price
price["State"] = price["State"].astype(str).str.strip()
price["District"] = price["District"].astype(str).str.strip()
price["Commodity"] = price["Commodity"].astype(str).str.strip()

price["STATE_U"] = price["State"].str.upper()
price["DISTRICT_U"] = price["District"].str.upper()
price["CROP_U"] = price["Commodity"].str.upper()

price["Arrival_Date"] = pd.to_datetime(price["Arrival_Date"], errors="coerce")
price["Year"] = price["Arrival_Date"].dt.year

# Soil
soil["State"] = soil["State"].astype(str).str.strip()
soil["Dist."] = soil["Dist."].astype(str).str.strip()
soil["STATE_U"] = soil["State"].str.upper()
soil["DISTRICT_U"] = soil["Dist."].str.upper()

# Rain
rain_norm["STATE_UT_NAME"] = rain_norm["STATE_UT_NAME"].astype(str).str.strip()
rain_norm["DISTRICT"] = rain_norm["DISTRICT"].astype(str).str.strip()
rain_norm["STATE_U"] = rain_norm["STATE_UT_NAME"].str.upper()
rain_norm["DISTRICT_U"] = rain_norm["DISTRICT"].str.upper()

# -----------------------------------------------------------------------------
# 5. AGGREGATE PRICE BY (STATE_U, DISTRICT_U)
# -----------------------------------------------------------------------------
price_agg = (
    price.groupby(["STATE_U", "DISTRICT_U"])
    .agg(
        avg_modal_price=("Modal Price", "mean"),
        avg_min_price=("Min Price", "mean"),
        avg_max_price=("Max Price", "mean"),
        price_samples=("Modal Price", "count"),
    )
    .reset_index()
)
print("Price_agg:", price_agg.shape)

# -----------------------------------------------------------------------------
# 6. SOIL FEATURES
# -----------------------------------------------------------------------------
soil_feat = (
    soil.groupby(["STATE_U", "DISTRICT_U"])
    .agg(
        soil_SML=("Soil Moisture Level (%)", "mean"),
        soil_SMV=("Soil Moisture Volume (%)", "mean"),
        soil_SDN=("Soil Deficiency Nitrogen (%)", "mean"),
        soil_SDP=("Soil Deficiency Phosphorus (%)", "mean"),
        soil_SDK=("Soil Deficiency Potassium (%)", "mean"),
        State=("State", "first"),
        District=("Dist.", "first"),
    )
    .reset_index()
)
print("Soil_feat:", soil_feat.shape)

# -----------------------------------------------------------------------------
# 7. RAINFALL FEATURES
# -----------------------------------------------------------------------------
rain_feat = rain_norm[
    [
        "STATE_U",
        "DISTRICT_U",
        "STATE_UT_NAME",
        "DISTRICT",
        "ANNUAL",
        "Jun-Sep",
        "Jan-Feb",
        "Mar-May",
        "Oct-Dec",
    ]
].rename(
    columns={
        "STATE_UT_NAME": "State_name_rain",
        "DISTRICT": "District_name_rain",
        "ANNUAL": "rain_annual_normal",
        "Jun-Sep": "rain_monsoon_normal",
        "Jan-Feb": "rain_janfeb_normal",
        "Mar-May": "rain_marmay_normal",
        "Oct-Dec": "rain_octdec_normal",
    }
)
print("Rain_feat:", rain_feat.shape)

# -----------------------------------------------------------------------------
# 8. MERGE APY + PRICE
# -----------------------------------------------------------------------------
yield_price = apy.merge(
    price_agg,
    on=["STATE_U", "DISTRICT_U"],
    how="inner",
)
print("Yield_price (APY + price):", yield_price.shape)

# -----------------------------------------------------------------------------
# 9. MERGE SOIL + RAIN INTO BASE TABLE
# -----------------------------------------------------------------------------
base = (
    yield_price.merge(
        soil_feat[
            [
                "STATE_U",
                "DISTRICT_U",
                "soil_SML",
                "soil_SMV",
                "soil_SDN",
                "soil_SDP",
                "soil_SDK",
            ]
        ],
        on=["STATE_U", "DISTRICT_U"],
        how="left",
    )
    .merge(
        rain_feat[
            [
                "STATE_U",
                "DISTRICT_U",
                "rain_annual_normal",
                "rain_monsoon_normal",
                "rain_janfeb_normal",
                "rain_marmay_normal",
                "rain_octdec_normal",
            ]
        ],
        on=["STATE_U", "DISTRICT_U"],
        how="left",
    )
)

base = base.drop(columns=["cost_per_ha"], errors="ignore")
print("Base (after soil+rain):", base.shape)

# -----------------------------------------------------------------------------
# 10. PRICE, REVENUE & REALISTIC COST_PER_HA / PROFIT_PER_HA
# -----------------------------------------------------------------------------
data = base.copy()

# 1) price in Rs/kg  (Agmarknet Modal Price is Rs/quintal; 1 quintal = 100 kg)
data["price_rs_per_kg"] = data["avg_modal_price"] / 100.0

# 2) Yield:
#    APY 'Yield' is in TONNES/HECTARE (t/ha).
#    So: yield_kg_per_ha = Yield * 1000
if "Yield" in data.columns:
    yield_t_per_ha = data["Yield"]           # t/ha
    data["yield_kg_per_ha"] = yield_t_per_ha * 1000.0
elif "Production" in data.columns and "Area" in data.columns:
    # Production is '000 tonnes' and Area is '000 ha' usually, so ratio is t/ha
    yield_t_per_ha = data["Production"] / data["Area"]
    data["yield_kg_per_ha"] = yield_t_per_ha * 1000.0
else:
    raise ValueError("No Yield or Production/Area columns to derive yield_kg_per_ha.")

# 3) Revenue per ha (Rs/ha) – already correct units
data["revenue_per_ha"] = data["yield_kg_per_ha"] * data["price_rs_per_kg"]

# 4) Crop-wise cost ratio (fraction of revenue that is cost)
CROP_COST_RATIO = {
    "RICE": 0.55,
    "PADDY": 0.55,
    "WHEAT": 0.55,
    "MAIZE": 0.50,
    "COTTON": 0.60,
    "SUGARCANE": 0.65,
    "SOYABEAN": 0.55,
    "SOYBEAN": 0.55,
    "GRAM": 0.50,
    "PULSES": 0.55,
    "ARHAR": 0.55,
    "MUSTARD": 0.50,
    "GROUNDNUT": 0.55,
    "POTATO": 0.60,
    "ONION": 0.60,
    "TOMATO": 0.60,
    "VEGETABLE": 0.60,
    "VEGETABLES": 0.60,
    "_DEFAULT": 0.55,
}

def get_cost_ratio(crop_name: str) -> float:
    crop_u = str(crop_name).upper()
    for key, ratio in CROP_COST_RATIO.items():
        if key == "_DEFAULT":
            continue
        if key in crop_u:
            return ratio
    return CROP_COST_RATIO["_DEFAULT"]

data["cost_ratio"] = data["Crop"].apply(get_cost_ratio)
data["cost_per_ha"] = data["revenue_per_ha"] * data["cost_ratio"]
data["profit_per_ha"] = data["revenue_per_ha"] - data["cost_per_ha"]

print("Data before dropna:", data.shape)

# we drop rows that don't have profit or key env features
data = data.dropna(
    subset=["profit_per_ha", "soil_SML", "rain_annual_normal"]
)
print("Final data after dropna:", data.shape)
print("Profit_per_ha summary (Rs/ha):")
print(data["profit_per_ha"].describe())

# -----------------------------------------------------------------------------
# 11. SAVE PROCESSED DATASETS
# -----------------------------------------------------------------------------
OUT_DATASET = OUT_DIR / "crop_profit_dataset.csv"
OUT_SOIL = OUT_DIR / "soil_features_by_district.csv"
OUT_RAIN = OUT_DIR / "rain_norm_features_by_district.csv"

data.to_csv(OUT_DATASET, index=False)

soil_backend = soil_feat[
    [
        "State",
        "District",
        "STATE_U",
        "DISTRICT_U",
        "soil_SML",
        "soil_SMV",
        "soil_SDN",
        "soil_SDP",
        "soil_SDK",
    ]
]
rain_backend = rain_feat[
    [
        "STATE_U",
        "DISTRICT_U",
        "rain_annual_normal",
        "rain_monsoon_normal",
        "rain_janfeb_normal",
        "rain_marmay_normal",
        "rain_octdec_normal",
    ]
]

soil_backend.to_csv(OUT_SOIL, index=False)
rain_backend.to_csv(OUT_RAIN, index=False)

print("Saved:")
print(" -", OUT_DATASET)
print(" -", OUT_SOIL)
print(" -", OUT_RAIN)
