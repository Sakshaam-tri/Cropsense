import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# Load all datasets
crop_data = pd.read_csv('APY.csv')
crop_recommendation = pd.read_csv('Crop_recommendation.csv')
rainfall_normal = pd.read_csv('district_wise_rainfall_normal.csv')
indian_agriculture = pd.read_csv('Indian_Agriculture_Data.csv')
prices = pd.read_csv('Price_Agriculture_commodities_Week.csv')
rainfall_hist = pd.read_csv('rainfall_in_india_1901-2015.csv')

# Create unified dataset for model training
def create_unified_dataset():
    # Start with crop production data
    unified = crop_data.copy()
    
    # Add soil characteristics
    soil_features = indian_agriculture[['State', 'Dist.', 'Soil Moisture Level (%)', 
                                   'Soil Moisture Volume (%)', 'Soil Deficiency Nitrogen (%)', 
                                   'Soil Deficiency Phosphorus (%)', 'Soil Deficiency Potassium (%)']]
    unified = pd.merge(unified, soil_features, on=['State', 'District'], how='left')
    
    # Add rainfall data
    rainfall_features = rainfall_normal[['DISTRICT', 'ANNUAL']]
    unified = pd.merge(unified, rainfall_features, left_on='District', how='left')
    
    # Add crop recommendation features
    crop_rec_features = crop_recommendation[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']]
    unified = pd.merge(unified, crop_rec_features, left_on='Crop', how='left')
    
    # Add price data (average by commodity)
    avg_prices = prices.groupby('Commodity')['Modal Price'].mean().reset_index()
    unified = pd.merge(unified, avg_prices, left_on='Crop', how='left')
    
    # Add historical rainfall patterns
    hist_rainfall = rainfall_hist.groupby(['YEAR', 'SUBDIVISION'])['ANNUAL'].mean().reset_index()
    unified = pd.merge(unified, hist_rainfall, left_on=['State'], how='left')
    
    # Create target variable (crop to recommend)
    le = LabelEncoder()
    unified['target'] = le.fit_transform(unified['Crop'])
    
    return unified

# Create dataset
unified_data = create_unified_dataset()

# Prepare features for model
features = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall', 
           'Soil Moisture Level (%)', 'Soil Deficiency Nitrogen (%)', 
           'Soil Deficiency Phosphorus (%)', 'Soil Deficiency Potassium (%)',
           'Modal Price', 'ANNUAL']

X = unified_data[features]
y = unified_data['target']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)