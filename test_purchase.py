
"""
Test script to verify predictions specifically for 'purchase' transaction type.
"""
import joblib
import json
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
import sys

def test_purchase_scenario():
    print("Testing 'purchase' Scenario...")
    try:
        # 1. Load Artifacts
        with open('models/model_metadata.json', 'r') as f:
            metadata = json.load(f)
        
        feature_names = metadata['features']
        num_cols = metadata['numerical_features']
        
        scaler = joblib.load('models/scaler.joblib')
        rf_model = joblib.load('models/random_forest_model.joblib')
        xgb_model = XGBClassifier()
        xgb_model.load_model('models/xgboost_model.json')
        
        with open('models/legit_profile.json', 'r') as f:
            legit_profile = json.load(f)
            
        print("Models loaded successfully.")
        
        # 2. Create Input for "purchase"
        # Since "purchase" was the dropped category, it has NO one-hot column set to 1.
        input_data = {feat: 0 for feat in feature_names}
        
        # Apply Legit Profile
        for feat, val in legit_profile.items():
            if feat in input_data:
                input_data[feat] = val
        
        # Amount/Time
        input_data['Amount_Log'] = np.log1p(50.0)
        input_data['Hour'] = 12
        
        # NO TransactionType_purchase col exists, so we set nothing for Type.
        # Location: Let's pick 'New York' if it exists, otherwise baseline
        if "Location_New York" in input_data:
            input_data["Location_New York"] = 1
                
        df_input = pd.DataFrame([input_data])[feature_names]
        
        # 3. Scale
        df_input[num_cols] = scaler.transform(df_input[num_cols])
        
        # 4. Predict
        rf_prob = rf_model.predict_proba(df_input)[0][1]
        xgb_prob = xgb_model.predict_proba(df_input)[0][1]
        avg = (rf_prob + xgb_prob) / 2
        
        print(f"Scenario: Purchase, $50, 12PM, NY")
        print(f"Prediction Risk: {avg:.2%}")
        
    except Exception as e:
        print(f"Pipeline verification FAILED: {e}")
        sys.exit(1)

if __name__ == "__main__":
    test_purchase_scenario()
