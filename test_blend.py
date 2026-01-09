
import joblib
import json
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

def test_blend():
    print("Testing Blended Profile Strategy...")
    
    # Load Models
    with open('models/model_metadata.json', 'r') as f:
        metadata = json.load(f)
    feature_names = metadata['features']
    num_cols = metadata['numerical_features']
    scaler = joblib.load('models/scaler.joblib')
    rf_model = joblib.load('models/random_forest_model.joblib')
    xgb_model = XGBClassifier()
    xgb_model.load_model('models/xgboost_model.json')
    
    # Load Profiles
    with open('models/legit_profile.json', 'r') as f:
        legit = json.load(f)
    with open('models/balanced_profile.json', 'r') as f:
        balanced = json.load(f)
        
    # Create Blended Profile (Weighted Average)
    # Weight 0.0 = Pure Legit, 1.0 = Pure Balanced
    weights = [0.2, 0.4, 0.6, 0.8] 
    
    test_cases = [
        {"amt": 25.0, "desc": "Low ($25)"},
        {"amt": 500000.0, "desc": "High ($500k)"}
    ]

    for w in weights:
        print(f"\n--- Testing Blend Weight: {w} (Balanced) / {1-w:.1f} (Legit) ---")
        blended = {}
        for k in legit:
            blended[k] = (balanced[k] * w) + (legit[k] * (1-w))
            
        for case in test_cases:
            # Prepare Input
            input_data = {feat: 0 for feat in feature_names}
            
            # Apply Blend
            for feat, val in blended.items():
                if feat in input_data:
                    input_data[feat] = val
            
            # Derived
            input_data['Amount_Log'] = np.log1p(case['amt'])
            input_data['Hour'] = 14 # Standard hour
            
            # Base one-hot (Payment / NY)
            if "TransactionType_Payment" in input_data: input_data["TransactionType_Payment"] = 1
            if "Location_New York" in input_data: input_data["Location_New York"] = 1
            
            # Predict
            df_input = pd.DataFrame([input_data])[feature_names]
            df_input[num_cols] = scaler.transform(df_input[num_cols])
            
            rf_prob = rf_model.predict_proba(df_input)[0][1]
            xgb_prob = xgb_model.predict_proba(df_input)[0][1]
            avg = (rf_prob + xgb_prob) / 2
            
            print(f"  {case['desc']}: Risk {avg:.2%}")
            with open("blend_results.txt", "a") as f:
                f.write(f"Weight {w}: {case['desc']} -> {avg:.2%}\n")

if __name__ == "__main__":
    test_blend()
