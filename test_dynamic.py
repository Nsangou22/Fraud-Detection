
"""
Test script to verify the dynamic blended profile logic.
"""
import joblib
import json
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
import sys

def get_blended_profile_logic(amount, legit_profile, balanced_profile):
    low_thresh = 100.0
    high_thresh = 5000.0
    if amount <= low_thresh:
        w = 0.0
    elif amount >= high_thresh:
        w = 1.0
    else:
        w = (amount - low_thresh) / (high_thresh - low_thresh)
        
    blended = {}
    for k in legit_profile:
        blended[k] = (balanced_profile[k] * w) + (legit_profile[k] * (1-w))
    return blended

def test_dynamic():
    print("Testing Dynamic Logic...")
    
    with open('models/model_metadata.json', 'r') as f:
        metadata = json.load(f)
    feature_names = metadata['features']
    num_cols = metadata['numerical_features']
    
    scaler = joblib.load('models/scaler.joblib')
    rf_model = joblib.load('models/random_forest_model.joblib')
    xgb_model = XGBClassifier()
    xgb_model.load_model('models/xgboost_model.json')
    
    with open('models/legit_profile.json', 'r') as f:
        legit = json.load(f)
    with open('models/balanced_profile.json', 'r') as f:
        balanced = json.load(f)
        
    cases = [
        {"amt": 50.0, "type": "TransactionType_Payment", "desc": "Small Purchase ($50, Standard)"},
        {"amt": 20.0, "type": "TransactionType_Transfer", "desc": "Small Fraud Attempt ($20, Transfer, 3AM)"},
        {"amt": 500000.0, "type": "TransactionType_Transfer", "desc": "Large Transfer ($500k)"}
    ]
    
    for case in cases:
        input_data = {feat: 0 for feat in feature_names}
        
        # Apply Dynamic Profile
        blended = get_blended_profile_logic(case['amt'], legit, balanced)
        for k, v in blended.items():
            if k in input_data:
                input_data[k] = v
                
        input_data['Amount_Log'] = np.log1p(case['amt'])
        
        # Set Hour: 3 AM for Fraud case, 14 (2 PM) for others
        if "Fraud" in case['desc']:
            input_data['Hour'] = 3
        else:
            input_data['Hour'] = 14
        
        if case['type'] in input_data:
            input_data[case['type']] = 1
            
        df_input = pd.DataFrame([input_data])[feature_names]
        df_input[num_cols] = scaler.transform(df_input[num_cols])
        
        rf_prob = rf_model.predict_proba(df_input)[0][1]
        xgb_prob = xgb_model.predict_proba(df_input)[0][1]
        avg = (rf_prob + xgb_prob) / 2
        
        print(f"{case['desc']}: Risk {avg:.2%}")
        with open("results.txt", "a", encoding="utf-8") as f:
            f.write(f"{case['desc']}: Risk {avg:.2%}\n")

if __name__ == "__main__":
    test_dynamic()
