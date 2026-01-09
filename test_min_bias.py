
"""
Script to find minimum baseline weight to catch small fraud.
"""
import joblib
import json
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

def test_bias():
    print("Testing Minimum Bias...")
    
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
        
    case = {"amt": 25.0, "type": "TransactionType_Payment", "desc": "Small Legit ($25, Payment, 2PM)"}
    
    # Test weights
    for min_w in [0.8, 1.0]:
        # Logic: w is never less than min_w
        w = min_w 
        
        blended = {}
        for k in legit:
            blended[k] = (balanced[k] * w) + (legit[k] * (1-w))
            
        input_data = {feat: 0 for feat in feature_names}
        for k, v in blended.items():
            if k in input_data: input_data[k] = v
            
        input_data['Amount_Log'] = np.log1p(case['amt'])
        input_data['Hour'] = 14
        if case['type'] in input_data: input_data[case['type']] = 1
        
        df_input = pd.DataFrame([input_data])[feature_names]
        df_input[num_cols] = scaler.transform(df_input[num_cols])
        
        rf_prob = rf_model.predict_proba(df_input)[0][1]
        xgb_prob = xgb_model.predict_proba(df_input)[0][1]
        avg = (rf_prob + xgb_prob) / 2
        
        print(f"Min Weight {min_w}: Risk {avg:.2%}")
        with open("bias_results.txt", "a", encoding="utf-8") as f:
            f.write(f"Min Weight {min_w}: Risk {avg:.2%}\n")

if __name__ == "__main__":
    test_bias()
