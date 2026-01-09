
"""
Test Context-Aware Dynamic Imputation.
"""
import joblib
import json
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

def get_context_weight(amount, hour, trans_type):
    # 1. Amount Weight (0.0 to 1.0)
    low_thresh = 100.0
    high_thresh = 5000.0
    if amount <= low_thresh:
        w_amt = 0.0
    elif amount >= high_thresh:
        w_amt = 1.0
    else:
        w_amt = (amount - low_thresh) / (high_thresh - low_thresh)
        
    # 2. Time Penalty (Night = Risky)
    # Night is 23pm to 6am? Or just 0-6?
    w_time = 0.5 if (hour < 6 or hour > 22) else 0.0
    
    # 3. Type Penalty (Transfer/CashOut = Risky)
    w_type = 0.5 if trans_type in ['TransactionType_Transfer', 'TransactionType_Cash_Out'] else 0.0
    
    # Total Weight (Capped at 1.0)
    total = min(1.0, w_amt + w_time + w_type)
    return total

def test_context():
    print("Testing Context-Aware Logic...")
    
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
        {"amt": 25.0, "type": "TransactionType_Payment", "h": 14, "desc": "Safe: $25 Payment Day"},
        {"amt": 20.0, "type": "TransactionType_Transfer", "h": 3, "desc": "Fraud: $20 Transfer Night"},
        {"amt": 500000.0, "type": "TransactionType_Transfer", "h": 14, "desc": "Fraud: $500k Transfer Day"}
    ]
    
    for case in cases:
        # Calculate Weight
        w = get_context_weight(case['amt'], case['h'], case['type'])
        
        # Blend
        blended = {}
        for k in legit:
            blended[k] = (balanced[k] * w) + (legit[k] * (1-w))
            
        input_data = {feat: 0 for feat in feature_names}
        for k, val in blended.items(): 
            if k in input_data: input_data[k] = val
        
        # Metadata
        input_data['Amount_Log'] = np.log1p(case['amt'])
        input_data['Hour'] = case['h']
        if case['type'] in input_data: input_data[case['type']] = 1
        
        df_input = pd.DataFrame([input_data])[feature_names]
        df_input[num_cols] = scaler.transform(df_input[num_cols])
        
        rf_prob = rf_model.predict_proba(df_input)[0][1]
        xgb_prob = xgb_model.predict_proba(df_input)[0][1]
        avg = (rf_prob + xgb_prob) / 2
        
        print(f"{case['desc']} (W={w:.1f}) -> Risk {avg:.2%}")
        with open("context_results.txt", "a", encoding="utf-8") as f:
            f.write(f"{case['desc']} (W={w:.1f}) -> Risk {avg:.2%}\n")

if __name__ == "__main__":
    test_context()
