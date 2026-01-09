
import joblib
import json
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
import sys

def run_demo():
    print("--- Fraud Detection Model Demo ---\n")
    output_str = "--- Fraud Detection Model Demo ---\n\n"
    
    try:
        # 1. Load Artifacts
        print("Loading models and metadata...")
        with open('models/model_metadata.json', 'r') as f:
            metadata = json.load(f)
        
        feature_names = metadata['features']
        numerical_cols = metadata['numerical_features']
        
        scaler = joblib.load('models/scaler.joblib')
        rf_model = joblib.load('models/random_forest_model.joblib')
        xgb_model = XGBClassifier()
        xgb_model.load_model('models/xgboost_model.json')
        
        with open('models/balanced_profile.json', 'r') as f:
            balanced_profile = json.load(f)
            
        print("Models loaded.\n")
        output_str += "Models loaded.\n\n"
        
        # Define Test Cases
        test_cases = [
            {
                "description": "CASE 1: Low Risk (Small Amount, Day Time, Payment)",
                "amount": 25.0,
                "hour": 14, # 2 PM
                "type": "TransactionType_Payment",
                "location": "Location_London" # Assumed if exists
            },
            {
                "description": "CASE 2: High Risk (Large Amount, Late Night, Transfer)",
                "amount": 50000.0,
                "hour": 3, # 3 AM
                "type": "TransactionType_Transfer",
                "location": "Location_Russia" # Assumed if exists
            }
        ]
        
        for i, case in enumerate(test_cases):
            print(f"{case['description']}")
            output_str += f"{case['description']}\n"
            print(f"  Input: ${case['amount']} at Hour {case['hour']}")
            output_str += f"  Input: ${case['amount']} at Hour {case['hour']}\n"
            
            # Prepare Input Vector
            input_data = {feat: 0 for feat in feature_names}
            
            # Apply Balanced Profile Defaults for PCA
            for feat, val in balanced_profile.items():
                if feat in input_data:
                    input_data[feat] = val
            
            # derived features
            input_data['Amount_Log'] = np.log1p(case['amount'])
            input_data['Hour'] = case['hour']
            
            # One-Hot features
            # (Check if the specific feature exists in our training columns, otherwise ignore/unknown)
            for key in ['type', 'location']:
                val = case.get(key)
                if val and val in input_data:
                    input_data[val] = 1
                    
            # Create DataFrame
            df_input = pd.DataFrame([input_data])[feature_names]
            
            # Scale
            df_input[numerical_cols] = scaler.transform(df_input[numerical_cols])
            
            # Predict
            # Class 0 = Legit, Class 1 = Fraud
            rf_prob = rf_model.predict_proba(df_input)[0][1]
            xgb_prob = xgb_model.predict_proba(df_input)[0][1]
            avg_prob = (rf_prob + xgb_prob) / 2.0
            
            output_str += f"  Random Forest Fraud Probability: {rf_prob:.2%}\n"
            output_str += f"  XGBoost Fraud Probability:       {xgb_prob:.2%}\n"
            output_str += f"  > Combined Risk Score:           {avg_prob:.2%}\n"
            output_str += f"  > Prediction:                    {'FRAUD' if avg_prob > 0.5 else 'LEGIT'}\n"
            output_str += "-" * 50 + "\n"

        print(output_str)
        with open("demo_results.txt", "w", encoding="utf-8") as f:
            f.write(output_str)

    except Exception as e:
        print(f"Error running demo: {e}")

if __name__ == "__main__":
    run_demo()
