
"""
Simple test script to verify model loading and prediction logic automatically
without needing to launch the GUI.
"""
import joblib
import json
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
import sys

def test_pipeline():
    print("Testing Model Pipeline...")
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
        
        print("Models loaded successfully.")
        
        # 2. Create Dummy Input
        # Simulate a transaction
        input_data = {feat: 0 for feat in feature_names}
        input_data['Amount_Log'] = np.log1p(100.0) # $100
        input_data['Hour'] = 14 # 2 PM
        
        # Simulate "TransactionType_Transfer" if it exists
        for f in feature_names:
            if "Transfer" in f:
                input_data[f] = 1
                break
                
        df_input = pd.DataFrame([input_data])[feature_names]
        
        # 3. Scale
        df_input[num_cols] = scaler.transform(df_input[num_cols])
        
        # 4. Predict
        rf_pred = rf_model.predict_proba(df_input)
        xgb_pred = xgb_model.predict_proba(df_input)
        
        print(f"Random Forest Prediction: {rf_pred[0]}")
        print(f"XGBoost Prediction: {xgb_pred[0]}")
        print("Pipeline verification PASSED.")
        
    except Exception as e:
        print(f"Pipeline verification FAILED: {e}")
        sys.exit(1)

if __name__ == "__main__":
    test_pipeline()
