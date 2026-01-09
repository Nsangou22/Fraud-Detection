
import pandas as pd
import numpy as np
import joblib
import json
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

def train_and_save():
    print("Loading datasets...")
    # Load Datasets
    # df_1 is synthetic, df_2 is European PCA
    df_1 = pd.read_csv('Data/credit_card_fraud_dataset.csv')
    df_2 = pd.read_csv('Data/creditcard.csv')

    # --- Preprocessing df_1 ---
    print("Preprocessing df_1...")
    df_1["TransactionDate"] = pd.to_datetime(df_1["TransactionDate"], errors="coerce")
    df_1["TransactionType"] = df_1["TransactionType"].astype("category")
    df_1["Location"] = df_1["Location"].astype("category")
    
    # --- Preprocessing df_2 ---
    print("Preprocessing df_2...")
    df_2 = df_2.rename(columns={"Class": "IsFraud"})
    
    # --- Integration ---
    print("Concatenating datasets...")
    # Add temporary source columns to separate if needed, but notebook concats directly
    # Note: df_2 has Time, V1-V28, Amount, IsFraud
    # df_1 has TransactionID, Date, Amount, MerchantID, Type, Location, IsFraud
    
    # To concat properly, we treat missing columns as NaN
    df = pd.concat([df_1, df_2], axis=0, ignore_index=True)
    
    # --- Feature Engineering & Harmonization ---
    print("Feature Engineering...")
    
    # 1. Impute V1-V28 with 0 for df_1 rows (where they are NaN)
    # The notebook imputation logic:
    pca_columns = [f'V{i}' for i in range(1, 29)]
    for col in pca_columns:
        df[col] = df[col].fillna(0)
        
    # 2. Create Unified 'Hour' feature
    # Extract from TransactionDate (df_1)
    df["Hour_from_Date"] = df["TransactionDate"].dt.hour
    
    # Extract from Time (df_2) - Time is seconds elapsed
    # Notebook logic: (Time // 3600) % 24
    df["Hour_from_Time"] = (df["Time"] // 3600) % 24
    
    # Combine
    df["Hour"] = df["Hour_from_Date"].fillna(df["Hour_from_Time"])
    df["Hour"] = df["Hour"].astype(int)
    
    # 3. Log Transform Amount
    # Notebook: np.log1p(df['Amount'])
    # Need to handle Amount column unified. df_1 and df_2 both have 'Amount'
    df["Amount"] = df["Amount"].astype(float)
    df["Amount_Log"] = np.log1p(df["Amount"])
    
    # 4. Fill Categorical NaNs (for df_2 which lacks Type/Location)
    # The notebook imputes "Unknown" for TransactionType, Location
    df["TransactionType"] = df["TransactionType"].cat.add_categories("Unknown").fillna("Unknown")
    df["Location"] = df["Location"].cat.add_categories("Unknown").fillna("Unknown")
    
    # (Old Legit Profile extraction removed)
    
    # --- Prepare for Training ---
    print("Preparing features...")
    # Drop columns not used
    # Notebook drops: IsFraud (target), TransactionID, MerchantID, DatasetSource (if exists), Amount, Date cols
    drop_cols = ['IsFraud', 'TransactionID', 'MerchantID', 'TransactionDate', 'Time', 
                 'Hour_from_Date', 'Hour_from_Time', 'Amount']
    
    # Filter only columns that exist
    drop_cols = [c for c in drop_cols if c in df.columns]
    
    X = df.drop(columns=drop_cols)
    y = df['IsFraud']
    
    # One-Hot Encoding
    # pd.get_dummies on TransactionType, Location
    print("One-Hot Encoding...")
    X_encoded = pd.get_dummies(X, columns=['TransactionType', 'Location'], drop_first=True, dtype=int)
    
    # Save the column names for the App to align inputs
    feature_names = list(X_encoded.columns)
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=0.2, stratify=y, random_state=42
    )
    
    # --- Undersampling Training Data ---
    print("Balancing training data...")
    # Combine X_train, y_train temporarily
    train_combined = X_train.copy()
    train_combined['IsFraud'] = y_train
    
    fraud_df = train_combined[train_combined['IsFraud'] == 1]
    legit_df = train_combined[train_combined['IsFraud'] == 0]
    
    # Sample legit to match fraud count
    legit_balanced = legit_df.sample(n=len(fraud_df), random_state=42)
    train_balanced = pd.concat([fraud_df, legit_balanced]).sample(frac=1, random_state=42)
    
    X_train_bal = train_balanced.drop(columns=['IsFraud'])
    y_train_bal = train_balanced['IsFraud']
    
    # --- Extract Balanced Profile (Neutral Decision Boundary) ---
    print("Extracting Balanced PCA Profile from X_train_bal...")
    # We use the median of the BALANCED training set.
    # This represents the "center" of the model's decision space (50/50 split).
    # Using this as default puts the hidden features in a state of maximum uncertainty,
    # forcing the model to rely on the user-provided visible features (Amount, Type, etc).
    balanced_profile = {}
    
    for i in range(1, 29):
        col = f'V{i}'
        # X_train_bal is already scaled? No, scaling happens after.
        # Wait, X_train_bal is 'train_balanced'.
        # We need the UN-SCALED median to save, because the App scales inputs.
        # train_balanced contains the unscaled balanced features.
        median_val = train_balanced[col].median()
        balanced_profile[col] = float(median_val)
        
    # --- Scaling ---
    print("Scaling...")
    numerical_cols = pca_columns + ['Amount_Log', 'Hour']
    scaler = RobustScaler()
    scaler.fit(X_train_bal[numerical_cols])
    
    X_train_bal[numerical_cols] = scaler.transform(X_train_bal[numerical_cols])
    # Note: We technically don't need to scale X_test for saving, but good practice if we were evaluating
    
    # --- Model Training ---
    print(f"Training XGBoost on {X_train_bal.shape} samples...")
    xgb = XGBClassifier(eval_metric='logloss')
    xgb.fit(X_train_bal, y_train_bal)
    
    print("Training Random Forest...")
    # Parameters from notebook
    rand_clf = RandomForestClassifier(
        criterion='entropy', 
        max_depth=10, 
        max_features='sqrt', 
        min_samples_leaf=1, 
        min_samples_split=3, 
        n_estimators=140,
        random_state=42
    )
    rand_clf.fit(X_train_bal, y_train_bal)
    
    # --- Saving Artifacts ---
    print("Saving artifacts to 'models/' directory...")
    os.makedirs('models', exist_ok=True)
    
    # 1. Scaler
    joblib.dump(scaler, 'models/scaler.joblib')
    
    # 2. XGBoost
    xgb.save_model('models/xgboost_model.json')
    
    # 3. Random Forest
    joblib.dump(rand_clf, 'models/random_forest_model.joblib')
    
    # 4. Feature Columns list
    # Important: store 'numerical_cols' list too so we know which to scale
    artifacts = {
        'features': feature_names,
        'numerical_features': numerical_cols
    }
    with open('models/model_metadata.json', 'w') as f:
        json.dump(artifacts, f)
        
    # 5. Balanced Profile
    with open('models/balanced_profile.json', 'w') as f:
        json.dump(balanced_profile, f)
        
    print("Training Complete. Artifacts saved.")

if __name__ == "__main__":
    train_and_save()
