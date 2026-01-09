
import sys
import json
import joblib
import numpy as np
import pandas as pd
from PyQt5.QtWidgets import (QApplication, QWidget, QVBoxLayout, QFormLayout, 
                             QLineEdit, QComboBox, QPushButton, QLabel, 
                             QSpinBox, QMessageBox, QGroupBox)
from PyQt5.QtCore import Qt
from xgboost import XGBClassifier

class FraudDetectionApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Fraud Detection System")
        self.setGeometry(100, 100, 500, 600)
        
        # Load artifacts
        self.load_artifacts()
        
        # Load Stylesheet
        with open("styles.qss", "r") as f:
            self.setStyleSheet(f.read())
        
        # UI Setup
        self.init_ui()
        
    def load_artifacts(self):
        # ... (keep existing)
        try:
            # 1. Metadata
            with open('models/model_metadata.json', 'r') as f:
                self.metadata = json.load(f)
            # ... (rest of loading)
            self.model_features = self.metadata['features']
            self.numerical_cols = self.metadata['numerical_features']
            
            # 2. Scaler
            self.scaler = joblib.load('models/scaler.joblib')
            
            # 3. Random Forest
            self.rf_model = joblib.load('models/random_forest_model.joblib')
            
            # 4. XGBoost
            self.xgb_model = XGBClassifier()
            self.xgb_model.load_model('models/xgboost_model.json')
            
            # 5. Balanced Profile
            with open('models/balanced_profile.json', 'r') as f:
                self.balanced_profile = json.load(f)
                
            # 6. Legit Profile (for blending)
            with open('models/legit_profile.json', 'r') as f:
                self.legit_profile = json.load(f)
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load models: {str(e)}\nPlease run train_models.py first.")
            sys.exit(1)
            
    def init_ui(self):
        layout = QVBoxLayout()
        layout.setContentsMargins(30, 30, 30, 30)
        layout.setSpacing(20)
        
        # --- Header ---
        header = QLabel("Fraud Detection System")
        header.setObjectName("Header")
        header.setAlignment(Qt.AlignCenter)
        layout.addWidget(header)
        
        # --- Inputs ---
        input_group = QGroupBox("Transaction Details")
        form_layout = QFormLayout()
        form_layout.setVerticalSpacing(15)
        form_layout.setHorizontalSpacing(20)
        
        # Amount
        self.amount_input = QLineEdit()
        self.amount_input.setPlaceholderText("e.g. 500.00")
        form_layout.addRow("Amount ($):", self.amount_input)
        
        # Hour
        self.hour_input = QSpinBox()
        self.hour_input.setRange(0, 23)
        self.hour_input.setValue(14)
        self.hour_input.setSuffix(":00")
        form_layout.addRow("Time of Day:", self.hour_input)
        
        # Transaction Type
        self.type_input = QComboBox()
        self.populate_combo(self.type_input, "TransactionType_")
        form_layout.addRow("Type:", self.type_input)
        
        # Location
        self.location_input = QComboBox()
        self.populate_combo(self.location_input, "Location_")
        form_layout.addRow("Location:", self.location_input)
        
        input_group.setLayout(form_layout)
        layout.addWidget(input_group)
        
        # --- Process Button ---
        self.predict_btn = QPushButton("Analyze Transaction")
        self.predict_btn.setStyleSheet("background-color: #007bff; color: white; font-weight: bold; padding: 10px;")
        self.predict_btn.clicked.connect(self.predict_fraud)
        layout.addWidget(self.predict_btn)
        
        # --- Results ---
        self.result_label = QLabel("")
        self.result_label.setObjectName("Result")
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setWordWrap(True)
        self.result_label.setMinimumHeight(150)
        layout.addWidget(self.result_label)
        
        layout.addStretch()
        self.setLayout(layout)
        
    def populate_combo(self, combo, prefix):
        # Extract unique values from the one-hot encoded feature names
        values = set()
        for feat in self.model_features:
            if feat.startswith(prefix):
                val = feat.replace(prefix, "")
                values.add(val)
        
        # Add "Unknown" or standard options if list is empty (fallback)
        if not values:
            values = {"Purchase", "Transfer", "Cash_Out", "Debit", "Payment"} if "Type" in prefix else {"New York", "London", "Online", "Unknown"}
            
        # Ensure dropped reference categories are present
        if "Type" in prefix:
            values.add("purchase") 
        if "Location" in prefix:
            values.add("Chicago")
            
        combo.addItems(sorted(list(values)))

    def get_blended_profile(self, amount, hour, trans_type):
        """
        Dynamically blends the Legit and Balanced profiles based on:
        1. Amount (Larger = More Scrutiny/Neutrality)
        2. Time (Night = More Scrutiny)
        3. Type (Transfer/CashOut = More Scrutiny)
        """
        # 1. Amount Weight
        low_thresh = 100.0
        high_thresh = 5000.0
        if amount <= low_thresh:
            w_amt = 0.0
        elif amount >= high_thresh:
            w_amt = 1.0
        else:
            w_amt = (amount - low_thresh) / (high_thresh - low_thresh)
            
        # 2. Time Penalty (Night = Risky)
        # Night is roughly 23pm to 6am
        w_time = 0.5 if (hour < 6 or hour > 22) else 0.0
        
        # 3. Type Penalty (Transfer/CashOut = Risky)
        # Check if type string contains Transfer or Cash_Out
        w_type = 0.5 if ("Transfer" in trans_type or "Cash_Out" in trans_type) else 0.0
        
        # Total Weight (Capped at 1.0)
        # If any suspicious flag is raised, we push towards Neutral (Balanced) profile
        weight = min(1.0, w_amt + w_time + w_type)
            
        # Blend
        blended = {}
        for feat in self.model_features:
            val_legit = self.legit_profile.get(feat, 0)
            val_bal = self.balanced_profile.get(feat, 0)
            blended[feat] = (val_bal * weight) + (val_legit * (1.0 - weight))
            
        return blended
        
    def predict_fraud(self):
        try:
            # 1. Gather Input
            amount_str = self.amount_input.text()
            if not amount_str:
                raise ValueError("Amount is required.")
            amount = float(amount_str)
            
            hour = self.hour_input.value()
            
            trans_type = self.type_input.currentText()
            location = self.location_input.currentText()
            
            # 2. Build DataFrame row
            # Start with basic data
            # Note: We construct the raw df first to apply same logic or build input features directly
            
            # Logic: We need to match the 'X_encoded' structure.
            # Create a dict with the DYNAMIC BLENDED PROFILE defaults
            input_data = {feat: 0 for feat in self.model_features}
            
            # Get blended V1-V28 based on context sensitivity
            blended_profile = self.get_blended_profile(amount, hour, trans_type)
            
            for feat, val in blended_profile.items():
                if feat in input_data:
                    input_data[feat] = val
                    
            # Set One-Hot values
            type_col = f"TransactionType_{trans_type}"
            if type_col in input_data:
                input_data[type_col] = 1
                
            loc_col = f"Location_{location}"
            if loc_col in input_data:
                input_data[loc_col] = 1
            
            # Set Derived/Numerical Features
            # Amount_Log
            input_data['Amount_Log'] = np.log1p(amount)
            
            # Hour
            input_data['Hour'] = hour
            
            # V1-V28 are 0 by default (initialized above)
            
            # Convert to DataFrame (1 row)
            # Ensure order matches model_features
            df_input = pd.DataFrame([input_data])[self.model_features]
            
            # 3. Scale Numerical Columns
            df_input[self.numerical_cols] = self.scaler.transform(df_input[self.numerical_cols])
            
            # 4. Predict
            # Random Forest
            rf_prob = self.rf_model.predict_proba(df_input)[0][1] # Probability of Class 1 (Fraud)
            
            # XGBoost
            xgb_prob = self.xgb_model.predict_proba(df_input)[0][1]
            
            # Average Probability
            avg_prob = (rf_prob + xgb_prob) / 2.0
            
            # Threshold (0.5)
            is_fraud = avg_prob > 0.5
            
            # Display
            self.display_result(is_fraud, rf_prob, xgb_prob)
            
        except ValueError as e:
            QMessageBox.warning(self, "Input Error", str(e))
        except Exception as e:
            QMessageBox.critical(self, "Processing Error", f"An error occurred: {str(e)}")
            
    def display_result(self, is_fraud, rf_prob, xgb_prob):
        color = "#f38ba8" if is_fraud else "#a6e3a1" # Red/Green pastel
        status = "FRAUDULENT" if is_fraud else "LEGITIMATE"
        
        text = f"""
        <html>
            <h2 style='color: {color}; font-size: 24px; margin-bottom: 10px;'>{status}</h2>
            <p style='font-size: 18px; color: #cdd6f4;'>Risk Score: <b>{((rf_prob + xgb_prob)/2):.2%}</b></p>
            <hr style='border: 1px solid #45475a;'>
            <table style='width: 100%; font-size: 14px; color: #bac2de;'>
                <tr><td>Random Forest:</td><td style='text-align: right;'>{rf_prob:.2%}</td></tr>
                <tr><td>XGBoost:</td><td style='text-align: right;'>{xgb_prob:.2%}</td></tr>
            </table>
        </html>
        """
        self.result_label.setText(text)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = FraudDetectionApp()
    window.show()
    sys.exit(app.exec_())
