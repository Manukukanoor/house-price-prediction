"""
Data preprocessing, cleaning, and feature engineering for Customer Churn Prediction.
"""
import pandas as pd
import numpy as np

CATEGORICAL_COLS = [
    "gender", "contract_type", "internet_service", 
    "tech_support", "online_security", "paperless_billing", "payment_method"
]
NUMERIC_COLS = [
    "age", "tenure_months", "monthly_charges", "total_charges", "tech_support_calls"
]
TARGET_COL = "churn"

def load_raw_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    
    # 1. Drop duplicate rows
    before = len(df)
    df = df.drop_duplicates()
    print(f"Removed {before - len(df)} duplicate rows")
    
    # 2. Drop unique ID (not predictive)
    if "customer_id" in df.columns:
        df.drop(columns=["customer_id"], inplace=True)
        
    # 3. Impute online_security with mode
    if "online_security" in df.columns and df["online_security"].isna().any():
        mode_val = df["online_security"].mode()[0]
        df["online_security"] = df["online_security"].fillna(mode_val)
        
    # 4. Impute total_charges using tenure * monthly_charges
    if "total_charges" in df.columns and df["total_charges"].isna().any():
        impute_vals = df["monthly_charges"] * df["tenure_months"]
        df["total_charges"] = df["total_charges"].fillna(impute_vals)
        
    # 5. Type checking & sanitization
    df["age"] = df["age"].astype(int)
    df["tenure_months"] = df["tenure_months"].astype(int)
    df["tech_support_calls"] = df["tech_support_calls"].astype(int)
    
    # Basic sanity filters (e.g. tenure cannot be <= 0, monthly charges cannot be <= 0)
    df = df[df["tenure_months"] >= 1]
    df = df[df["monthly_charges"] > 0]
    
    return df.reset_index(drop=True)

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    
    # Derived feature 1: Average charge per tenure month (to check deviation from monthly charges)
    df["charges_ratio"] = df["total_charges"] / (df["tenure_months"] * df["monthly_charges"]).replace(0, 1)
    
    # Derived feature 2: High Customer Support Calls indicator
    df["is_high_support_calls"] = (df["tech_support_calls"] >= 3).astype(int)
    
    # Derived feature 3: Long term loyal customer indicator
    df["is_long_term_customer"] = (df["tenure_months"] >= 24).astype(int)
    
    # Derived feature 4: Value score (tenure * charges / age)
    df["customer_value_index"] = (df["tenure_months"] * df["monthly_charges"]) / (df["age"]).replace(0, 1)
    
    return df

def get_feature_target_split(df: pd.DataFrame):
    engineered_cols = [
        "charges_ratio", "is_high_support_calls", "is_long_term_customer", "customer_value_index"
    ]
    feature_cols = NUMERIC_COLS + CATEGORICAL_COLS + engineered_cols
    
    X = df[feature_cols]
    y = df[TARGET_COL]
    
    return X, y

def full_pipeline(raw_csv_path: str):
    df = load_raw_data(raw_csv_path)
    df = clean_data(df)
    df = engineer_features(df)
    X, y = get_feature_target_split(df)
    return df, X, y

if __name__ == "__main__":
    import os
    DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "churn_data.csv")
    df, X, y = full_pipeline(DATA_PATH)
    print("Preprocessed DataFrame shape:", df.shape)
    print("Features shape:", X.shape)
    print("Features data types:")
    print(X.dtypes)
