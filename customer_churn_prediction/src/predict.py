"""
Command-line interface and interactive mode for making customer churn risk predictions.
"""
import os
import argparse
import pandas as pd
import joblib

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "churn_model.pkl")

def engineer_single(raw_input: dict) -> dict:
    engineered = raw_input.copy()
    
    # Extract numerical features
    tenure = int(raw_input["tenure_months"])
    monthly = float(raw_input["monthly_charges"])
    total = float(raw_input["total_charges"])
    calls = int(raw_input["tech_support_calls"])
    age = int(raw_input["age"])
    
    # Calculate engineered features
    denom = tenure * monthly
    engineered["charges_ratio"] = total / denom if denom != 0 else 1.0
    engineered["is_high_support_calls"] = 1 if calls >= 3 else 0
    engineered["is_long_term_customer"] = 1 if tenure >= 24 else 0
    engineered["customer_value_index"] = (tenure * monthly) / age if age != 0 else 1.0
    
    return engineered

def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Please run train_model.py first.")
    
    bundle = joblib.load(MODEL_PATH)
    return bundle["pipeline"], bundle["feature_columns"]

def predict_risk(raw_input: dict) -> tuple[int, float]:
    pipe, feature_cols = load_model()
    
    full_row = engineer_single(raw_input)
    X = pd.DataFrame([full_row])[feature_cols]
    
    prob = float(pipe.predict_proba(X)[0, 1])
    pred = int(pipe.predict(X)[0])
    
    return pred, prob

def get_retention_tips(prob: float, contract: str, calls: int, support: str) -> list[str]:
    tips = []
    if prob < 0.30:
        tips.append("Customer is stable. Maintain standard communication and quality of service.")
    else:
        if prob >= 0.65:
            tips.append("[CRITICAL] High churn risk! Schedule a proactive outreach callback immediately.")
        else:
            tips.append("[WARNING] Moderate risk. Monitor usage and check satisfaction.")
            
        if contract == "Month-to-month":
            tips.append("Offer a discount to upgrade to a 1-Year or 2-Year annual contract.")
        if calls >= 3:
            tips.append(f"Customer has made {calls} support calls. Escalate open tickets to senior support agents.")
        if support == "No" or support == "No internet service":
            tips.append("Recommend signing up for the Tech Support add-on (usually reduces frustration/churn).")
            
    return tips

def interactive_input() -> dict:
    print("\n--- Enter Customer Details for Churn Risk Assessment ---")
    
    age = int(input("Age (18-80): ") or 35)
    gender = input("Gender (Male/Female): ") or "Female"
    tenure_months = int(input("Tenure in Months (1-72): ") or 12)
    contract_type = input("Contract Type (Month-to-month/One year/Two year): ") or "Month-to-month"
    internet_service = input("Internet Service (Fiber optic/DSL/No): ") or "Fiber optic"
    tech_support = input("Tech Support Add-on (Yes/No/No internet service): ") or "No"
    online_security = input("Online Security Add-on (Yes/No/No internet service): ") or "No"
    paperless_billing = input("Paperless Billing (Yes/No): ") or "Yes"
    payment_method = input("Payment Method (Electronic check/Mailed check/Bank transfer/Credit card): ") or "Electronic check"
    monthly_charges = float(input("Monthly Charges (USD): ") or 75.0)
    total_charges = float(input("Total Charges (USD, press Enter to auto-calculate): ") or -1)
    if total_charges < 0:
        total_charges = monthly_charges * tenure_months
        
    tech_support_calls = int(input("Tech Support Calls (0-9): ") or 1)
    
    return {
        "age": age,
        "gender": gender,
        "tenure_months": tenure_months,
        "contract_type": contract_type,
        "internet_service": internet_service,
        "tech_support": tech_support,
        "online_security": online_security,
        "paperless_billing": paperless_billing,
        "payment_method": payment_method,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "tech_support_calls": tech_support_calls
    }

def main():
    parser = argparse.ArgumentParser(description="Predict customer churn risk and score.")
    parser.add_argument("--age", type=int, default=None)
    parser.add_argument("--gender", type=str, default=None)
    parser.add_argument("--tenure_months", type=int, default=None)
    parser.add_argument("--contract_type", type=str, default=None)
    parser.add_argument("--internet_service", type=str, default=None)
    parser.add_argument("--tech_support", type=str, default=None)
    parser.add_argument("--online_security", type=str, default=None)
    parser.add_argument("--paperless_billing", type=str, default=None)
    parser.add_argument("--payment_method", type=str, default=None)
    parser.add_argument("--monthly_charges", type=float, default=None)
    parser.add_argument("--total_charges", type=float, default=None)
    parser.add_argument("--tech_support_calls", type=int, default=None)
    
    args = parser.parse_args()
    
    # Check if any CLI arg is provided; if not, enter interactive mode
    if args.age is None:
        raw_input = interactive_input()
    else:
        total_ch = args.total_charges
        if total_ch is None:
            total_ch = args.monthly_charges * args.tenure_months
            
        raw_input = {
            "age": args.age,
            "gender": args.gender,
            "tenure_months": args.tenure_months,
            "contract_type": args.contract_type,
            "internet_service": args.internet_service,
            "tech_support": args.tech_support,
            "online_security": args.online_security,
            "paperless_billing": args.paperless_billing,
            "payment_method": args.payment_method,
            "monthly_charges": args.monthly_charges,
            "total_charges": total_ch,
            "tech_support_calls": args.tech_support_calls
        }
        
    pred, prob = predict_risk(raw_input)
    
    status = "CHURNED / HIGH RISK" if pred == 1 else "ACTIVE / RETAINED"
    risk_level = "HIGH" if prob >= 0.65 else ("MEDIUM" if prob >= 0.30 else "LOW")
    
    print(f"\n==========================================")
    print(f"       CHURN RISK ASSESSMENT REPORT       ")
    print(f"==========================================")
    print(f"Churn Risk Score (Probability): {prob * 100:.1f}%")
    print(f"Risk Category:                  {risk_level}")
    print(f"Classification Prediction:     {status}")
    print(f"------------------------------------------")
    print("Actionable Retention Recommendations:")
    tips = get_retention_tips(prob, raw_input["contract_type"], raw_input["tech_support_calls"], raw_input["tech_support"])
    for tip in tips:
        print(f" - {tip}")
    print(f"==========================================\n")

if __name__ == "__main__":
    main()
