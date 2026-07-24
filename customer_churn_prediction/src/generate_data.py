"""
Generates a realistic synthetic customer churn dataset for the
Customer Churn Prediction System.
"""
import os
import numpy as np
import pandas as pd

RNG = np.random.default_rng(101)
N = 3500

contract_types = ["Month-to-month", "One year", "Two year"]
internet_services = ["Fiber optic", "DSL", "No"]
payment_methods = ["Electronic check", "Mailed check", "Bank transfer", "Credit card"]
genders = ["Female", "Male"]
yes_no = ["Yes", "No"]

def generate():
    gender = RNG.choice(genders, size=N)
    age = RNG.integers(18, 80, size=N)
    tenure_months = RNG.integers(1, 72, size=N)
    
    contract_type = RNG.choice(contract_types, size=N, p=[0.55, 0.20, 0.25])
    internet_service = RNG.choice(internet_services, size=N, p=[0.45, 0.35, 0.20])
    
    # Tech support / Online security depend on internet service
    tech_support = []
    online_security = []
    for service in internet_service:
        if service == "No":
            tech_support.append("No internet service")
            online_security.append("No internet service")
        else:
            tech_support.append(RNG.choice(yes_no, p=[0.35, 0.65]))
            online_security.append(RNG.choice(yes_no, p=[0.30, 0.70]))
            
    tech_support = np.array(tech_support)
    online_security = np.array(online_security)
    
    paperless_billing = RNG.choice(yes_no, size=N, p=[0.60, 0.40])
    payment_method = RNG.choice(payment_methods, size=N, p=[0.35, 0.25, 0.20, 0.20])
    
    # Monthly charges depend on internet service + options + noise
    base_charge = 20.0
    charges = []
    for service, ts, os_val in zip(internet_service, tech_support, online_security):
        c = base_charge
        if service == "Fiber optic":
            c += 50.0
        elif service == "DSL":
            c += 25.0
        
        if ts == "Yes":
            c += 8.0
        if os_val == "Yes":
            c += 7.0
            
        c += RNG.normal(0, 5)
        charges.append(np.round(np.clip(c, 18.0, 120.0), 2))
        
    monthly_charges = np.array(charges)
    total_charges = np.round(monthly_charges * tenure_months + RNG.normal(0, 30, size=N), 2)
    # Ensure total charges is at least monthly charges
    total_charges = np.maximum(total_charges, monthly_charges)
    
    # Tech support calls (number of customer calls)
    # Customers on month-to-month contracts or fiber optic might have more calls
    calls = []
    for contract, service in zip(contract_type, internet_service):
        lam = 1.2
        if contract == "Month-to-month":
            lam += 0.8
        if service == "Fiber optic":
            lam += 0.5
        calls.append(RNG.poisson(lam))
        
    tech_support_calls = np.clip(np.array(calls), 0, 9)
    
    # --- Churn Logit Function ---
    # Coefficients matching realistic behavior
    logit = (
        -1.8
        - 0.04 * tenure_months
        + 0.008 * monthly_charges
        + 1.2 * (contract_type == "Month-to-month")
        - 0.6 * (contract_type == "Two year")
        + 0.6 * (internet_service == "Fiber optic")
        - 0.5 * (tech_support == "Yes")
        - 0.4 * (online_security == "Yes")
        + 0.45 * tech_support_calls
        + 0.3 * (payment_method == "Electronic check")
        + 0.01 * (age - 40)
    )
    
    prob = 1.0 / (1.0 + np.exp(-logit))
    churn = (RNG.uniform(0, 1, size=N) < prob).astype(int)
    
    # Generate customer IDs
    customer_ids = [f"{RNG.integers(1000, 9999)}-{RNG.choice(list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'), size=5)}" for _ in range(N)]
    # Make sure unique
    df = pd.DataFrame({
        "customer_id": customer_ids,
        "gender": gender,
        "age": age,
        "tenure_months": tenure_months,
        "contract_type": contract_type,
        "internet_service": internet_service,
        "tech_support": tech_support,
        "online_security": online_security,
        "paperless_billing": paperless_billing,
        "payment_method": payment_method,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "tech_support_calls": tech_support_calls,
        "churn": churn
    })
    
    # Inject 1.5% missing values in online_security and total_charges for cleaning practice
    for col in ["online_security", "total_charges"]:
        idx = RNG.choice(N, size=int(N * 0.015), replace=False)
        df.loc[idx, col] = np.nan
        
    # Inject a few duplicate rows
    dup_idx = RNG.choice(N, size=20, replace=False)
    df = pd.concat([df, df.loc[dup_idx]], ignore_index=True)
    
    return df

if __name__ == "__main__":
    df = generate()
    out_path = os.path.join(os.path.dirname(__file__), "..", "data", "churn_data.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    print("Data generated shape:", df.shape)
    print("Churn rate:", np.round(df["churn"].mean() * 100, 2), "%")
    print("Missing values:")
    print(df.isna().sum())
