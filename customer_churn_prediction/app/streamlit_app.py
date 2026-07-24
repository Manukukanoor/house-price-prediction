"""
Streamlit Web Application for the Customer Churn Prediction and Retention System.
"""
import os
import sys
import pandas as pd
import numpy as np
import streamlit as st
import joblib

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from predict import engineer_single, get_retention_tips, MODEL_PATH

# Set page config
st.set_page_config(
    page_title="Customer Churn & Retention Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.8rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.5rem;
    }
    .subtitle {
        font-size: 1.2rem;
        color: #4B5563;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #F3F4F6;
        padding: 1.5rem;
        border-radius: 0.5rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
        margin-bottom: 1.5rem;
    }
    .risk-high {
        color: #DC2626;
        font-weight: bold;
    }
    .risk-medium {
        color: #D97706;
        font-weight: bold;
    }
    .risk-low {
        color: #059669;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_cached_model():
    if not os.path.exists(MODEL_PATH):
        return None, None
    bundle = joblib.load(MODEL_PATH)
    return bundle["pipeline"], bundle["feature_columns"]

def main():
    st.markdown('<div class="main-title">📊 Customer Churn Prediction & Retention Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Evaluate customer churn probability, analyze risk factors, and get automated retention recommendations.</div>', unsafe_allow_html=True)
    
    pipe, feature_cols = load_cached_model()
    
    if pipe is None:
        st.error(f"### Trained model bundle not found at `{MODEL_PATH}`.")
        st.info("Please run the model training script to generate the model: `python customer_churn_prediction/src/train_model.py`")
        return
        
    # Layout: Sidebar for inputs, main page for results
    st.sidebar.header("👤 Customer Demographics & Account Info")
    
    age = st.sidebar.slider("Age", 18, 80, 35)
    gender = st.sidebar.selectbox("Gender", ["Female", "Male"])
    tenure_months = st.sidebar.slider("Tenure (Months)", 1, 72, 12)
    contract_type = st.sidebar.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    paperless_billing = st.sidebar.selectbox("Paperless Billing", ["Yes", "No"])
    payment_method = st.sidebar.selectbox(
        "Payment Method", 
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"]
    )
    
    st.sidebar.header("🌐 Services & Charges")
    internet_service = st.sidebar.selectbox("Internet Service Provider", ["Fiber optic", "DSL", "No"])
    
    if internet_service == "No":
        tech_support = "No internet service"
        online_security = "No internet service"
    else:
        tech_support = st.sidebar.selectbox("Tech Support Add-on", ["No", "Yes"])
        online_security = st.sidebar.selectbox("Online Security Add-on", ["No", "Yes"])
        
    monthly_charges = st.sidebar.slider("Monthly Charges ($)", 18.0, 120.0, 75.0)
    
    # Auto-calculate total charges suggestion
    suggested_total = round(monthly_charges * tenure_months, 2)
    total_charges = st.sidebar.number_input("Total Charges ($)", min_value=18.0, value=float(suggested_total))
    
    tech_support_calls = st.sidebar.slider("Tech Support / Customer Service Calls", 0, 9, 1)
    
    # Create input dictionary
    raw_input = {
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
    
    # Make Prediction
    full_row = engineer_single(raw_input)
    X = pd.DataFrame([full_row])[feature_cols]
    
    # Get model prediction and probability
    prob = float(pipe.predict_proba(X)[0, 1])
    pred = int(pipe.predict(X)[0])
    
    # Main Dashboard layout
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("🎯 Risk Score Assessment")
        
        # Color code risk based on probability
        if prob >= 0.65:
            risk_class = "risk-high"
            risk_label = "HIGH RISK OF CHURN"
            risk_color = "red"
            st.error(f"### {risk_label}")
        elif prob >= 0.30:
            risk_class = "risk-medium"
            risk_label = "MODERATE RISK"
            risk_color = "orange"
            st.warning(f"### {risk_label}")
        else:
            risk_class = "risk-low"
            risk_label = "LOW RISK (LOYAL/STABLE)"
            risk_color = "green"
            st.success(f"### {risk_label}")
            
        st.markdown(f"#### Customer Churn Probability: <span class='{risk_class}' style='font-size: 2rem;'>{prob * 100:.1f}%</span>", unsafe_allow_html=True)
        st.progress(prob)
        
        # Risk factors table
        st.markdown("#### 🔍 Primary Risk Factors Detected")
        factors = []
        if contract_type == "Month-to-month":
            factors.append(("Month-to-month Contract", "High", "Contract offers no lock-in; very easy for customer to exit."))
        if tech_support_calls >= 3:
            factors.append((f"High Support Volume ({tech_support_calls} calls)", "High", "Customer is experiencing repeated technical or billing issues."))
        if internet_service == "Fiber optic" and tech_support == "No":
            factors.append(("Fiber optic without Tech Support", "Medium", "High-speed line with no support channel increases frustration risk."))
        if payment_method == "Electronic check":
            factors.append(("Electronic Check Payment", "Low", "Electronic checks historically correlate with higher transaction failure or manual action."))
            
        if len(factors) == 0:
            st.write("✅ No critical risk factors detected. Customer has stable, low-risk account configurations.")
        else:
            factors_df = pd.DataFrame(factors, columns=["Risk Factor", "Impact", "Details"])
            st.table(factors_df)
            
    with col2:
        st.subheader("📋 Actionable Retention Playbook")
        tips = get_retention_tips(prob, contract_type, tech_support_calls, tech_support)
        
        for tip in tips:
            if "[CRITICAL]" in tip:
                st.error(tip.replace("[CRITICAL] ", ""))
            elif "[WARNING]" in tip:
                st.warning(tip.replace("[WARNING] ", ""))
            else:
                st.info(tip)
                
        # Interactive discount simulation
        st.markdown("#### 💸 Retention Offer Simulator")
        st.write("Simulate changing the contract type or adding services to see how it affects the churn risk:")
        
        sim_contract = st.selectbox("Simulate Contract Upgrade", [contract_type, "One year", "Two year"], index=0)
        sim_support = st.selectbox("Simulate Tech Support Add-on", [tech_support, "Yes"], index=0)
        
        sim_input = raw_input.copy()
        sim_input["contract_type"] = sim_contract
        sim_input["tech_support"] = sim_support
        
        sim_row = engineer_single(sim_input)
        sim_X = pd.DataFrame([sim_row])[feature_cols]
        sim_prob = float(pipe.predict_proba(sim_X)[0, 1])
        
        reduction = (prob - sim_prob) * 100
        if reduction > 0.1:
            st.success(f"🎉 Upgrading contract/services reduces churn probability to **{sim_prob*100:.1f}%** (a reduction of **{reduction:.1f}%**!)")
        else:
            st.write("Select a contract or service upgrade to calculate the risk reduction.")

    # Lower section: Model Metrics & Explanations
    st.markdown("---")
    tab1, tab2 = st.tabs(["📉 Model Performance & Reference Metrics", "👤 Customer Demographics Snapshot"])
    
    with tab1:
        st.subheader("Model Evaluation Report Details")
        metrics_file = os.path.join(os.path.dirname(__file__), "..", "models", "metrics.json")
        if os.path.exists(metrics_file):
            with open(metrics_file, "r") as f:
                import json
                metrics = json.load(f)
            st.write("We compared Logistic Regression, Random Forest, and Gradient Boosting Classifiers using 5-fold cross-validation:")
            st.dataframe(pd.DataFrame(metrics).T)
        else:
            st.info("Performance report metrics are available in the repository root directory as `performance_report.md`.")
            
    with tab2:
        st.subheader("Selected Profile Details")
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.metric("Customer Age", f"{age} years")
            st.metric("Billing Charge", f"${monthly_charges}/mo")
        with col_b:
            st.metric("Tenure Length", f"{tenure_months} months")
            st.metric("Total Billings", f"${total_charges}")
        with col_c:
            st.metric("Internet Type", internet_service)
            st.metric("Support Calls", f"{tech_support_calls} calls")

if __name__ == "__main__":
    main()
