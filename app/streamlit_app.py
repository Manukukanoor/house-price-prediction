"""
Streamlit web app — Prediction Interface for the House Price Prediction System.

Run locally:
    streamlit run app/streamlit_app.py
"""
import os
import sys

import joblib
import pandas as pd
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "house_price_model.pkl")

CATEGORICAL_CHOICES = {
    "city": ["Bengaluru", "Mumbai", "Delhi", "Pune", "Hyderabad", "Chennai"],
    "locality_tier": ["Premium", "Mid-Range", "Affordable"],
    "property_type": ["Apartment", "Independent House", "Villa"],
    "furnishing": ["Unfurnished", "Semi-Furnished", "Furnished"],
    "facing": ["North", "South", "East", "West", "North-East", "South-West"],
}


@st.cache_resource
def load_model():
    bundle = joblib.load(MODEL_PATH)
    return bundle["pipeline"], bundle["model_name"], bundle["feature_columns"]


def engineer_single(row: dict) -> dict:
    row = dict(row)
    row["floor_ratio"] = row["floor_no"] / max(row["total_floors"], 1)
    row["bath_bed_ratio"] = row["bathrooms"] / max(row["bedrooms"], 1)
    row["is_new_property"] = int(row["age_years"] <= 3)
    row["is_close_to_center"] = int(row["distance_to_city_center_km"] <= 8)
    row["total_rooms"] = row["bedrooms"] + row["bathrooms"] + row["balconies"]
    return row


def main():
    st.set_page_config(page_title="House Price Prediction", page_icon="🏠", layout="centered")
    st.title("🏠 House Price Prediction System")
    st.caption("Predict residential property prices based on location and property attributes.")

    pipe, model_name, feature_cols = load_model()
    st.sidebar.markdown(f"**Model in use:** `{model_name}`")

    col1, col2 = st.columns(2)
    with col1:
        city = st.selectbox("City", CATEGORICAL_CHOICES["city"])
        locality_tier = st.selectbox("Locality Tier", CATEGORICAL_CHOICES["locality_tier"])
        property_type = st.selectbox("Property Type", CATEGORICAL_CHOICES["property_type"])
        area_sqft = st.number_input("Area (sqft)", min_value=200, max_value=10000, value=1200, step=50)
        bedrooms = st.slider("Bedrooms", 1, 6, 2)
        bathrooms = st.slider("Bathrooms", 1, 6, 2)
        balconies = st.slider("Balconies", 0, 4, 1)

    with col2:
        floor_no = st.number_input("Floor Number", min_value=0, max_value=60, value=3)
        total_floors = st.number_input("Total Floors in Building", min_value=1, max_value=60, value=10)
        age_years = st.slider("Property Age (years)", 0, 40, 5)
        furnishing = st.selectbox("Furnishing", CATEGORICAL_CHOICES["furnishing"])
        parking_spots = st.slider("Parking Spots", 0, 3, 1)
        facing = st.selectbox("Facing", CATEGORICAL_CHOICES["facing"])
        distance_to_city_center_km = st.number_input(
            "Distance to City Center (km)", min_value=0.0, max_value=60.0, value=8.0, step=0.5
        )

    if st.button("Predict Price", type="primary", use_container_width=True):
        raw_input = {
            "city": city,
            "locality_tier": locality_tier,
            "property_type": property_type,
            "area_sqft": area_sqft,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "balconies": balconies,
            "floor_no": floor_no,
            "total_floors": total_floors,
            "age_years": age_years,
            "furnishing": furnishing,
            "parking_spots": parking_spots,
            "facing": facing,
            "distance_to_city_center_km": distance_to_city_center_km,
        }
        full_row = engineer_single(raw_input)
        X = pd.DataFrame([full_row])[feature_cols]
        pred = float(pipe.predict(X)[0])

        st.success(f"### Estimated Price: ₹ {pred:,.2f} Lakhs")
        st.info(f"Approx. ₹ {pred * 100000:,.0f}")


if __name__ == "__main__":
    main()
