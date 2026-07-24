"""
Command-line prediction interface for the House Price Prediction System.

Usage:
    python predict.py --city Bengaluru --locality_tier Premium \
        --property_type Apartment --area_sqft 1450 --bedrooms 3 \
        --bathrooms 2 --balconies 2 --floor_no 5 --total_floors 12 \
        --age_years 4 --furnishing Semi-Furnished --parking_spots 1 \
        --facing North --distance_to_city_center_km 6.5

Or run without arguments for an interactive prompt.
"""
import argparse
import sys
import os

import joblib
import pandas as pd

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "house_price_model.pkl")

CATEGORICAL_CHOICES = {
    "city": ["Bengaluru", "Mumbai", "Delhi", "Pune", "Hyderabad", "Chennai"],
    "locality_tier": ["Premium", "Mid-Range", "Affordable"],
    "property_type": ["Apartment", "Independent House", "Villa"],
    "furnishing": ["Unfurnished", "Semi-Furnished", "Furnished"],
    "facing": ["North", "South", "East", "West", "North-East", "South-West"],
}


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


def predict_price(raw_input: dict) -> float:
    pipe, _, feature_cols = load_model()
    full_row = engineer_single(raw_input)
    X = pd.DataFrame([full_row])[feature_cols]
    pred = pipe.predict(X)[0]
    return round(float(pred), 2)


def parse_args():
    p = argparse.ArgumentParser(description="Predict a residential property price (INR Lakhs)")
    p.add_argument("--city", choices=CATEGORICAL_CHOICES["city"])
    p.add_argument("--locality_tier", choices=CATEGORICAL_CHOICES["locality_tier"])
    p.add_argument("--property_type", choices=CATEGORICAL_CHOICES["property_type"])
    p.add_argument("--area_sqft", type=float)
    p.add_argument("--bedrooms", type=int)
    p.add_argument("--bathrooms", type=int)
    p.add_argument("--balconies", type=int)
    p.add_argument("--floor_no", type=int)
    p.add_argument("--total_floors", type=int)
    p.add_argument("--age_years", type=int)
    p.add_argument("--furnishing", choices=CATEGORICAL_CHOICES["furnishing"])
    p.add_argument("--parking_spots", type=int)
    p.add_argument("--facing", choices=CATEGORICAL_CHOICES["facing"])
    p.add_argument("--distance_to_city_center_km", type=float)
    return p.parse_args()


def interactive_input():
    print("=== House Price Prediction — Interactive Mode ===")
    row = {}
    row["city"] = _prompt_choice("City", CATEGORICAL_CHOICES["city"])
    row["locality_tier"] = _prompt_choice("Locality tier", CATEGORICAL_CHOICES["locality_tier"])
    row["property_type"] = _prompt_choice("Property type", CATEGORICAL_CHOICES["property_type"])
    row["area_sqft"] = float(input("Area (sqft): "))
    row["bedrooms"] = int(input("Bedrooms: "))
    row["bathrooms"] = int(input("Bathrooms: "))
    row["balconies"] = int(input("Balconies: "))
    row["floor_no"] = int(input("Floor number: "))
    row["total_floors"] = int(input("Total floors in building: "))
    row["age_years"] = int(input("Property age (years): "))
    row["furnishing"] = _prompt_choice("Furnishing", CATEGORICAL_CHOICES["furnishing"])
    row["parking_spots"] = int(input("Parking spots: "))
    row["facing"] = _prompt_choice("Facing", CATEGORICAL_CHOICES["facing"])
    row["distance_to_city_center_km"] = float(input("Distance to city center (km): "))
    return row


def _prompt_choice(label, choices):
    print(f"{label} options: {', '.join(choices)}")
    val = input(f"{label}: ").strip()
    if val not in choices:
        print(f"Invalid choice, defaulting to '{choices[0]}'")
        return choices[0]
    return val


def main():
    args = parse_args()
    if all(v is not None for v in vars(args).values()):
        raw_input = vars(args)
    else:
        raw_input = interactive_input()

    price = predict_price(raw_input)
    print(f"\nPredicted Price: Rs. {price} Lakhs (~ Rs. {price * 100000:,.0f})")


if __name__ == "__main__":
    main()
