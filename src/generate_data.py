"""
Generates a realistic synthetic residential property dataset for the
House Price Prediction System.

Features:
    city            - categorical location (city)
    locality        - categorical sub-location (neighborhood tier)
    area_sqft       - built-up area in square feet
    bedrooms        - number of bedrooms (BHK)
    bathrooms       - number of bathrooms
    balconies       - number of balconies
    floor_no        - floor the unit is on
    total_floors    - total floors in the building
    age_years       - age of the property in years
    furnishing      - Unfurnished / Semi-Furnished / Furnished
    parking         - number of parking spots
    facing          - direction the property faces
    property_type   - Apartment / Independent House / Villa
    distance_to_city_center_km
    price           - target variable (in INR Lakhs)
"""
import os
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N = 3000

cities = ["Bengaluru", "Mumbai", "Delhi", "Pune", "Hyderabad", "Chennai"]
# Relative city price multiplier (cost of living / real-estate index proxy)
city_multiplier = {
    "Bengaluru": 1.15, "Mumbai": 1.9, "Delhi": 1.5,
    "Pune": 1.0, "Hyderabad": 0.95, "Chennai": 0.9,
}

locality_tiers = ["Premium", "Mid-Range", "Affordable"]
locality_multiplier = {"Premium": 1.6, "Mid-Range": 1.15, "Affordable": 0.8}

furnishing_types = ["Unfurnished", "Semi-Furnished", "Furnished"]
furnishing_multiplier = {"Unfurnished": 0.92, "Semi-Furnished": 1.0, "Furnished": 1.12}

facings = ["North", "South", "East", "West", "North-East", "South-West"]
property_types = ["Apartment", "Independent House", "Villa"]
property_type_multiplier = {"Apartment": 1.0, "Independent House": 1.1, "Villa": 1.45}


def generate():
    city = RNG.choice(cities, size=N, p=[0.22, 0.18, 0.18, 0.16, 0.14, 0.12])
    locality = RNG.choice(locality_tiers, size=N, p=[0.25, 0.45, 0.30])
    property_type = RNG.choice(property_types, size=N, p=[0.68, 0.22, 0.10])

    bedrooms = RNG.choice([1, 2, 3, 4, 5], size=N, p=[0.12, 0.35, 0.32, 0.16, 0.05])
    # area correlates with bedrooms + noise
    base_area = bedrooms * 420 + RNG.normal(150, 220, size=N)
    area_sqft = np.clip(base_area, 300, 6500).round(0)

    bathrooms = np.clip(bedrooms - RNG.integers(0, 2, size=N), 1, bedrooms + 1)
    balconies = RNG.integers(0, 4, size=N)
    total_floors = RNG.integers(1, 30, size=N)
    floor_no = np.array([RNG.integers(0, tf + 1) for tf in total_floors])
    age_years = RNG.integers(0, 35, size=N)
    furnishing = RNG.choice(furnishing_types, size=N, p=[0.4, 0.4, 0.2])
    parking = RNG.integers(0, 3, size=N)
    facing = RNG.choice(facings, size=N)
    distance_to_city_center_km = np.round(np.abs(RNG.normal(12, 8, size=N)), 1)

    # ---- Price model (in INR Lakhs) ----
    base_rate_per_sqft = 6.0  # base lakhs per 1000 sqft equivalent baseline
    price = area_sqft * 0.006  # base cost scaling

    price *= np.array([city_multiplier[c] for c in city])
    price *= np.array([locality_multiplier[l] for l in locality])
    price *= np.array([furnishing_multiplier[f] for f in furnishing])
    price *= np.array([property_type_multiplier[p] for p in property_type])

    price += bedrooms * 6.5
    price += bathrooms * 2.5
    price += balconies * 1.2
    price += parking * 3.0
    price -= age_years * 0.9
    price -= distance_to_city_center_km * 0.8
    price += (floor_no / np.maximum(total_floors, 1)) * 5  # higher relative floor = premium

    # add noise
    price += RNG.normal(0, 8, size=N)
    price = np.clip(price, 8, None).round(2)

    df = pd.DataFrame({
        "city": city,
        "locality_tier": locality,
        "property_type": property_type,
        "area_sqft": area_sqft.astype(int),
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "balconies": balconies,
        "floor_no": floor_no,
        "total_floors": total_floors,
        "age_years": age_years,
        "furnishing": furnishing,
        "parking_spots": parking,
        "facing": facing,
        "distance_to_city_center_km": distance_to_city_center_km,
        "price_lakhs": price,
    })

    # Inject a few missing values & light noise to make cleaning meaningful
    for col in ["bathrooms", "balconies", "furnishing", "distance_to_city_center_km"]:
        idx = RNG.choice(N, size=int(N * 0.02), replace=False)
        df.loc[idx, col] = np.nan

    # Inject a handful of duplicate rows
    dup_idx = RNG.choice(N, size=15, replace=False)
    df = pd.concat([df, df.loc[dup_idx]], ignore_index=True)

    return df


if __name__ == "__main__":
    df = generate()
    out_path = os.path.join(os.path.dirname(__file__), "..", "data", "housing_data.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    print(df.shape)
    print(df.head())
    print(df.isna().sum())
