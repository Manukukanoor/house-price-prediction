"""
Data cleaning, preprocessing and feature-engineering utilities for the
House Price Prediction System.
"""
import pandas as pd
import numpy as np


CATEGORICAL_COLS = ["city", "locality_tier", "property_type", "furnishing", "facing"]
NUMERIC_COLS = [
    "area_sqft", "bedrooms", "bathrooms", "balconies", "floor_no",
    "total_floors", "age_years", "parking_spots", "distance_to_city_center_km",
]
TARGET_COL = "price_lakhs"


def load_raw_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicates and handle missing values."""
    df = df.copy()

    # 1. Drop exact duplicate rows
    before = len(df)
    df = df.drop_duplicates()
    print(f"Removed {before - len(df)} duplicate rows")

    # 2. Impute numeric missing values with median
    for col in ["bathrooms", "balconies", "distance_to_city_center_km"]:
        if df[col].isna().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)

    # 3. Impute categorical missing values with mode
    for col in ["furnishing"]:
        if df[col].isna().any():
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)

    # 4. Type fixes
    df["bathrooms"] = df["bathrooms"].round().astype(int)
    df["balconies"] = df["balconies"].round().astype(int)

    # 5. Remove impossible / outlier rows (basic sanity filtering)
    df = df[(df["area_sqft"] > 150) & (df["area_sqft"] < 10000)]
    df = df[(df["price_lakhs"] > 0)]
    df = df[df["bedrooms"] <= df["bedrooms"].quantile(0.999)]

    df = df.reset_index(drop=True)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create additional derived features that help the regression model."""
    df = df.copy()

    df["price_per_sqft"] = None  # placeholder, not used as input (would leak target trivially if used wrong)
    df.drop(columns=["price_per_sqft"], inplace=True)

    df["floor_ratio"] = df["floor_no"] / df["total_floors"].replace(0, 1)
    df["bath_bed_ratio"] = df["bathrooms"] / df["bedrooms"].replace(0, 1)
    df["is_new_property"] = (df["age_years"] <= 3).astype(int)
    df["is_close_to_center"] = (df["distance_to_city_center_km"] <= 8).astype(int)
    df["total_rooms"] = df["bedrooms"] + df["bathrooms"] + df["balconies"]

    return df


def get_feature_target_split(df: pd.DataFrame):
    feature_cols = (
        NUMERIC_COLS
        + CATEGORICAL_COLS
        + ["floor_ratio", "bath_bed_ratio", "is_new_property", "is_close_to_center", "total_rooms"]
    )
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
    DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "housing_data.csv")
    df, X, y = full_pipeline(DATA_PATH)
    print(df.shape, X.shape, y.shape)
    print(X.dtypes)
