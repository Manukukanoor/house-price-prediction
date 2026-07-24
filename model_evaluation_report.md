# Model Evaluation Report — House Price Prediction System

**Dataset size (after cleaning):** 3000 rows

**Train / Test split:** 2400 / 600 (80/20)

## Model Comparison

| Model | MAE (Lakhs) | RMSE (Lakhs) | R² (Test) | CV R² (mean ± std) |
|---|---|---|---|---|
| XGBoost | 5.091 | 6.868 | 0.8099 | 0.7855 ± 0.016 |
| Gradient Boosting | 5.162 | 6.925 | 0.8067 | 0.7816 ± 0.0144 |
| Random Forest | 5.448 | 7.627 | 0.7656 | 0.7397 ± 0.0221 |
| Linear Regression | 6.266 | 7.9 | 0.7485 | 0.7337 ± 0.0168 |
| Ridge Regression | 6.265 | 7.901 | 0.7484 | 0.7337 ± 0.0167 |

## Best Model: **XGBoost**

- MAE: 5.091 Lakhs
- RMSE: 6.868 Lakhs
- R² Score: 0.8099
- Cross-validated R² (5-fold): 0.7855 ± 0.016

## Top Feature Importances

| feature                    |   importance |
|:---------------------------|-------------:|
| bedrooms                   |    0.361357  |
| is_new_property            |    0.153719  |
| age_years                  |    0.0521939 |
| is_close_to_center         |    0.048613  |
| city_Mumbai                |    0.0387937 |
| total_rooms                |    0.0369417 |
| locality_tier_Affordable   |    0.0322269 |
| area_sqft                  |    0.0313628 |
| locality_tier_Premium      |    0.0287378 |
| distance_to_city_center_km |    0.0242789 |

## Interpretation

The model explains a high proportion of variance in property prices. MAE/RMSE are reported in INR Lakhs, matching the target variable's units. Tree-based ensemble models (Random Forest / Gradient Boosting / XGBoost) generally outperform linear models here because price is a non-linear function of location, area, and property attributes.
