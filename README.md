# IDX Exchange: Home Sale Price Prediction (AVM)

An automated valuation model (AVM) that predicts the sale price (`ClosePrice`) of single-family homes in California from CRMLS sold listings, plus a Streamlit app that values a home from its listing details.

Final model: tuned **XGBoost** on log(price). On the held-out **April 2026 test month** (12,340 homes) the best configuration (M2) scores **MdAPE 6.98%, MAPE 10.20%, R² 0.918**, and 64.2% of homes land within 10% of their sale price. That matches its rolling-CV score (6.99% MdAPE).

---

## 1. Dataset

| Item | Detail |
|---|---|
| Source | CRMLS sold residential listings, delivered as monthly CSVs (`CRMLSSold YYYYMM.csv`) |
| Field reference | `Trestle Property MetaData or (data_dictionary).pdf` |
| Period | Jan 2024 – Apr 2026 (28 monthly files) |
| Scope | Single-family residential homes in California |
| Target | `ClosePrice` (modeled as log(ClosePrice)) |
| Price limits | $190,000 – $8.29M (from `dataset/processed/params.json`) |

**Chronological split** (no random shuffling, so future sales never leak into training):

| Split | Months | Homes after cleaning |
|---|---|---|
| Train | Jan 2024 – Feb 2026 | 280,488 |
| Validation | Mar 2026 | 11,343 |
| Test | Apr 2026 | 12,238 |

The test month was held out while features and settings were chosen, then scored **once** (`07_evaluation.ipynb`, section 5). The counts above come from `02_preprocessing`. The unified pipeline used in `07_evaluation` and `build_app_model.py` cleans slightly differently: 293,948 training homes (Jan 2024 – Mar 2026) and 12,340 test homes.

> The raw data is not in this repo (`dataset/` is gitignored). Put the CRMLS CSVs in `dataset/` to re-run anything.

---

## 2. Project structure

| File | Purpose |
|---|---|
| `01_exploration.ipynb` | EDA: price distributions, location patterns, missing data, outliers |
| `02_preprocessing.ipynb` | Cleaning, filtering, outlier removal, chronological split → `dataset/processed/` |
| `03_baseline.ipynb` | Baselines: median price, linear regression by county and by ZIP |
| `04_trees.ipynb` | Decision trees and random forests |
| `05_feature_engineering.ipynb` | Feature experiments (geo, comps, HOA, schools, ...) with rolling CV |
| `06_error_analysis.ipynb`, `06_new_findings.ipynb` | Error by price band and county, gradient boosting, paired bootstrap tests |
| `07_evaluation.ipynb` | XGBoost: team model vs. alternatives on 5-month rolling CV, then the one-time test-month score → `dataset/processed/models/metrics_summary.csv` |
| `idx_pipeline.py` | Shared helpers: metrics, rolling folds, comps, geo features, error breakdowns |
| `unified_preprocessing.py` | Team's shared cleaning and preprocessor (imputation, target encoding) |
| `unified_feature_engineering.py` | Team's shared feature engineering (HOA, school districts, geo clusters, comps) |
| `build_app_model.py` | Trains the final model and writes `app_artifacts/` |
| `app.py` | Streamlit app |
| `app_artifacts/` | Saved model (`model.joblib`), app data, and `build_info.json` |

---

## 3. Preprocessing

Removal counts are logged in `dataset/processed/removal_log.csv`.

- **Scope:** kept single-family residential homes in California. Dropped rows with a missing or ≤0 price or living area.
- **Impossible records:** close date before the listing date, under 70 sqft of living area per bedroom, and lat/long equal to 0 or outside California.
- **Duplicates:** same address + close date, or the same listing re-reported in a later file (kept the latest version).
- **Outliers:** removed outliers in ClosePrice and in price per sqft (2,804 and 1,589 train rows).
- **Missing values:** median fill plus a `_missing` indicator column for numeric features, fit on training rows only.
- **Categoricals:** cross-fitted target encoding (5 folds, seed 42), e.g. for ZIP, city, and school district.
- **Target:** log(ClosePrice). Predictions are converted back with `exp`.

About 49% of raw train rows were kept, mostly because of the single-family filter.

---

## 4. Feature engineering

**Final team feature set** (config `U0`):
- Base: living area, lot size, beds, baths, year built / age at sale, garage, stories, pool, lat/long, ZIP, city, county
- **School district:** elementary and high school district from the CDE boundary shapefile, plus `DistrictSEDPct` (% socio-economically disadvantaged students in the district)
- **HOA:** monthly fee (converted from mixed billing frequencies), `HasHOA`, and a missing flag
- **Flooring:** one 0/1 column per flooring material, plus a missing flag

**Tested but not kept:** elevation and the bed/bath ratio (no clear effect), and comparable sales (no MdAPE gain with XGBoost, see results).

**Most important features** (permutation importance, `04_trees`): longitude, latitude, and living area by a wide margin, followed by ZIP and county.

---

## 5. Models tested

| Model | Notebook | Notes |
|---|---|---|
| Median price | `03_baseline` | Naive reference |
| Linear regression (county / ZIP) | `03_baseline` | ZIP one-hot does most of the work |
| Decision tree | `04_trees` | Needs regularization, overfits easily |
| Random forest | `04_trees` | Large jump over linear models |
| Gradient boosting (sklearn HistGB) | `06_new_findings` | Beat RF on rolling CV |
| **XGBoost (final)** | `07_evaluation`, `build_app_model.py` | `max_depth=7`, `learning_rate=0.05`, up to 3,000 trees with early stopping (100 rounds), `subsample=0.8`, `colsample_bytree=0.8`, seed 42 |

**Validation method:** 5-month rolling CV (Nov 2025 – Mar 2026). Each month is predicted by a model trained only on earlier months, and features learned from data (encoders, clusters, comp pools) are fit on that fold's train rows only.

---

## 6. Results

Each table says whether its numbers are **validation** (March 2026, or rolling CV Nov 2025 – Mar 2026) or **test** (April 2026).

### Test results (April 2026, scored once)

| M2 (team features + month index + similar comps + geo group) | MdAPE | MAPE | R² | MAE | Within 10% |
|---|---|---|---|---|---|
| Validation: rolling CV (47,593 homes) | 6.99% | 10.24% | 0.913 | $133,308 | 63.9% |
| **Test: April 2026 (12,340 homes)** | **6.98%** | **10.20%** | **0.918** | **$137,866** | **64.2%** |

Source: `dataset/processed/models/metrics_summary.csv`. Test and CV agree to within 0.04 pt on MdAPE and MAPE, so choosing features and settings on the rolling CV didn't overfit. Only M2 was scored on test. The team model U0 (used by the app) has validation numbers only.

### Model progression (March 2026 validation)

| Model | MdAPE | MAPE | R² | MAE | Within 10% |
|---|---|---|---|---|---|
| Median price | 39.66% | 49.87% | −0.105 | $585,657 | 13.7% |
| Linear regression (ZIP) | 9.52% | 13.56% | 0.830 | $181,042 | 51.8% |
| Decision tree (depth 20, log target) | 9.31% | 14.07% | 0.839 | $187,414 | 52.7% |
| Random forest (log target) | 7.69% | 11.30% | 0.892 | $151,133 | 60.2% |
| **XGBoost, team features (U0, the app's model)** | **7.08%** | **10.26%** | **0.913** | **$138,084** | **63.4%** |

### XGBoost configs on rolling CV (Nov 2025 – Mar 2026, 47,593 homes)

| Config | MdAPE | MAPE | R² | MAE | Within 10% |
|---|---|---|---|---|---|
| U0 Team: base + school + HOA + flooring | 7.16% | 10.61% | 0.908 | $137,369 | 62.8% |
| U1 Team + comps | 7.18% | 10.55% | 0.910 | $136,483 | 62.9% |
| M1 Team + month index + similar comps | 7.18% | 10.56% | 0.905 | $138,473 | 62.9% |
| M2 M1 + geo group | 6.99% | 10.24% | 0.913 | $133,308 | 63.9% |

Source: `dataset/processed/models/07_cv_metrics.csv`. A paired bootstrap shows comps and the month index have no significant effect. The geo group (rotated coordinates, distance to job centers and the coast) improves MdAPE by 0.17 pt over U0 (95% CI −0.24 to −0.10), and is better in 4 of 5 months. That's why M2 is the configuration scored on test.

### Error by price band (test, April 2026, M2)

| Band | Homes | MdAPE | MAPE | Within 10% | Median bias |
|---|---|---|---|---|---|
| <$500K | 1,689 | 7.04% | 12.51% | 62.5% | +0.80% |
| $500K–1M | 5,156 | 5.49% | 8.22% | 73.3% | −0.60% |
| $1–2M | 3,795 | 8.08% | 10.49% | 59.7% | −1.96% |
| $2–4M | 1,374 | 9.77% | 12.69% | 51.1% | −3.79% |
| $4M+ | 326 | 12.39% | 15.63% | 37.7% | −10.52% |

- **Most accurate on mid-priced homes:** $500K–1M, the largest band (42% of test homes), has 5.49% MdAPE.
- **Error and underprediction grow with price.** Bias goes from +0.8% under $500K to −10.5% above $4M, so the model pulls prices toward the middle. The validation error analysis (`06_error_analysis`) found the same pattern.
- **Overall bias** is −1.08%: the typical April home is predicted about 1% low.
- Median bias = median of (predicted − actual) / actual, so positive means overpredicted. R² inside a band is not shown because each band covers a narrow price range.

Rohan (teammate) separately reported test MdAPE of 7.32% for his current model and 7.16% for his comps Model C (`modelling_update.pdf`). His cleaning, folds and training window differ, so those numbers aren't a paired comparison with M2.

---

## 7. How to re-run

Requires Python ≥ 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
# 1. install dependencies
uv sync

# 2. put the raw CRMLS CSVs in dataset/

# 3. run the notebooks in order
uv run jupyter lab
#    01_exploration → 02_preprocessing → 03_baseline → 04_trees
#    → 05_feature_engineering → 06_error_analysis → 06_new_findings → 07_evaluation

# 4. train the final model and write app_artifacts/
uv run python build_app_model.py
```

`build_app_model.py` refits the model on every month through March 2026. It prints the March validation metrics and saves them to `app_artifacts/build_info.json`. It never scores the test month.

---

## 8. Launch the app

```bash
uv run streamlit run app.py
```

The app opens at http://localhost:8501. You can:
- **Pick an April 2026 home:** all of its features come from that sale's MLS record.
- **Enter a home:** type the key inputs (size, beds, baths, ...). Location fields come from the nearest recorded sale.
- See the predicted price with a range based on validation error for that price band, plus a map and comparable sales.

`requirements.txt` pins the versions for Streamlit Community Cloud. The scikit-learn and xgboost versions must match the ones that built `app_artifacts/`.

---

## 9. Limitations and future steps

- **No condition or quality data:** renovations, views, and interior quality aren't in the MLS fields we use. That is the main source of error, especially for luxury homes.
- **Top price band:** on test, homes above $4M have 12.4% MdAPE and are underpredicted by a median of 10.5%. Homes at $2–4M are underpredicted by 3.8%.
- **One test month:** April 2026 is a single snapshot of the market (12,340 homes, only 326 above $4M).
- **App model vs best model:** the app runs U0. M2, the best and only test-scored configuration, isn't in the app yet.
- **Next steps:** add the geo group to the team model and the app, try a separate model or blend for homes over $2M, set the app's price range per band (the $4M+ range should be about twice as wide as $500K–1M), use outside data (e.g. permits, assessor records), and add explanations (SHAP) to the app.

