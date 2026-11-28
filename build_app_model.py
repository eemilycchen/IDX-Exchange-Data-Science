"""Train the Streamlit app's model and save everything the app loads.

Run once from the project root:
    uv run python build_app_model.py            # team config (U0)
    uv run python build_app_model.py --config M1

Writes app_artifacts/:
    model.joblib      sklearn Pipeline (unified preprocessor + XGBoost), predicts log(ClosePrice)
    app_data.joblib   demo homes, comp pool, validation error bands, build info
    build_info.json   the same build info, readable without Python

Rules (mentor guidance + 07and8plan.md):
- Price ranges come from the March 2026 validation month, predicted by a model trained only on earlier months.
- The app's model is refit on every month through March 2026.
- April 2026 (test) homes are feature-built here but never scored. No test metric is computed or saved.
- Raw MLS columns with agent names, emails or offices are never read, so they can't end up in the app.
"""
import argparse
import glob
import json
import os
import re
import time
import warnings

import joblib
import numpy as np
import pandas as pd

# The arm64 XGBoost wheel needs libomp, which this machine doesn't have (its Homebrew is the Intel one).
# scikit-learn ships its own libomp; loading it first lets XGBoost find it.
import sklearn.utils._openmp_helpers
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

import idx_pipeline as ip
import unified_feature_engineering as ufe
import unified_preprocessing as up
from idx_pipeline import FLOORING_TYPES, SEED, TARGET, metrics

# TargetEncoder's shuffle/random_state are deprecated in sklearn 1.9; the unified preprocessor still passes them
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

RAW_DIR = "dataset"
DATA_DIR = os.path.join("dataset", "processed")
OUT_DIR = "app_artifacts"
FIRST_MONTH = pd.Period("2024-01", freq="M")
VAL_MONTH = "2026-03"
LAST_DEV_MONTH = "2026-03"
DEMO_MONTH = "2026-04"
# Comps look back 180 days, so the app's comp pool only needs sales from here on
POOL_START = pd.Timestamp("2025-10-01")
# Manual entries in the app are valued as of this date (middle of the demo month)
ESTIMATE_DATE = pd.Timestamp("2026-04-15")

# Team price bands (Soonbee's)
BAND_EDGES = [0, 500_000, 1_000_000, 2_000_000, 4_000_000, np.inf]
BAND_LABELS = ["<$500K", "$500K-1M", "$1-2M", "$2-4M", "$4M+"]
# Bands with fewer validation homes than this use the overall interval instead
MIN_BAND_N = 50

# Only the raw columns the cleaning and features need. Agent and office fields are left out on purpose.
RAW_COLUMNS = [
    "ListingKey", "ListingId", "CloseDate", "ClosePrice", "ListingContractDate", "PurchaseContractDate",
    "ContractStatusChangeDate", "StateOrProvince", "PropertyType", "PropertySubType", "UnparsedAddress",
    "City", "CountyOrParish", "PostalCode", "Latitude", "Longitude", "LivingArea", "YearBuilt",
    "LotSizeSquareFeet", "LotSizeAcres", "BedroomsTotal", "BathroomsTotalInteger", "GarageSpaces",
    "ParkingTotal", "Stories", "MainLevelBedrooms", "SubdivisionName", "MLSAreaMajor",
    "ElementarySchoolDistrict", "HighSchoolDistrict", "AssociationFee", "AssociationFeeFrequency",
    "Flooring", "ListPrice",
] + list(up.BOOL_COLUMNS)

# Feature lists: same as 07_evaluation.ipynb (MLS school fields, since there's no district shapefile here)
BOOL = list(up.BOOL_COLUMNS)
BASE_NUM = (["LivingArea", "LotSizeSquareFeet", "BedroomsTotal", "BathroomsTotalInteger", "GarageSpaces",
             "ParkingTotal", "YearBuilt", "PropertyAge", "Latitude", "Longitude", "Latitude_missing"]
            + BOOL + [f"{c}_missing" for c in BOOL])
BASE_CAT = ["City", "CountyOrParish", "PostalCode"]
SCHOOL_CAT = ["ElementarySchoolDistrict", "HighSchoolDistrict"]
HOA = ["fee_monthly", "HasHOA", "AssociationFee_missing"]
FLOORING = [f"has_{f.lower()}" for f in FLOORING_TYPES] + ["Flooring_missing"]
SIM_COMPS = ["sim_ppsf", "sim_ppsf_iqr", "sim_count", "sim_value"]
TIME = ["month_idx"]

TEAM_NUM = BASE_NUM + HOA + FLOORING
TEAM_CAT = BASE_CAT + SCHOOL_CAT
CONFIGS = {
    "U0": (TEAM_NUM, TEAM_CAT),
    "M1": (TEAM_NUM + TIME + SIM_COMPS, TEAM_CAT),
}
CONFIG_NAMES = {
    "U0": "Team: base + school district + HOA + flooring",
    "M1": "Team + month index + similar comps",
}

XGB_PARAMS = dict(n_estimators=3000, learning_rate=0.05, max_depth=7, min_child_weight=5, subsample=0.8,
                  colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist", early_stopping_rounds=100,
                  random_state=SEED, n_jobs=-1)

# Columns the app shows for a home or a comp (display only, not model inputs)
DISPLAY_COLUMNS = ["ListingId", "property_id", "UnparsedAddress", "CloseDate", "ClosePrice", "City",
                   "CountyOrParish", "PostalCode", "ElementarySchoolDistrict", "HighSchoolDistrict",
                   "LivingArea", "LotSizeSquareFeet", "BedroomsTotal", "BathroomsTotalInteger",
                   "GarageSpaces", "YearBuilt", "Latitude", "Longitude", "Flooring", "fee_monthly",
                   "PoolPrivateYN", "FireplaceYN", "ViewYN", "NewConstructionYN"]


def read_months(first, last):
    # Monthly files from first to last (inclusive, "YYYY-MM"); other files are never opened
    parts = []
    for path in sorted(glob.glob(os.path.join(RAW_DIR, "CRMLSSold*.csv"))):
        ym = re.search(r"CRMLSSold(\d{6})", os.path.basename(path)).group(1)
        month = f"{ym[:4]}-{ym[4:]}"
        if first <= month <= last:
            parts.append(pd.read_csv(path, usecols=lambda c: c in RAW_COLUMNS, low_memory=False,
                                     dtype={"ListingId": str, "ListingKey": str, "PostalCode": str}))
    return pd.concat(parts, ignore_index=True)


def prepare(raw, first_month, last_month, price_lo, price_hi):
    # Same steps as 07_evaluation.ipynb: unified cleaning, month window, Dataset A price limits
    df, _ = up.clean_source(raw)
    month = df["CloseDate"].dt.to_period("M")
    df = df.loc[month.between(pd.Period(first_month, freq="M"), pd.Period(last_month, freq="M"))].copy()
    df = df.loc[df[TARGET].between(price_lo, price_hi)].copy()
    df["source_month"] = df["CloseDate"].dt.to_period("M").astype(str)
    df["ListingId"] = df["ListingId"].astype(str)
    # Hash of the normalized address, so resales of the same house can be excluded as comps
    addr = df["UnparsedAddress"].astype("string").str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    addr = addr.fillna("listing:" + df["ListingKey"].astype(str))
    df["property_id"] = pd.util.hash_pandas_object(addr, index=False).astype(str)
    df["price_per_sqft"] = df[TARGET] / df["LivingArea"]
    return df.reset_index(drop=True)


def add_flooring(df):
    # Jehad's binary flooring: 1 if the material appears anywhere in the Flooring list, plus a missing flag
    out = df.copy()
    for f in FLOORING_TYPES:
        out[f"has_{f.lower()}"] = out["Flooring"].str.contains(f, case=False, na=False).astype("int8")
    out["Flooring_missing"] = out["Flooring"].isna().astype("int8")
    return out


def month_index(dates):
    return (dates.dt.to_period("M") - FIRST_MONTH).apply(lambda d: d.n).astype(float)


def comp_pool(history):
    # Similar-comps pool: history rows only, with their real (not filled) coordinates
    ready = ufe.impute_coordinates(history, ufe.fit_coordinate_medians(history))
    ready["latlon_missing"] = ready["Latitude_missing"]
    lat = ready["Latitude"].to_numpy(dtype=float)
    lon = ready["Longitude"].to_numpy(dtype=float)
    return ip.build_comp_pool(ready, lat, lon)


def engineer(query, history, pool, cat_columns):
    # Unified recipe with history=train, so fills and comps only learn from earlier sales
    out = ufe.engineer_features(query, history=history, school_boundaries=None, include_comps=False)
    out = add_flooring(out)
    out["month_idx"] = month_index(out["CloseDate"])
    lat = out["Latitude"].to_numpy(dtype=float)
    lon = out["Longitude"].to_numpy(dtype=float)
    out = ip.add_similar_comps(out, lat, lon, pool)
    # SimpleImputer can't compare pd.NA, so categories become plain objects with np.nan
    for c in cat_columns:
        out[c] = out[c].astype("object").where(out[c].notna(), np.nan)
    return out.reset_index(drop=True)


def fit_pipeline(train, num, cat):
    # Early stopping on a random 10% of train rows, never the validation month (same as 07)
    cols = num + cat
    stop = np.random.default_rng(SEED).random(len(train)) < 0.1
    y = np.log(train[TARGET].to_numpy())
    pre = up.build_tree_preprocessor(num, cat)
    X_fit = pre.fit_transform(train.loc[~stop, cols], y[~stop])
    X_stop = pre.transform(train.loc[stop, cols])
    model = XGBRegressor(**XGB_PARAMS)
    model.fit(X_fit, y[~stop], eval_set=[(X_stop, y[stop])], verbose=False)
    return Pipeline([("preprocess", pre), ("xgb", model)])


def price_band(prices):
    return pd.cut(prices, BAND_EDGES, labels=BAND_LABELS, right=False)


def interval_table(actual, predicted):
    # Empirical 80% range per band of the PREDICTED price (the actual price is unknown in the app).
    # ratio = actual / predicted, so the range is [prediction x q10, prediction x q90].
    ratio = actual / predicted
    ape = np.abs(predicted - actual) / actual
    signed = (predicted - actual) / actual
    frame = pd.DataFrame({"band": price_band(predicted), "ratio": ratio, "ape": ape, "signed": signed})
    rows = {}
    for band, d in frame.groupby("band", observed=False):
        rows[band] = {"n": len(d)}
        if len(d):
            rows[band].update({
                "MdAPE_%": round(100 * d["ape"].median(), 2),
                "MAPE_%": round(100 * d["ape"].mean(), 2),
                "median_bias_%": round(100 * d["signed"].median(), 2),
                "within_10%": round(100 * (d["ape"] <= 0.10).mean(), 1),
                "ratio_q10": float(d["ratio"].quantile(0.10)),
                "ratio_q90": float(d["ratio"].quantile(0.90)),
            })
    table = pd.DataFrame(rows).T
    overall = {
        "n": len(frame),
        "MdAPE_%": round(100 * frame["ape"].median(), 2),
        "MAPE_%": round(100 * frame["ape"].mean(), 2),
        "median_bias_%": round(100 * frame["signed"].median(), 2),
        "within_10%": round(100 * (frame["ape"] <= 0.10).mean(), 1),
        "ratio_q10": float(frame["ratio"].quantile(0.10)),
        "ratio_q90": float(frame["ratio"].quantile(0.90)),
    }
    table.loc["All"] = pd.Series(overall)
    # Thin bands borrow the overall interval, and the table says so
    table["interval_from"] = "band"
    thin = table["n"].astype(float) < MIN_BAND_N
    table.loc[thin, ["ratio_q10", "ratio_q90"]] = [overall["ratio_q10"], overall["ratio_q90"]]
    table.loc[thin, "interval_from"] = "overall"
    table.loc["All", "interval_from"] = "overall"
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=sorted(CONFIGS), default="U0")
    args = parser.parse_args()
    num, cat = CONFIGS[args.config]
    os.makedirs(OUT_DIR, exist_ok=True)
    start = time.time()

    params = json.load(open(os.path.join(DATA_DIR, "params.json")))
    dev = prepare(read_months("2024-01", LAST_DEV_MONTH), str(FIRST_MONTH), LAST_DEV_MONTH,
                  params["price_lo"], params["price_hi"])
    assert dev["source_month"].max() <= LAST_DEV_MONTH
    print(f"config {args.config}: {CONFIG_NAMES[args.config]}")
    print(f"dev rows {len(dev):,} | {dev['source_month'].min()} to {dev['source_month'].max()}")

    # 1. Validation: train before March, predict March. These errors become the app's price ranges.
    train_v = dev[dev["source_month"] < VAL_MONTH]
    val = dev[dev["source_month"] == VAL_MONTH]
    pool_v = comp_pool(train_v)
    train_v_f = engineer(train_v, train_v, pool_v, cat)
    val_f = engineer(val, train_v, pool_v, cat)
    pipe_v = fit_pipeline(train_v_f, num, cat)
    pred_v = np.exp(pipe_v.predict(val_f[num + cat]))
    actual_v = val_f[TARGET].to_numpy()
    val_metrics = metrics(actual_v, pred_v)
    bands = interval_table(actual_v, pred_v)
    print(f"\nvalidation ({VAL_MONTH}, {len(val_f):,} homes, {pipe_v[-1].best_iteration + 1} trees):")
    print(val_metrics)
    print(bands.drop(columns=["ratio_q10", "ratio_q90"]).to_string())
    print(f"[{time.time() - start:.0f}s]")

    # 2. Final model: refit on every month through March
    pool_f = comp_pool(dev)
    dev_f = engineer(dev, dev, pool_f, cat)
    pipe = fit_pipeline(dev_f, num, cat)
    print(f"\nfinal model: {len(dev_f):,} training homes, {pipe[-1].best_iteration + 1} trees "
          f"[{time.time() - start:.0f}s]")

    # 3. Demo homes: April features built from March-and-earlier history. Not scored here.
    demo = prepare(read_months(DEMO_MONTH, DEMO_MONTH), DEMO_MONTH, DEMO_MONTH,
                   params["price_lo"], params["price_hi"])
    demo_f = engineer(demo, dev, pool_f, cat)
    demo_out = demo_f[list(dict.fromkeys(DISPLAY_COLUMNS + num + cat))].copy()
    # The display address and flooring text come from the raw row, before any fill
    demo_out["UnparsedAddress"] = demo["UnparsedAddress"].to_numpy()
    demo_out["Flooring"] = demo["Flooring"].to_numpy()
    print(f"demo homes ({DEMO_MONTH}): {len(demo_out):,}")

    # 4. Comp pool for the app: recent sales with real coordinates and a price per sq ft
    recent = dev_f["CloseDate"] >= POOL_START
    real_coords = dev_f["Latitude_missing"] == 0
    has_ppsf = dev_f["price_per_sqft"].notna()
    pool_out = dev_f.loc[recent & real_coords & has_ppsf, DISPLAY_COLUMNS + ["price_per_sqft"]].copy()
    pool_out = pool_out.reset_index(drop=True)
    print(f"comp pool (since {POOL_START.date()}): {len(pool_out):,} sales")

    info = {
        "config": args.config,
        "config_name": CONFIG_NAMES[args.config],
        "trained_through": LAST_DEV_MONTH,
        "validation_month": VAL_MONTH,
        "demo_month": DEMO_MONTH,
        "estimate_date": str(ESTIMATE_DATE.date()),
        "first_month": str(FIRST_MONTH),
        "n_train": int(len(dev_f)),
        "n_trees": int(pipe[-1].best_iteration + 1),
        "validation_metrics": {k: float(v) for k, v in val_metrics.items()},
        "xgb_params": {k: v for k, v in XGB_PARAMS.items() if k != "n_jobs"},
        "price_limits": [params["price_lo"], params["price_hi"]],
        "built": time.strftime("%Y-%m-%d %H:%M"),
    }
    joblib.dump(pipe, os.path.join(OUT_DIR, "model.joblib"), compress=3)
    joblib.dump({
        "num": num,
        "cat": cat,
        "info": info,
        "bands": bands,
        "band_edges": BAND_EDGES,
        "band_labels": BAND_LABELS,
        "flooring_types": list(FLOORING_TYPES),
        "demo": demo_out,
        "pool": pool_out,
    }, os.path.join(OUT_DIR, "app_data.joblib"), compress=3)
    with open(os.path.join(OUT_DIR, "build_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    for name in ("model.joblib", "app_data.joblib"):
        size = os.path.getsize(os.path.join(OUT_DIR, name)) / 1e6
        print(f"wrote {OUT_DIR}/{name} ({size:.1f} MB)")
    print(f"done in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
