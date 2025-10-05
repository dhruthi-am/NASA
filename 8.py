# 🌿 Bloom Detection ML Pipeline — from synthetic data to ML training
# Requires: numpy, pandas, scikit-learn, xgboost (optional)

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import mean_absolute_error, accuracy_score
import matplotlib.pyplot as plt

# ======================================================
# 1️⃣ Synthetic Dataset Generator
# ======================================================

def synth_dataset(num_tiles=10, years=[2019,2020,2021], cadence_days=16):
    """Generate synthetic NDVI + environmental time-series for ML testing"""
    records = []
    for tile_id in range(num_tiles):
        for year in years:
            dates = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq=f"{cadence_days}D")
            doy = dates.dayofyear

            # NDVI: smooth seasonal curve with random noise
            ndvi = 0.1 + 0.4 * np.sin((doy - 80) / 365 * 2 * np.pi)
            ndvi += np.random.normal(0, 0.02, size=len(ndvi))

            # precipitation: base random + optional seasonal spike
            precip = np.random.gamma(0.5, 1.0, size=len(ndvi))
            if np.random.rand() < 0.4:
                spike_center = np.random.randint(80, 250)  # FIX: define spike center
                precip += np.exp(-0.5*((np.arange(len(dates))-spike_center)/2.0)**2) * 20

            # GDD (growing degree days) — cumulative measure
            gdd = np.clip((doy - 100) * 0.5, 0, None)

            for i, date in enumerate(dates):
                records.append({
                    "tile_id": tile_id,
                    "date": date,
                    "year": year,
                    "ndvi": ndvi[i],
                    "precip": precip[i],
                    "gdd": gdd[i]
                })
    return pd.DataFrame(records)

# ======================================================
# 2️⃣ Feature Engineering + Labels
# ======================================================

def build_features_labels(df):
    """Aggregate by year & tile → extract features + bloom labels"""
    feats = []
    for (tile, year), g in df.groupby(["tile_id", "year"]):
        # NDVI-based metrics
        ndvi_p25 = np.percentile(g["ndvi"], 25)
        ndvi_p75 = np.percentile(g["ndvi"], 75)
        ndvi_max = g["ndvi"].max()
        ndvi_mean = g["ndvi"].mean()
        ndvi_growth = ndvi_max - ndvi_p25

        # Environmental metrics
        total_precip = g["precip"].sum()
        mean_gdd = g["gdd"].mean()

        # "Label": onset day simulated as time of NDVI max
        peak_day = g.loc[g["ndvi"].idxmax(), "date"].dayofyear

        feats.append({
            "tile_id": tile,
            "year": year,
            "ndvi_p25": ndvi_p25,
            "ndvi_p75": ndvi_p75,
            "ndvi_max": ndvi_max,
            "ndvi_mean": ndvi_mean,
            "ndvi_growth": ndvi_growth,
            "total_precip": total_precip,
            "mean_gdd": mean_gdd,
            "peak_day": peak_day,
            "bloom_class": 1 if ndvi_max > 0.4 else 0
        })

    df_feat = pd.DataFrame(feats)
    X = df_feat.drop(columns=["tile_id", "year", "peak_day", "bloom_class"])
    y_reg = df_feat["peak_day"]  # regression target
    y_cls = df_feat["bloom_class"]  # classification target
    return X, y_reg, y_cls, df_feat

# ======================================================
# 3️⃣ Run everything
# ======================================================

if __name__ == "__main__":
    df = synth_dataset(num_tiles=12, years=[2019,2020,2021,2022], cadence_days=16)
    X, y_reg, y_cls, feats_df = build_features_labels(df)
    print("✅ Built features for", len(feats_df), "tile-years")

    # ======================
    # Random Forest Regressor — Predict bloom peak day
    # ======================
    rf_reg = RandomForestRegressor(n_estimators=100, random_state=42)
    tscv = TimeSeriesSplit(n_splits=3)
    mae_scores = -cross_val_score(rf_reg, X, y_reg, cv=tscv, scoring="neg_mean_absolute_error")
    print(f"🌸 Regression MAE: {mae_scores.mean():.2f} days")

    # ======================
    # Random Forest Classifier — Predict bloom/no-bloom
    # ======================
    rf_cls = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_cls.fit(X, y_cls)
    preds = rf_cls.predict(X)
    acc = accuracy_score(y_cls, preds)
    print(f"🌿 Classification Accuracy: {acc*100:.1f}%")

    # ======================
    # Visualize NDVI pattern of one tile
    # ======================
    tile_example = df[df["tile_id"] == 0]
    for year, g in tile_example.groupby("year"):
        plt.plot(g["date"], g["ndvi"], label=str(year))
    plt.title("Synthetic NDVI Time Series (Tile 0)")
    plt.xlabel("Date")
    plt.ylabel("NDVI")
    plt.legend()
    plt.show()
