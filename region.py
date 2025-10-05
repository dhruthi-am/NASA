# ==========================================================
# 🌱 BLOOM DETECTION PIPELINE — SAFE, REGION-SPECIFIC
# ==========================================================

import ee
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter, find_peaks
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from pandas.tseries.offsets import DateOffset

# 1️⃣ Authenticate and initialize Earth Engine
ee.Authenticate()
ee.Initialize(project='nasa-space-app-474206')

# 2️⃣ Define AOIs (slightly larger buffer)
def expand_geom(geom, buffer_deg=0.1):
    return geom.buffer(buffer_deg)

regions = {
    "coastal": expand_geom(ee.Geometry.Polygon([[[-122.4,37.8], [-122.3,37.8], [-122.3,37.7], [-122.4,37.7]]])),
    "desert": expand_geom(ee.Geometry.Polygon([[[55.0,24.0],[55.1,24.0],[55.1,23.9],[55.0,23.9]]])),
    "agriculture": expand_geom(ee.Geometry.Polygon([[[77.0,28.5],[77.1,28.5],[77.1,28.4],[77.0,28.4]]]))
}

# 3️⃣ Compute NDVI safely
def get_ndvi(img):
    ndvi = img.normalizedDifference(['B8','B4']).rename('NDVI')
    return img.addBands(ndvi)

# 4️⃣ Extract NDVI time series safely
def get_indices_series(geom, start="2023-01-01", end="2024-01-01"):
    s2 = (ee.ImageCollection("COPERNICUS/S2_SR")
          .filterBounds(geom)
          .filterDate(start, end)
          .map(get_ndvi)
          .select(['NDVI']))
    
    def region_mean(img):
        stats = img.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=geom,
            scale=20,
            maxPixels=1e9
        )
        ndvi_val = stats.get('NDVI')
        return ee.Feature(None, {
            'date': img.date().format('YYYY-MM-dd'),
            'NDVI': ndvi_val if ndvi_val is not None else 0
        })

    fc = ee.FeatureCollection(s2.map(region_mean))

    try:
        features = fc.getInfo()['features']
        data = [{'date': f['properties']['date'], 'NDVI': f['properties']['NDVI']} for f in features]
        df = pd.DataFrame(data)
    except Exception as e:
        print(f"EE to DataFrame failed: {e}")
        return pd.DataFrame(columns=['date','NDVI'])

    if df.empty:
        return pd.DataFrame(columns=['date','NDVI'])

    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').dropna(subset=['NDVI'])
    
    # Smooth NDVI
    if len(df) >= 5:
        df['NDVI_smoothed'] = savgol_filter(df['NDVI'], 5, 2)
    else:
        df['NDVI_smoothed'] = df['NDVI']
    
    return df

# 5️⃣ Plotting
def plot_indices(df, name):
    plt.figure(figsize=(10,4))
    plt.plot(df['date'], df['NDVI'], 'g-', alpha=0.5, label='NDVI')
    plt.plot(df['date'], df['NDVI_smoothed'], 'g--', label='NDVI Smoothed')
    plt.title(f"{name} — NDVI Time Series")
    plt.xlabel('Date'); plt.ylabel('NDVI'); plt.legend(); plt.grid(True)
    plt.show()

# 6️⃣ Detect bloom events (works for low NDVI too)
def detect_bloom_events(df, smooth_col='NDVI_smoothed', prominence=0.02):
    if df.empty:
        return pd.DataFrame(columns=['onset_date','peak_date','end_date','peak_ndvi'])
    ndvi = df[smooth_col].values
    peaks,_ = find_peaks(ndvi, prominence=prominence)
    events = []
    for p in peaks:
        onset = max(p-3,0)
        end = min(p+3,len(df)-1)
        events.append({
            'onset_date': df.iloc[onset]['date'],
            'peak_date': df.iloc[p]['date'],
            'end_date': df.iloc[end]['date'],
            'peak_ndvi': ndvi[p]
        })
    return pd.DataFrame(events)

# 7️⃣ Feature engineering
def add_features(df):
    df = df.copy()
    df['month'] = df['date'].dt.month
    df['year'] = df['date'].dt.year
    df['NDVI_lag1'] = df['NDVI_smoothed'].shift(1)
    return df.dropna()

# 8️⃣ Random Forest modeling
def model_ndvi(df, region_name):
    df_feat = add_features(df)
    if len(df_feat) < 2:
        print(f"⚠️ Not enough data for modeling {region_name}")
        return None, pd.DataFrame()
    
    split = int(len(df_feat)*0.8)
    train,test = df_feat.iloc[:split], df_feat.iloc[split:]
    X_train, y_train = train[['month','year','NDVI_lag1']], train['NDVI_smoothed']
    X_test, y_test = test[['month','year','NDVI_lag1']], test['NDVI_smoothed']
    
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    
    test = test.copy()
    # Use .loc and correct column names to avoid warnings
    X_test_df = pd.DataFrame(X_test, columns=X_train.columns)
    test.loc[:, 'NDVI_pred'] = model.predict(X_test_df)
    
    mae = mean_absolute_error(test['NDVI_smoothed'], test['NDVI_pred'])
    r2 = r2_score(test['NDVI_smoothed'], test['NDVI_pred']) if len(test) > 1 else np.nan
    print(f"\n📊 {region_name} | MAE: {mae:.4f} | R²: {r2}")
    
    # Plot
    plt.figure(figsize=(10,4))
    plt.plot(train['date'], train['NDVI_smoothed'], label='Train NDVI', color='gray')
    plt.plot(test['date'], test['NDVI_smoothed'], label='Actual NDVI', color='green')
    plt.plot(test['date'], test['NDVI_pred'], label='Predicted NDVI', color='red', linestyle='--')
    plt.title(f"NDVI Prediction — {region_name}")
    plt.xlabel('Date'); plt.ylabel('NDVI'); plt.legend(); plt.grid(True)
    plt.show()
    
    return model, test

# 9️⃣ Forecast NDVI
def forecast_future(df, model, months_ahead=6):
    if model is None or df.empty:
        return pd.DataFrame()
    df_last = df.iloc[-1:].copy()
    future_rows = []
    current_date = df_last['date'].values[0]
    
    for _ in range(months_ahead):
        current_date = pd.to_datetime(current_date) + DateOffset(months=1)
        month, year = current_date.month, current_date.year
        lag_ndvi = df_last['NDVI_smoothed'].values[0]
        ndvi_pred = model.predict(pd.DataFrame([[month, year, lag_ndvi]], columns=['month','year','NDVI_lag1']))[0]
        future_rows.append({'date': current_date, 'NDVI': ndvi_pred})
        df_last['NDVI_smoothed'] = ndvi_pred
    
    return pd.DataFrame(future_rows)

# 1️⃣0️⃣ Run pipeline safely
for name, geom in regions.items():
    print(f"\n🔹 Processing {name}")
    df = get_indices_series(geom)
    if df.empty:
        print(f"No NDVI data for {name}")
        continue
    print(df.head())
    plot_indices(df, name)
    
    events = detect_bloom_events(df)
    print("Detected bloom events:")
    print(events)
    
    model, test = model_ndvi(df, name)
    future_df = forecast_future(df, model, months_ahead=6)
    
    if not future_df.empty:
        plt.figure(figsize=(10,4))
        plt.plot(df['date'], df['NDVI_smoothed'], label='Historical NDVI', color='green')
        plt.plot(future_df['date'], future_df['NDVI'], 'r--', label='Forecast NDVI (6 mo)')
        plt.title(f"{name} — NDVI Forecast")
        plt.xlabel('Date'); plt.ylabel('NDVI'); plt.legend(); plt.grid(True)
        plt.show()
    
    df.to_csv(f"{name}_NDVI_timeseries.csv", index=False)
    future_df.to_csv(f"{name}_NDVI_forecast.csv", index=False)
