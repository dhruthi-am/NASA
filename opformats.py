# ==========================================================
# 🌱 BLOOM DETECTION + VALIDATION PIPELINE — ROBUST
# ==========================================================

import ee
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter, find_peaks
from datetime import timedelta

# 1️⃣ Initialize EE
ee.Authenticate()
ee.Initialize(project='nasa-space-app-474206')

# 2️⃣ Define AOIs
def expand_geom(geom, buffer_deg=0.05):
    return geom.buffer(buffer_deg)

regions = {
    "coastal": expand_geom(ee.Geometry.Polygon([[[-122.4,37.8], [-122.3,37.8], [-122.3,37.7], [-122.4,37.7]]])),
    "desert": expand_geom(ee.Geometry.Polygon([[[55.0,24.0],[55.1,24.0],[55.1,23.9],[55.0,23.9]]])),
    "agriculture": expand_geom(ee.Geometry.Polygon([[[77.0,28.5],[77.1,28.5],[77.1,28.4],[77.0,28.4]]]))
}

# 3️⃣ NDVI computation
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
        stats = img.reduceRegion(ee.Reducer.mean(), geom, scale=20, maxPixels=1e9)
        ndvi_val = stats.get('NDVI')
        return ee.Feature(None, {'date': img.date().format('YYYY-MM-dd'), 'NDVI': ndvi_val if ndvi_val is not None else 0})

    fc = ee.FeatureCollection(s2.map(region_mean))

    try:
        features = fc.getInfo()['features']
        data = [{'date': f['properties']['date'], 'NDVI': f['properties']['NDVI']} for f in features]
        df = pd.DataFrame(data)
    except:
        return pd.DataFrame(columns=['date','NDVI'])

    if df.empty:
        return pd.DataFrame(columns=['date','NDVI'])

    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').dropna(subset=['NDVI'])
    df['NDVI_smoothed'] = savgol_filter(df['NDVI'], min(5,len(df)), 2)
    return df

# 5️⃣ Desert bloom detection
def desert_blooms(df, rainfall_mm):
    events=[]
    ndvi = df['NDVI_smoothed'].values
    for i in range(len(df)):
        if i >= len(rainfall_mm):
            break
        if rainfall_mm.iloc[i] > 5:  # rainfall trigger
            window = ndvi[i:i+6] if i+6 <= len(ndvi) else ndvi[i:]
            peaks,_ = find_peaks(window, prominence=0.1)
            for p in peaks:
                peak_idx = i + p
                if peak_idx < len(df):
                    events.append({
                        'onset_date': df.iloc[i]['date'],
                        'peak_date': df.iloc[peak_idx]['date'],
                        'peak_ndvi': window[p]
                    })
    return pd.DataFrame(events)

# 6️⃣ Coastal bloom detection
def coastal_blooms(df):
    events=[]
    ndvi = df['NDVI_smoothed'].values
    peaks,_ = find_peaks(ndvi, prominence=0.05)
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

# 7️⃣ Agriculture bloom detection
def agri_blooms(df):
    if df.empty:
        return pd.DataFrame()
    max_idx = df['NDVI_smoothed'].idxmax()
    return pd.DataFrame([{
        'peak_date': df.loc[max_idx,'date'],
        'peak_ndvi': df.loc[max_idx,'NDVI_smoothed']
    }])

# 8️⃣ Plotting
def plot_indices(df, name):
    if df.empty:
        print(f"No data to plot for {name}")
        return
    plt.figure(figsize=(10,4))
    plt.plot(df['date'], df['NDVI'], 'g-', alpha=0.5, label='NDVI')
    plt.plot(df['date'], df['NDVI_smoothed'], 'g--', label='NDVI Smoothed')
    plt.title(f"{name} — NDVI Time Series")
    plt.xlabel('Date'); plt.ylabel('NDVI'); plt.legend(); plt.grid(True)
    plt.show()

# 9️⃣ Run detection safely
predicted_events = {}
for name, geom in regions.items():
    print(f"\n🔹 Processing {name}")
    df = get_indices_series(geom)
    if df.empty:
        print(f"No NDVI data for {name}")
        continue
    plot_indices(df, name)
    
    if name=='desert':
        rainfall = pd.Series([0,0,10,0,0,20,0,0,5,0][:len(df)])
        events = desert_blooms(df, rainfall)
    elif name=='coastal':
        events = coastal_blooms(df)
    else:
        events = agri_blooms(df)
    
    if events.empty:
        print(f"No bloom events detected for {name}")
    else:
        print("Detected bloom events:")
        print(events)
    
    predicted_events[name] = events
