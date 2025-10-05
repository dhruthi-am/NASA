import ee
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter, find_peaks

# 1️⃣ Authenticate and initialize Earth Engine
ee.Authenticate()
ee.Initialize(project='nasa-space-app-474206')

# 2️⃣ Define AOIs (slightly expanded)
def expand_geom(geom, buffer_deg=0.05):
    return geom.buffer(buffer_deg)

regions = {
    "coastal": expand_geom(ee.Geometry.Polygon([[[-122.4,37.8], [-122.3,37.8], [-122.3,37.7], [-122.4,37.7]]])), 
    "desert": expand_geom(ee.Geometry.Polygon([[[55.0,24.0],[55.1,24.0],[55.1,23.9],[55.0,23.9]]])),
    "agriculture": expand_geom(ee.Geometry.Polygon([[[77.0,28.5],[77.1,28.5],[77.1,28.4],[77.0,28.4]]]))
}

# 3️⃣ Function to compute NDVI safely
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
            scale=20,        # safe scale
            maxPixels=1e9
        )
        ndvi_val = stats.get('NDVI')
        # if NDVI is None, set to 0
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

# 5️⃣ Simple plotting
def plot_indices(df, name):
    plt.figure(figsize=(10,4))
    plt.plot(df['date'], df['NDVI'], 'g-', alpha=0.5, label='NDVI')
    plt.plot(df['date'], df['NDVI_smoothed'], 'g--', label='NDVI Smoothed')
    plt.title(f"{name} — NDVI Time Series")
    plt.xlabel('Date'); plt.ylabel('NDVI'); plt.legend(); plt.grid(True)
    plt.show()

# 6️⃣ Run pipeline
for name, geom in regions.items():
    print(f"\n🔹 Processing {name}")
    df = get_indices_series(geom)
    if df.empty:
        print(f"No data for {name}")
        continue
    print(df.head())
    plot_indices(df, name)
