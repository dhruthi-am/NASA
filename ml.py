import folium
from folium.plugins import TimestampedGeoJson
import json
import numpy as np
import pandas as pd
from shapely.geometry import mapping, Polygon

# ----------------------------
# 1️⃣ Prepare bloom events with timestamps
# ----------------------------
# Example: we split each bloom into daily steps for animation
frames = []
for _, row in gdf.iterrows():
    onset = pd.to_datetime(row['onset_date'])
    end = pd.to_datetime(row['end_date'])
    dates = pd.date_range(onset, end)
    for d in dates:
        frames.append({
            "type": "Feature",
            "geometry": mapping(row['geometry']),
            "properties": {
                "time": d.strftime("%Y-%m-%d"),
                "popup": f"Onset: {row['onset_date']}<br>Peak: {row['peak_date']}<br>End: {row['end_date']}<br>Peak NDVI: {row['peak_ndvi']}",
                "style": {"color": "blue", "weight": 2, "fillColor": "blue", "fillOpacity": 0.3}
            }
        })

geojson_ts = {
    "type": "FeatureCollection",
    "features": frames
}

# ----------------------------
# 2️⃣ Create base map
# ----------------------------
center_lat = gdf.geometry.centroid.y.mean()
center_lon = gdf.geometry.centroid.x.mean()
m = folium.Map(location=[center_lat, center_lon], zoom_start=6, tiles="CartoDB positron")

# ----------------------------
# 3️⃣ Add TimestampedGeoJson layer
# ----------------------------
TimestampedGeoJson(
    data=geojson_ts,
    transition_time=500,
    loop=False,
    auto_play=True,
    period="P1D",
    add_last_point=True,
).add_to(m)

# ----------------------------
# 4️⃣ Display map
# ----------------------------
m
