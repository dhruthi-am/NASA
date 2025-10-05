import geopandas as gpd
import pandas as pd
import json
import rasterio
from rasterio.transform import from_origin
import numpy as np
from shapely.geometry import Polygon
import matplotlib.pyplot as plt

# ===============================
# 1️⃣ Example bloom events DataFrame
# ===============================
bloom_events = pd.DataFrame({
    'onset_date': ['2023-04-24', '2023-08-01'],
    'peak_date': ['2023-05-09', '2023-08-17'],
    'end_date': ['2023-05-24', '2023-08-27'],
    'peak_ndvi': [0.01667, 0.258479]
})

# Add dummy polygons
bloom_events['geometry'] = [
    Polygon([[-122.4, 37.8], [-122.3, 37.8], [-122.3, 37.7], [-122.4, 37.7]]),
    Polygon([[77.0, 28.5], [77.1, 28.5], [77.1, 28.4], [77.0, 28.4]])
]

# ===============================
# 2️⃣ Convert to GeoDataFrame
# ===============================
gdf = gpd.GeoDataFrame(bloom_events, geometry='geometry', crs="EPSG:4326")

# Display GeoDataFrame in notebook
print("🌱 GeoDataFrame of Bloom Events:")
display(gdf)

# ===============================
# 3️⃣ Save files
# ===============================
gdf.to_file("bloom_events.geojson", driver='GeoJSON')
gdf.to_file("bloom_events.shp")  # Shapefile
gdf.drop(columns='geometry').to_csv("bloom_events.csv", index=False)
gdf.drop(columns='geometry').to_parquet("bloom_events.parquet", index=False)

# ===============================
# 4️⃣ Summary JSON
# ===============================
summary = {
    "num_events": len(gdf),
    "peak_ndvi_mean": gdf['peak_ndvi'].mean(),
    "events": gdf.drop(columns='geometry').to_dict(orient='records')
}

with open("bloom_summary.json", "w") as f:
    json.dump(summary, f, indent=4)

print("🌱 Summary JSON:")
print(json.dumps(summary, indent=4))

# ===============================
# 5️⃣ Create GeoTIFF raster
# ===============================
width, height = 10, 10
pixel_size = 0.01
x_min, y_max = -122.5, 37.9
transform = from_origin(x_min, y_max, pixel_size, pixel_size)

raster = np.full((height, width), bloom_events['peak_ndvi'].iloc[0], dtype=np.float32)

tif_path = "bloom_intensity.tif"
with rasterio.open(
    tif_path,
    "w",
    driver="GTiff",
    height=height,
    width=width,
    count=1,
    dtype=raster.dtype,
    crs="EPSG:4326",
    transform=transform,
) as dst:
    dst.write(raster, 1)

# ===============================
# 6️⃣ Display raster as image
# ===============================
plt.figure(figsize=(4,4))
plt.imshow(raster, cmap='YlGn', origin='upper')
plt.colorbar(label='NDVI')
plt.title("Bloom Intensity Raster (Demo)")
plt.show()
