import pandas as pd
import matplotlib.pyplot as plt
from datetime import timedelta

# --- Import your detect_bloom() from earlier ---
# (Make sure the detect_bloom function from section E is defined in this notebook)

def validate_bloom_rainfall(ndvi_df, name, rainfall_threshold=5, days_window=14):
    """
    Validate bloom detections against rainfall events.
    ndvi_df must have columns: ['date', 'ndvi', 'rainfall']
    """
    ndvi_ts = ndvi_df.set_index("date")["ndvi"]
    bloom = detect_bloom(ndvi_ts)

    if bloom is None:
        print(f"❌ No bloom detected for {name}")
        return None

    # rainfall validation: check if any rainfall spike occurred near peak
    rain_events = ndvi_df[ndvi_df["rainfall"] >= rainfall_threshold]["date"]
    match = any(abs((pd.Timestamp(bloom["peak_date"]) - d).days) <= days_window for d in rain_events)

    # print summary
    print(f"\n🌿 {name.upper()} BLOOM DETECTED")
    print(bloom)
    print(f"💧 Rainfall coincidence within ±{days_window} days: {'✅ Yes' if match else '❌ No'}")

    # plot NDVI + rainfall
    fig, ax1 = plt.subplots(figsize=(8,4))
    ax1.plot(ndvi_df["date"], ndvi_df["ndvi"], color='green', label="NDVI")
    ax1.axvline(pd.Timestamp(bloom["onset_date"]), color='orange', linestyle='--', label="Onset")
    ax1.axvline(pd.Timestamp(bloom["peak_date"]), color='red', linestyle='--', label="Peak")
    ax1.axvline(pd.Timestamp(bloom["end_date"]), color='blue', linestyle='--', label="End")
    ax1.set_ylabel("NDVI")
    ax2 = ax1.twinx()
    ax2.bar(ndvi_df["date"], ndvi_df["rainfall"], color='skyblue', alpha=0.3, label="Rainfall")
    ax2.set_ylabel("Rainfall (mm)")
    ax1.legend(loc='upper left')
    plt.title(f"{name.title()} Bloom vs Rainfall")
    plt.tight_layout()
    plt.savefig(f"{name.lower()}_bloom_plot.png")
    plt.show()

    return bloom


# ===============================
# 🔹 Example Usage
# ===============================

# Replace with your real CSV filenames
# Each file should have columns: date, ndvi, rainfall
ecosystems = {
    "desert": "desert_ndvi.csv",
    "coastal": "coastal_ndvi.csv",
    "agriculture": "agriculture_ndvi.csv"
}

bloom_records = []

for name, path in ecosystems.items():
    try:
        df = pd.read_csv(path, parse_dates=["date"])
        result = validate_bloom_rainfall(df, name)
        if result:
            result["ecosystem"] = name
            bloom_records.append(result)
    except FileNotFoundError:
        print(f"⚠️ File not found: {path}")

# Save summary
if bloom_records:
    summary_df = pd.DataFrame(bloom_records)
    summary_df.to_csv("bloom_detection_summary.csv", index=False)
    print("\n✅ Bloom summary saved as bloom_detection_summary.csv")
else:
    print("\n❌ No blooms detected or files missing.")
