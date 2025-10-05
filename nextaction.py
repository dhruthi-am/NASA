import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import STL
from scipy.signal import find_peaks

def detect_bloom(ndvi_ts, min_prominence=0.05, smoothing_period=7, plot=True):
    s = ndvi_ts.copy().sort_index()
    s = s.interpolate(limit=3).ffill().bfill()

    # STL decomposition
    samples_per_year = int(round(365 / (s.index.to_series().diff().median().days)))
    stl = STL(s, period=samples_per_year, robust=True)
    res = stl.fit()
    trend = res.trend
    seasonal = res.seasonal
    denoised = trend + seasonal

    # Find peaks
    peaks_idx, props = find_peaks(denoised.values, prominence=min_prominence)
    peaks_dates = s.index[peaks_idx]
    peaks_values = denoised.values[peaks_idx]
    if len(peaks_dates) == 0:
        print("No bloom detected.")
        return None

    # Pick main peak
    peak_i = np.argmax(peaks_values)
    peak_date = peaks_dates[peak_i]
    peak_value = peaks_values[peak_i]

    # Find onset (before peak)
    values = denoised.values
    idx_peak = peaks_idx[peak_i]
    deriv = np.gradient(values)
    onset_idx = idx_peak
    for i in range(idx_peak, 0, -1):
        if deriv[i] <= 0.0:
            onset_idx = i
            break

    onset_date = s.index[max(0, onset_idx)]
    end_date = s.index[min(len(s)-1, idx_peak + int(samples_per_year*0.25))]
    duration_days = (end_date - onset_date).days

    result = {
        "onset_date": onset_date.date(),
        "peak_date": peak_date.date(),
        "end_date": end_date.date(),
        "peak_value": float(peak_value),
        "duration_days": int(duration_days)
    }

    # Visualization
    if plot:
        plt.figure(figsize=(10, 5))
        plt.plot(s.index, s, label='Original NDVI', color='gray', alpha=0.6)
        plt.plot(s.index, denoised, label='Denoised NDVI (trend + seasonal)', color='green')
        plt.scatter(peak_date, peak_value, color='red', label='Peak')
        plt.axvline(onset_date, color='orange', linestyle='--', label='Onset')
        plt.axvline(end_date, color='blue', linestyle='--', label='End')
        plt.title("Bloom Detection")
        plt.xlabel("Date")
        plt.ylabel("NDVI")
        plt.legend()
        plt.grid(True)
        plt.show()

    return result


# --- Example NDVI data (synthetic) ---
dates = pd.date_range("2023-01-01", "2023-12-31", freq="16D")
ndvi_values = 0.2 + 0.3 * np.sin(2 * np.pi * dates.dayofyear / 365)  # synthetic vegetation pattern
ndvi_ts = pd.Series(ndvi_values, index=dates)

# Run and visualize
result = detect_bloom(ndvi_ts)
print(result)
