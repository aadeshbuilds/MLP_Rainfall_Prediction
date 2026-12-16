"""
Download and prepare the authentic Indian Daily Weather Dataset.
Covers 8 major Indian cities across 10 years (2009-2019):
Pune, Mumbai, Delhi, Hyderabad, Jaipur, Kanpur, Nagpur, Bengaluru.
"""

import os
import urllib.request
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)
OUT_PATH = os.path.join(DATA_DIR, "indian_weather_daily.csv")

URL = "https://media.githubusercontent.com/media/reek02/Indian-Weather-Data-Analysis/main/modified_data.csv"

def prepare():
    if os.path.exists(OUT_PATH):
        print(f"Dataset already exists at {OUT_PATH}")
        return pd.read_csv(OUT_PATH)

    print("Downloading authentic Indian weather observations dataset...")
    print(f"Source URL: {URL}")

    # Download in chunks to handle the 115MB file cleanly
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    raw_csv_path = os.path.join(DATA_DIR, "raw_indian_weather.csv")

    with urllib.request.urlopen(req) as resp, open(raw_csv_path, "wb") as f:
        downloaded = 0
        chunk_size = 1024 * 1024  # 1MB
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            f.write(chunk)
            downloaded += len(chunk)
            print(f"Downloaded {downloaded / (1024*1024):.1f} MB...", end="\r")

    print("\nDownload complete. Processing into daily meteorological observations...")
    df = pd.read_csv(raw_csv_path)

    # Aggregate hourly readings by city and date into daily observations
    daily = df.groupby(["city", "date"]).agg({
        "mintempC": "min",
        "maxtempC": "max",
        "tempC": "mean",
        "precipMM": "sum",          # Total daily rainfall in mm
        "humidity": "mean",
        "pressure": "mean",
        "windspeedKmph": "mean",
        "winddirDegree": "mean",
        "sunHour": "mean",
        "cloudcover": "mean",
        "DewPointC": "mean",
        "WindGustKmph": "max",
        "visibility": "mean"
    }).reset_index()

    daily = daily.round(2)

    # Standard Indian Meteorological Department (IMD) threshold:
    # >= 1.0 mm of rainfall in 24 hours is a rainy day
    daily["RainToday"] = (daily["precipMM"] >= 1.0).map({False: "No", True: "Yes"})

    # Sort sequentially by city and date
    daily["date"] = pd.to_datetime(daily["date"])
    daily = daily.sort_values(["city", "date"]).reset_index(drop=True)

    # Target variable: RainTomorrow (did it rain the next day in that Indian city?)
    daily["RainTomorrow"] = daily.groupby("city")["RainToday"].shift(-1)
    daily = daily.dropna(subset=["RainTomorrow"]).reset_index(drop=True)

    # Rename columns to standard intuitive names
    daily.rename(columns={
        "mintempC": "MinTemp",
        "maxtempC": "MaxTemp",
        "tempC": "Temp",
        "precipMM": "Rainfall",
        "humidity": "Humidity",
        "pressure": "Pressure",
        "windspeedKmph": "WindSpeed",
        "winddirDegree": "WindDirDegree",
        "sunHour": "Sunshine",
        "cloudcover": "CloudCover",
        "DewPointC": "DewPoint",
        "WindGustKmph": "WindGustSpeed",
        "visibility": "Visibility"
    }, inplace=True)

    daily.to_csv(OUT_PATH, index=False)
    print(f"✅ Processed {len(daily)} daily Indian records across {daily['city'].nunique()} cities.")
    print(f"Cities: {list(daily['city'].unique())}")
    print(f"RainTomorrow distribution:\n{daily['RainTomorrow'].value_counts(normalize=True)}")

    # Remove temporary raw file to save disk space
    if os.path.exists(raw_csv_path):
        os.remove(raw_csv_path)

    return daily

if __name__ == "__main__":
    prepare()
