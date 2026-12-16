"""
Rainfall Prediction Using MLP — Indian Dataset Prediction Engine
Inference for 8 major Indian cities with the trained PyTorch MLP.
"""

import os
import json
import numpy as np
import pandas as pd
import torch
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

import sys
sys.path.insert(0, BASE_DIR)
from train import RainfallMLP


def load_pipeline():
    """Load the Indian dataset preprocessing pipeline and trained PyTorch MLP."""
    with open(os.path.join(MODEL_DIR, "pipeline_config.json")) as f:
        config = json.load(f)
    with open(os.path.join(MODEL_DIR, "model_meta.json")) as f:
        meta = json.load(f)

    pipeline = {
        "config": config,
        "meta": meta,
        "threshold": meta.get("decision_threshold", 0.36),
        "num_imputer": joblib.load(os.path.join(MODEL_DIR, "num_imputer.pkl")),
        "scaler": joblib.load(os.path.join(MODEL_DIR, "scaler.pkl")),
        "cat_imputer": joblib.load(os.path.join(MODEL_DIR, "cat_imputer.pkl")),
        "label_encoders": joblib.load(os.path.join(MODEL_DIR, "label_encoders.pkl")),
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RainfallMLP(meta["input_size"]).to(device)
    model.load_state_dict(
        torch.load(os.path.join(MODEL_DIR, "mlp_model.pth"),
                   map_location=device, weights_only=True)
    )
    model.eval()
    pipeline["model"] = model
    pipeline["device"] = device
    return pipeline


def predict(pipeline, user_input: dict):
    """
    Make an Indian rainfall prediction.

    Parameters
    ----------
    pipeline : dict
    user_input : dict
        Contains city, MinTemp, MaxTemp, Rainfall, Humidity, Pressure,
        WindSpeed, WindDirDegree, Sunshine, CloudCover, DewPoint, etc.
    """
    config = pipeline["config"]
    feature_names = config["feature_names"]
    num_cols = config["num_cols"]
    cat_cols = config["cat_cols"]
    threshold = pipeline.get("threshold", 0.36)

    inp = dict(user_input)

    # Derive derived features
    min_t = float(inp.get("MinTemp", 20.0))
    max_t = float(inp.get("MaxTemp", 30.0))
    inp["TempRange"] = max_t - min_t

    # Mean temp if not given
    if "Temp" not in inp or inp["Temp"] is None:
        inp["Temp"] = (min_t + max_t) / 2.0

    # Cyclical wind components
    wind_deg = float(inp.get("WindDirDegree", 90.0))
    rad = wind_deg * np.pi / 180.0
    inp["WindDir_sin"] = np.sin(rad)
    inp["WindDir_cos"] = np.cos(rad)

    # Default DewPoint if not provided
    if "DewPoint" not in inp or inp["DewPoint"] is None:
        inp["DewPoint"] = inp["Temp"] - ((100.0 - float(inp.get("Humidity", 60.0))) / 5.0)

    # Default WindGustSpeed
    if "WindGustSpeed" not in inp or inp["WindGustSpeed"] is None:
        inp["WindGustSpeed"] = float(inp.get("WindSpeed", 10.0)) * 1.5

    # Default Visibility
    if "Visibility" not in inp or inp["Visibility"] is None:
        inp["Visibility"] = 8.0

    # Build DataFrame
    row = {feat: np.nan for feat in feature_names}
    for k, v in inp.items():
        if k in row:
            row[k] = v
    df = pd.DataFrame([row])

    # Preprocessing
    num_in_df = [c for c in num_cols if c in df.columns]
    if num_in_df:
        df[num_in_df] = pipeline["num_imputer"].transform(df[num_in_df])
        df[num_in_df] = pipeline["scaler"].transform(df[num_in_df])

    cat_in_df = [c for c in cat_cols if c in df.columns]
    if cat_in_df:
        df[cat_in_df] = pipeline["cat_imputer"].transform(df[cat_in_df])
        for col in cat_in_df:
            le = pipeline["label_encoders"][col]
            val = str(df[col].iloc[0])
            if val in le.classes_:
                df[col] = le.transform([val])[0]
            else:
                df[col] = -1

    df = df[feature_names].astype(np.float32)

    device = pipeline["device"]
    model = pipeline["model"]
    x_tensor = torch.tensor(df.values, dtype=torch.float32).to(device)

    with torch.no_grad():
        logit = model(x_tensor)
        prob = torch.sigmoid(logit).item()

    is_rain = prob >= threshold
    city = inp.get("city", "Indian City")

    result = {
        "city": city,
        "prediction": "RAIN LIKELY" if is_rain else "NO RAIN",
        "rain_probability": round(prob * 100, 1),
        "no_rain_probability": round((1.0 - prob) * 100, 1),
        "decision_threshold": threshold,
    }
    return result


def display_result(result):
    """Pretty-print Indian rainfall prediction."""
    print("\n" + "=" * 45)
    print("       INDIAN RAINFALL PREDICTION")
    print("=" * 45)
    print(f"  City               : {result.get('city', 'India')}")
    print(f"  Prediction         : {result['prediction']}")
    print(f"  Rain Probability   : {result['rain_probability']}%")
    print(f"  No Rain Probability: {result['no_rain_probability']}%")
    print("=" * 45)


if __name__ == "__main__":
    pipeline = load_pipeline()
    sample = {
        "city": "Bengaluru",
        "MinTemp": 18.0, "MaxTemp": 27.0,
        "Rainfall": 12.0, "Humidity": 85.0,
        "Pressure": 1010.0, "WindSpeed": 14.0,
        "WindDirDegree": 210.0, "Sunshine": 2.5,
        "CloudCover": 80.0, "RainToday": "Yes"
    }
    print("Testing with Bengaluru Monsoon Sample...")
    display_result(predict(pipeline, sample))
