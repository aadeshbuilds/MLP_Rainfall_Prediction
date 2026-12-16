"""
Rainfall Prediction Using MLP (Multi-Layer Perceptron)
Training on the Indian Daily Weather Dataset (32,128 observations across 8 major Indian cities)
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
import joblib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "model")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ─── 1. Load Dataset ────────────────────────────────────────────────────
def load_dataset():
    """Load the Indian weather dataset."""
    csv_path = os.path.join(DATA_DIR, "indian_weather_daily.csv")
    if not os.path.exists(csv_path):
        print(f"Dataset not found at {csv_path}, generating...")
        sys.path.insert(0, DATA_DIR)
        from prepare_indian_dataset import prepare
        df = prepare()
    else:
        print(f"Loading Indian weather dataset from {csv_path}")
        df = pd.read_csv(csv_path)

    print(f"Dataset shape: {df.shape}")
    print(f"Cities: {list(df['city'].unique())}")
    return df


# ─── 2. Feature Engineering & Preprocessing ─────────────────────────────
def add_features(df):
    """Add meteorological derived features and cyclical wind coordinates."""
    df = df.copy()
    df["TempRange"] = df["MaxTemp"] - df["MinTemp"]
    # Convert wind direction in degrees to sine & cosine cyclical components
    rad = df["WindDirDegree"] * np.pi / 180.0
    df["WindDir_sin"] = np.sin(rad)
    df["WindDir_cos"] = np.cos(rad)
    return df


def preprocess(df):
    """Preprocess the Indian dataset with strict no-leakage train/val/test splits."""

    # Drop date column and any target missing
    df = df.drop(columns=["date"], errors="ignore")
    df = df.dropna(subset=["RainTomorrow"]).reset_index(drop=True)

    # Add features
    df = add_features(df)

    y = df["RainTomorrow"].map({"No": 0, "Yes": 1}).astype(int)
    X = df.drop(columns=["RainTomorrow"])

    num_cols = [
        "MinTemp", "MaxTemp", "Temp", "Rainfall", "Humidity", "Pressure",
        "WindSpeed", "Sunshine", "CloudCover", "DewPoint", "WindGustSpeed",
        "Visibility", "TempRange", "WindDir_sin", "WindDir_cos"
    ]
    cat_cols = ["city", "RainToday"]

    # Filter to existing columns
    num_cols = [c for c in num_cols if c in X.columns]
    cat_cols = [c for c in cat_cols if c in X.columns]

    print(f"Numerical features ({len(num_cols)}): {num_cols}")
    print(f"Categorical features ({len(cat_cols)}): {cat_cols}")

    # 70% Train, 15% Validation, 15% Test
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    # ── Fit preprocessing strictly on training data only ──
    num_imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_train[num_cols] = num_imputer.fit_transform(X_train[num_cols])
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])

    X_val[num_cols] = num_imputer.transform(X_val[num_cols])
    X_val[num_cols] = scaler.transform(X_val[num_cols])

    X_test[num_cols] = num_imputer.transform(X_test[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])

    cat_imputer = SimpleImputer(strategy="most_frequent")
    label_encoders = {}

    X_train[cat_cols] = cat_imputer.fit_transform(X_train[cat_cols])
    X_val[cat_cols] = cat_imputer.transform(X_val[cat_cols])
    X_test[cat_cols] = cat_imputer.transform(X_test[cat_cols])

    for col in cat_cols:
        le = LabelEncoder()
        X_train[col] = le.fit_transform(X_train[col].astype(str))
        X_val[col] = X_val[col].astype(str).map(
            lambda x, _le=le: _le.transform([x])[0] if x in _le.classes_ else -1
        )
        X_test[col] = X_test[col].astype(str).map(
            lambda x, _le=le: _le.transform([x])[0] if x in _le.classes_ else -1
        )
        label_encoders[col] = le

    feature_names = num_cols + cat_cols
    X_train = X_train[feature_names]
    X_val   = X_val[feature_names]
    X_test  = X_test[feature_names]

    pipeline = {
        "dataset": "Indian Daily Weather Dataset (8 Major Cities)",
        "cities": sorted(list(label_encoders["city"].classes_)),
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "feature_names": feature_names,
    }

    joblib.dump(num_imputer, os.path.join(MODEL_DIR, "num_imputer.pkl"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
    joblib.dump(cat_imputer, os.path.join(MODEL_DIR, "cat_imputer.pkl"))
    joblib.dump(label_encoders, os.path.join(MODEL_DIR, "label_encoders.pkl"))
    with open(os.path.join(MODEL_DIR, "pipeline_config.json"), "w") as f:
        json.dump(pipeline, f, indent=2)
    print(f"Preprocessing pipeline saved for Indian dataset with {len(feature_names)} features.")

    return (X_train.values.astype(np.float32), y_train.values.astype(np.float32),
            X_val.values.astype(np.float32), y_val.values.astype(np.float32),
            X_test.values.astype(np.float32), y_test.values.astype(np.float32),
            len(feature_names))


# ─── 3. PyTorch MLP Model ───────────────────────────────────────────────
class RainfallMLP(nn.Module):
    """
    Multi-Layer Perceptron (as specified in academic guidelines):
    - Input: N features
    - Hidden 1: 64 neurons, ReLU
    - Hidden 2: 32 neurons, ReLU
    - Output: 1 neuron
    """
    def __init__(self, input_size):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.network(x).squeeze(-1)


# ─── 4. Training ────────────────────────────────────────────────────────
def train_model(X_train, y_train, X_val, y_val, input_size,
                epochs=45, batch_size=256, lr=0.001, patience=8):
    """Train MLP on Indian dataset with early stopping and threshold calibration."""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    val_ds   = TensorDataset(torch.tensor(X_val),   torch.tensor(y_val))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size)

    model = RainfallMLP(input_size).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

    print(f"\nModel architecture:\n{model}\n")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    train_losses, val_losses = [], []
    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * xb.size(0)
        train_loss = running_loss / len(train_ds)

        model.eval()
        running_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                running_loss += loss.item() * xb.size(0)
        val_loss = running_loss / len(val_ds)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        print(f"Epoch {epoch:2d}/{epochs} | Train: {train_loss:.4f} | Val: {val_loss:.4f}", end="")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(MODEL_DIR, "mlp_model.pth"))
            print(" ← saved", end="")
        else:
            patience_counter += 1
        print()

        if patience_counter >= patience:
            print(f"\nEarly stopping triggered at epoch {epoch}")
            break

    # Load best checkpoint for validation calibration
    model.load_state_dict(torch.load(os.path.join(MODEL_DIR, "mlp_model.pth"), weights_only=True))
    model.eval()
    with torch.no_grad():
        val_probs = torch.sigmoid(model(torch.tensor(X_val).to(device))).cpu().numpy()

    best_th = 0.5
    best_f1 = 0
    for th in np.arange(0.30, 0.60, 0.02):
        score = f1_score(y_val, (val_probs >= th).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_th = float(th)

    print(f"Calibrated validation decision threshold: {best_th:.2f} (Val F1: {best_f1*100:.2f}%)")

    # Save training history
    history = {"train_losses": train_losses, "val_losses": val_losses}
    joblib.dump(history, os.path.join(MODEL_DIR, "training_history.pkl"))

    # Plot loss curve
    plt.figure(figsize=(7, 4.5))
    epochs_range = range(1, len(train_losses) + 1)
    plt.plot(epochs_range, train_losses, color="#4f46e5", linewidth=2.2, label="Train Loss")
    plt.plot(epochs_range, val_losses, color="#dc2626", linewidth=2.2, label="Validation Loss")
    plt.xlabel("Epoch", fontsize=11, fontweight="bold")
    plt.ylabel("BCE Loss", fontsize=11, fontweight="bold")
    plt.title("Indian Dataset — Training & Validation Loss", fontsize=12, fontweight="bold")
    plt.legend(frameon=True)
    plt.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "loss_curve.png"), dpi=150)
    plt.close()

    meta = {
        "dataset_name": "Indian Daily Weather Dataset (8 Cities, 32k Records)",
        "input_size": input_size,
        "architecture": "64-ReLU → 32-ReLU → 1",
        "optimizer": "Adam",
        "learning_rate": lr,
        "loss_function": "BCEWithLogitsLoss",
        "best_val_loss": float(best_val_loss),
        "epochs_trained": len(train_losses),
        "total_parameters": total_params,
        "decision_threshold": best_th,
    }
    with open(os.path.join(MODEL_DIR, "model_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    return model


if __name__ == "__main__":
    print("=" * 60)
    print("  Rainfall Prediction — Indian Weather MLP Training")
    print("=" * 60)

    df = load_dataset()
    (X_train, y_train,
     X_val, y_val,
     X_test, y_test,
     input_size) = preprocess(df)

    joblib.dump((X_test, y_test), os.path.join(MODEL_DIR, "test_data.pkl"))
    model = train_model(X_train, y_train, X_val, y_val, input_size)

    print("\n✅ Training complete! Indian model weights and pipeline saved.")
