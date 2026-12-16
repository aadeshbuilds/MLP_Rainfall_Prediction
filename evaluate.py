"""
Rainfall Prediction Using MLP — Indian Dataset Evaluation Script
"""

import os
import json
import numpy as np
import torch
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

import sys
sys.path.insert(0, BASE_DIR)
from train import RainfallMLP


def evaluate():
    """Load test data + trained model, compute metrics on Indian dataset, and save results."""

    with open(os.path.join(MODEL_DIR, "model_meta.json")) as f:
        meta = json.load(f)
    input_size = meta["input_size"]
    threshold = meta.get("decision_threshold", 0.5)

    X_test, y_test = joblib.load(os.path.join(MODEL_DIR, "test_data.pkl"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RainfallMLP(input_size).to(device)
    model.load_state_dict(
        torch.load(os.path.join(MODEL_DIR, "mlp_model.pth"),
                   map_location=device, weights_only=True)
    )
    model.eval()

    with torch.no_grad():
        logits = model(torch.tensor(X_test).to(device))
        probs = torch.sigmoid(logits).cpu().numpy()
        preds = (probs >= threshold).astype(int)

    y_true = y_test.astype(int)

    acc  = accuracy_score(y_true, preds)
    prec = precision_score(y_true, preds, zero_division=0)
    rec  = recall_score(y_true, preds, zero_division=0)
    f1   = f1_score(y_true, preds, zero_division=0)
    roc  = roc_auc_score(y_true, probs)
    cm   = confusion_matrix(y_true, preds)

    print("=" * 60)
    print(f"  INDIAN WEATHER DATASET — EVALUATION RESULTS (Th={threshold:.2f})")
    print("=" * 60)
    print(f"  Accuracy  : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  Precision : {prec:.4f}  ({prec*100:.2f}%)")
    print(f"  Recall    : {rec:.4f}  ({rec*100:.2f}%)")
    print(f"  F1 Score  : {f1:.4f}  ({f1*100:.2f}%)")
    print(f"  ROC-AUC   : {roc:.4f}  ({roc*100:.2f}%)")
    print("=" * 60)
    print("\nClassification Report:")
    print(classification_report(y_true, preds, target_names=["No Rain", "Rain"]))
    print("Confusion Matrix:")
    print(cm)

    metrics = {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1_score": float(f1),
        "roc_auc": float(roc),
        "decision_threshold": float(threshold),
        "confusion_matrix": cm.tolist(),
        "dataset": "Indian Daily Weather (8 Major Cities)",
        "test_samples": len(y_true),
    }
    with open(os.path.join(MODEL_DIR, "evaluation_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="PuBu",
                xticklabels=["No Rain", "Rain"],
                yticklabels=["No Rain", "Rain"],
                linewidths=1.5, linecolor="white",
                annot_kws={"size": 13, "weight": "bold"})
    plt.xlabel("Predicted Label", fontsize=11, fontweight="bold")
    plt.ylabel("True Label", fontsize=11, fontweight="bold")
    plt.title(f"Indian Dataset — Confusion Matrix (Acc: {acc*100:.1f}%)",
              fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "confusion_matrix.png"), dpi=150)
    plt.close()

    print("\nConfusion matrix plot saved to model/confusion_matrix.png")
    print("Metrics saved to model/evaluation_metrics.json")
    return metrics


if __name__ == "__main__":
    evaluate()
