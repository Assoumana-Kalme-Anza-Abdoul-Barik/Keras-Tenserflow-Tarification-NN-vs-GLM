"""
metrics.py — Évaluation du modèle de tarification directe
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "mae":  mean_absolute_error(y_true, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
        "r2":   r2_score(y_true, y_pred),
        "mape": np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1e-6))) * 100,
        "gini": _gini(y_true, y_pred),
    }


def _gini(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    order    = np.argsort(y_pred)
    y_sorted = y_true[order]
    cumsum   = np.cumsum(y_sorted)
    n        = len(y_true)
    return float(1 - 2 * cumsum.sum() / (n * cumsum[-1]))


def print_metrics(metrics: dict) -> None:
    print(f"\n{'='*40}")
    print("  Résultats — Modèle Premium direct")
    print(f"{'='*40}")
    print(f"  MAE   : {metrics['mae']:.2f} €")
    print(f"  RMSE  : {metrics['rmse']:.2f} €")
    print(f"  R²    : {metrics['r2']:.4f}")
    print(f"  MAPE  : {metrics['mape']:.2f} %")
    print(f"  Gini  : {metrics['gini']:.4f}")
    print(f"{'='*40}\n")


def save_predictions(y_true: np.ndarray, y_pred: np.ndarray, path: str) -> None:
    pd.DataFrame({
        "Prime_reelle":       np.asarray(y_true),
        "Prime_predite":      np.asarray(y_pred),
        "Erreur_absolue":     np.abs(y_true - y_pred),
        "Erreur_pourcentage": np.abs((y_true - y_pred) / np.maximum(y_true, 1e-6)) * 100,
    }).to_csv(path, index=False)
    print(f"Prédictions sauvegardées : {path}")
