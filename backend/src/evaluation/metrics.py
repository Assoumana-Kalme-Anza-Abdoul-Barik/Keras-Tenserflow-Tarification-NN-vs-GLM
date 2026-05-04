"""
metrics.py — Évaluation et sauvegarde des métriques du modèle de tarification
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ── Calcul ────────────────────────────────────────────────────────────────────

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "mae":  float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2":   float(r2_score(y_true, y_pred)),
        "mape": float(np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1e-6))) * 100),
        "gini": float(_gini(y_true, y_pred)),
    }


def _gini(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    order    = np.argsort(y_pred)
    y_sorted = y_true[order]
    cumsum   = np.cumsum(y_sorted)
    n        = len(y_true)
    return float(1 - 2 * cumsum.sum() / (n * cumsum[-1]))


# ── Affichage ─────────────────────────────────────────────────────────────────

def print_metrics(metrics: dict, label: str = "Modèle") -> None:
    print(f"\n{'='*40}")
    print(f"  Résultats — {label}")
    print(f"{'='*40}")
    print(f"  MAE   : {metrics['mae']:.2f}")
    print(f"  RMSE  : {metrics['rmse']:.2f}")
    print(f"  R²    : {metrics['r2']:.4f}")
    print(f"  MAPE  : {metrics['mape']:.2f} %")
    print(f"  Gini  : {metrics['gini']:.4f}")
    print(f"{'='*40}\n")


# ── Sauvegarde métriques scalaires (JSON + CSV) ───────────────────────────────

def _to_serializable(val):
    """Convertit récursivement les types numpy en types Python natifs."""
    if isinstance(val, dict):
        return {k: _to_serializable(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_to_serializable(v) for v in val]
    if isinstance(val, (np.floating, np.integer)):
        return val.item()
    return val


def save_metrics(metrics: dict, out_dir, stem: str) -> None:
    """
    Sauvegarde les métriques en JSON (complet) et CSV (valeurs scalaires uniquement).

    Produit :
      {out_dir}/{stem}.json  — dict complet (nested autorisé)
      {out_dir}/{stem}.csv   — une ligne avec les valeurs scalaires (int/float/bool/str)
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / f"{stem}.json"
    csv_path  = out_dir / f"{stem}.csv"

    # JSON — structure complète
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(_to_serializable(metrics), f, indent=2, ensure_ascii=False)

    # CSV — seulement les scalaires de premier niveau
    scalars = {
        k: v for k, v in metrics.items()
        if isinstance(v, (int, float, bool, str, np.floating, np.integer))
    }
    pd.DataFrame([scalars]).to_csv(csv_path, index=False)

    print(f"  Métriques → {json_path.name}  |  {csv_path.name}")


# ── Sauvegarde historique d'entraînement (JSON + CSV) ────────────────────────

def save_history(history_dict: dict, out_dir, stem: str = "nn_history") -> None:
    """
    Sauvegarde l'historique Keras en JSON et CSV.

    Produit :
      {out_dir}/{stem}.json  — dict {loss: [...], val_loss: [...], ...}
      {out_dir}/{stem}.csv   — une ligne par epoch, colonnes = métriques
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # JSON
    json_path = out_dir / f"{stem}.json"
    clean = {k: [float(v) for v in vals] for k, vals in history_dict.items()}
    with open(json_path, "w") as f:
        json.dump(clean, f, indent=2)

    # CSV : epoch | loss | val_loss | mae | val_mae | …
    n_epochs = len(next(iter(clean.values())))
    df = pd.DataFrame(clean)
    df.insert(0, "epoch", range(1, n_epochs + 1))
    csv_path = out_dir / f"{stem}.csv"
    df.to_csv(csv_path, index=False)

    print(f"  Historique → {json_path.name}  |  {csv_path.name}")


# ── Sauvegarde des prédictions (CSV uniquement) ───────────────────────────────

def save_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    path,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame({
        "prime_reelle":        np.asarray(y_true, dtype=float).round(4),
        "prime_predite":       np.asarray(y_pred, dtype=float).round(4),
        "erreur_absolue":      np.abs(y_true - y_pred).round(4),
        "erreur_pourcentage":  (np.abs((y_true - y_pred) /
                                np.maximum(y_true, 1e-6)) * 100).round(4),
    }).to_csv(path, index=False)

    print(f"  Prédictions → {path.name}")
