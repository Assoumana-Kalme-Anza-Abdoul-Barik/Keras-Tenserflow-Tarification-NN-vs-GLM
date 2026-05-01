"""
metrics.py — Évaluation des modèles (version épurée)
=====================================================

Pas de correction majeure par rapport à la version précédente.
Ajouts : gini_coefficient (standard actuariel), plot_predictions.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ── Métriques numériques ──────────────────────────────────────────────────────

def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Calcule MAE, RMSE, R², MAPE et Gini entre valeurs réelles et prédites.
    Toutes les valeurs sont à l'échelle originale (pas transformées).
    """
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
    """
    Coefficient de Gini — mesure actuarielle standard du pouvoir discriminant.
    Gini > 0.30 indique un bon modèle de tarification.
    Calculé via la courbe de Lorenz : Gini = 2·AUC(Lorenz) - 1.
    """
    order    = np.argsort(y_pred)
    y_sorted = y_true[order]
    n        = len(y_true)
    cumsum   = np.cumsum(y_sorted)
    return float(1 - 2 * cumsum.sum() / (n * cumsum[-1]))


# ── Affichage ─────────────────────────────────────────────────────────────────

def print_metrics(metrics: dict, model_name: str = "Modèle") -> None:
    """Affiche les métriques de régression de façon lisible."""
    print(f"\n{'='*50}")
    print(f"  {model_name}")
    print(f"{'='*50}")
    print(f"  MAE   : {metrics['mae']:.2f}")
    print(f"  RMSE  : {metrics['rmse']:.2f}")
    print(f"  R²    : {metrics['r2']:.4f}")
    print(f"  MAPE  : {metrics['mape']:.2f}%")
    print(f"  Gini  : {metrics['gini']:.4f}")
    print(f"{'='*50}\n")


# ── Visualisation ─────────────────────────────────────────────────────────────

def plot_predictions(
    y_true    : np.ndarray,
    y_pred    : np.ndarray,
    model_name: str,
    out_dir   : str | None = None,
) -> None:
    """
    Scatter réel vs prédit + histogramme des erreurs relatives.
    Utile pour détecter des biais systématiques (sur/sous-estimation).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    errors = (y_pred - y_true) / np.maximum(y_true, 1e-6) * 100

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Scatter réel vs prédit
    ax = axes[0]
    lim = max(y_true.max(), y_pred.max())
    ax.scatter(y_true, y_pred, alpha=0.3, s=10, rasterized=True)
    ax.plot([0, lim], [0, lim], "r--", linewidth=1.2, label="Parfait")
    ax.set_xlabel("Prime réelle"); ax.set_ylabel("Prime prédite")
    ax.set_title(f"{model_name} — Réel vs Prédit")
    ax.legend(); ax.grid(True, alpha=0.3)

    # Histogramme erreurs relatives
    ax = axes[1]
    ax.hist(errors, bins=60, edgecolor="none", alpha=0.8)
    ax.axvline(0, color="red", linewidth=1.2)
    ax.set_xlabel("Erreur relative (%)"); ax.set_ylabel("Fréquence")
    ax.set_title(f"{model_name} — Distribution des erreurs")
    ax.grid(True, alpha=0.3)

    fig.suptitle(model_name, fontsize=13, fontweight="bold")
    plt.tight_layout()

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        safe = model_name.lower().replace(" ", "_").replace("(","").replace(")","")
        path = os.path.join(out_dir, f"predictions_{safe}.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Graphique sauvegardé : {path}")

    # plt.close(fig)
    # 🔥 IMPORTANT : afficher dans notebook
    plt.show()


# ── Sauvegarde CSV ────────────────────────────────────────────────────────────

def save_predictions(y_true: np.ndarray, y_pred: np.ndarray, path: str) -> None:
    """Sauvegarde un CSV avec prime réelle, prédite, erreur absolue et relative."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    pd.DataFrame({
        "Prime_reelle":       y_true,
        "Prime_predite":      y_pred,
        "Erreur_absolue":     np.abs(y_true - y_pred),
        "Erreur_pourcentage": np.abs((y_true - y_pred) / np.maximum(y_true, 1e-6)) * 100,
    }).to_csv(path, index=False)
    print(f"Prédictions sauvegardées : {path}")
