"""
evaluation_glm.py — Évaluation du modèle GLM Tweedie.

Métriques exposées :
  - evaluer_predictions_tweedie        → prime pure moyenne, MAE
  - evaluer_equilibre_financier_tweedie → bilan financier (réel vs prédit)
  - calculer_coefficient_gini           → courbe de Lorenz + Gini
  - calculer_gini_decroissant_calibration → Gini décroissant + calibration décile
  - construire_validation_segments      → validation par tranche d'âge
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from src.models.model_glm import ResultatsModeleTweedie, ContexteExperience


# ── Métriques de prédiction ───────────────────────────────────────────────────

def evaluer_predictions_tweedie(
    contexte: ContexteExperience,
    tweedie: ResultatsModeleTweedie,
) -> dict[str, float]:
    """MAE et moyennes de prime pure (réelle vs prédite) sur le jeu de test."""
    y_test = contexte.y_test_tweedie
    y_pred = tweedie.predictions_test
    return {
        "prime_pure_moyenne_reelle":  float(y_test.mean()),
        "prime_pure_moyenne_predite": float(y_pred.mean()),
        "mae": float(mean_absolute_error(y_test, y_pred)),
    }


def evaluer_predictions_complet(
    contexte: ContexteExperience,
    tweedie: ResultatsModeleTweedie,
) -> dict[str, float]:
    """Métriques complètes : MAE, RMSE, R², MAPE (sur sinistres > 0), Gini, moyennes.

    Note : MAPE calculée uniquement sur les contrats avec prime_pure > 0,
    car la cible Tweedie contient beaucoup de zéros (pas de sinistres).
    """
    y_true = np.asarray(contexte.y_test_tweedie, dtype=float)
    y_pred = np.asarray(tweedie.predictions_test, dtype=float)
    _, _, gini = calculer_coefficient_gini(y_true, y_pred)

    # MAPE sur les sinistres uniquement (y_true > 0)
    mask  = y_true > 0
    mape  = float(np.mean(np.abs((y_true[mask] - y_pred[mask])
                                  / y_true[mask])) * 100) if mask.any() else float("nan")

    return {
        "mae":                        float(mean_absolute_error(y_true, y_pred)),
        "rmse":                       float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2":                         float(r2_score(y_true, y_pred)),
        "mape_sinistres":             mape,
        "gini":                       gini,
        "prime_pure_moyenne_reelle":  float(y_true.mean()),
        "prime_pure_moyenne_predite": float(y_pred.mean()),
        "pct_zero_claims":            float((~mask).mean() * 100),
    }


# ── Équilibre financier ───────────────────────────────────────────────────────

def evaluer_equilibre_financier_tweedie(
    contexte: ContexteExperience,
    tweedie: ResultatsModeleTweedie,
) -> dict[str, float]:
    """Compare prime totale prédite et coût total réel pondérés par l'exposition."""
    index_test  = contexte.x_test_tweedie.index
    exposition  = contexte.df.loc[index_test, "exposure"]
    prime_pred  = float(np.sum(tweedie.predictions_test * exposition))
    cout_reel   = float(np.sum(contexte.y_test_tweedie * exposition))
    ecart       = (prime_pred - cout_reel) / cout_reel
    return {
        "cout_total_reel":      cout_reel,
        "prime_totale_predite": prime_pred,
        "ecart":                ecart,
    }


# ── Courbe de Lorenz et coefficient de Gini ───────────────────────────────────

def calculer_coefficient_gini(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Courbe de Lorenz (croissant) et coefficient de Gini.

    Returns
    -------
    (cumul_population, cumul_reel, gini)
    """
    paires_triees = sorted(zip(y_pred, y_true), key=lambda p: p[0])
    y_true_trie   = np.array([p[1] for p in paires_triees])
    cumul_reel    = np.cumsum(y_true_trie) / np.sum(y_true_trie)
    cumul_pop     = np.arange(1, len(cumul_reel) + 1) / len(cumul_reel)
    aire          = np.trapz(cumul_reel, cumul_pop)
    gini          = 2 * (0.5 - aire)
    return cumul_pop, cumul_reel, float(gini)


def calculer_gini_decroissant_calibration(
    contexte: ContexteExperience,
    tweedie: ResultatsModeleTweedie,
) -> dict[str, Any]:
    """Gini décroissant et calibration par décile.

    Returns
    -------
    dict avec :
      gini_decroissant : float
      calibration      : pd.DataFrame (colonnes y_true, y_pred par décile)
    """
    y_true = contexte.y_test_tweedie.values
    y_pred = tweedie.predictions_test.values

    # --- Gini décroissant ---
    ordre        = np.argsort(-y_pred)
    y_true_trie  = y_true[ordre]
    lx           = np.arange(1, len(y_true) + 1) / len(y_true)
    ly           = np.cumsum(y_true_trie) / np.sum(y_true_trie)
    gini_dec     = 2 * np.trapz(ly, lx) - 1

    # --- Calibration par décile ---
    df_cal = pd.DataFrame({"y_true": y_true, "y_pred": y_pred})
    df_cal["decile"] = pd.qcut(
        df_cal["y_pred"], q=10, labels=False, duplicates="drop"
    )
    df_cal["decile"] = 10 - df_cal["decile"]
    calibration = (
        df_cal.groupby("decile")[["y_true", "y_pred"]]
        .mean()
        .sort_index()
    )

    return {
        "gini_decroissant": float(gini_dec),
        "calibration":      calibration,
    }


# ── Validation par segment ────────────────────────────────────────────────────

def construire_validation_segments(
    contexte: ContexteExperience,
    tweedie: ResultatsModeleTweedie,
) -> pd.DataFrame:
    """Validation par tranche d'âge du conducteur.

    Compare primes réelles et prédites, et calcule l'écart relatif (%).
    """
    index_test  = contexte.x_test_tweedie.index
    exposition  = contexte.df.loc[index_test, "exposure"]
    prime_pred  = tweedie.resultat.predict(
        sm.add_constant(contexte.x_test_tweedie, has_constant="add")
    ) * exposition

    df_val = pd.DataFrame(index=index_test)
    df_val["Reel"]         = contexte.df.loc[index_test, "Cost_claims_year"]
    df_val["Pred_Tweedie"] = prime_pred

    colonnes_age = [c for c in contexte.x_final_df.columns if "age_driver_band" in c]
    df_val["Tranche_Age"] = (
        contexte.x_final_df.loc[index_test, colonnes_age]
        .idxmax(axis=1)
        .str.replace("cat__age_driver_band_", "", regex=False)
    )

    seg = (
        df_val.groupby("Tranche_Age")[["Reel", "Pred_Tweedie"]]
        .mean()
        .round(2)
    )
    seg["Difference_%"] = ((seg["Pred_Tweedie"] / seg["Reel"]) - 1) * 100
    return seg.sort_values("Reel", ascending=False)


# ── Exports ───────────────────────────────────────────────────────────────────

__all__ = [
    "calculer_coefficient_gini",
    "calculer_gini_decroissant_calibration",
    "construire_validation_segments",
    "evaluer_equilibre_financier_tweedie",
    "evaluer_predictions_complet",
    "evaluer_predictions_tweedie",
]
