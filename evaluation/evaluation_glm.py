"""Utilitaires d'évaluation pour le modèle GLM Tweedie.

Ce module expose uniquement les fonctions d'évaluation relatives au modèle
Tweedie : métriques de prédiction, équilibre financier, courbe de Lorenz,
coefficient de Gini et validation par segment d'âge.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import mean_absolute_error

from src.models.modelisation_glm import ResultatsModeleTweedie, ContexteExperience


# ============================================================
# Métriques de prédiction
# ============================================================

def evaluer_predictions_tweedie(
    contexte: ContexteExperience,
    tweedie: ResultatsModeleTweedie,
) -> dict[str, float]:
    """Calcule les métriques de prédiction du modèle Tweedie sur le jeu de test.

    Métriques retournées :
    - prime pure moyenne réelle
    - prime pure moyenne prédite
    - MAE (Mean Absolute Error)

    Parameters
    ----------
    contexte:
        Contexte d'expérience contenant les données de test.
    tweedie:
        Résultats du modèle Tweedie entraîné.

    Returns
    -------
    dict[str, float]
        Dictionnaire des métriques de prédiction.
    """
    y_test = contexte.y_test_tweedie
    y_pred = tweedie.predictions_test
    return {
        "prime_pure_moyenne_reelle": float(y_test.mean()),
        "prime_pure_moyenne_predite": float(y_pred.mean()),
        "mae": float(mean_absolute_error(y_test, y_pred)),
    }


# ============================================================
# Équilibre financier
# ============================================================

def evaluer_equilibre_financier_tweedie(
    contexte: ContexteExperience,
    tweedie: ResultatsModeleTweedie,
) -> dict[str, float]:
    """Reproduit le bilan financier du modèle Tweedie du notebook.

    Compare la prime totale prédite au coût total réel sur le jeu de test,
    pondérés par l'exposition de chaque contrat.

    Parameters
    ----------
    contexte:
        Contexte d'expérience contenant les données de test et l'exposition.
    tweedie:
        Résultats du modèle Tweedie entraîné.

    Returns
    -------
    dict[str, float]
        Dictionnaire avec le coût réel, la prime prédite et l'écart relatif.
    """
    index_test = contexte.x_test_tweedie.index
    exposition = contexte.df.loc[index_test, "exposure"]
    prime_totale_predite = float(np.sum(tweedie.predictions_test * exposition))
    cout_total_reel = float(np.sum(contexte.y_test_tweedie * exposition))
    ecart = (prime_totale_predite - cout_total_reel) / cout_total_reel
    return {
        "cout_total_reel": cout_total_reel,
        "prime_totale_predite": prime_totale_predite,
        "ecart": ecart,
    }


# ============================================================
# Courbe de Lorenz et coefficient de Gini
# ============================================================

def calculer_coefficient_gini(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Calcule la courbe de Lorenz et le coefficient de Gini.

    Reproduit exactement le calcul du notebook pour garantir
    la cohérence des résultats.

    Parameters
    ----------
    y_true:
        Valeurs réelles de la prime pure.
    y_pred:
        Valeurs prédites par le modèle Tweedie.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, float]
        (cumul_population, cumul_reel, gini)
    """
    paires_triees = sorted(zip(y_pred, y_true), key=lambda paire: paire[0])
    y_true_trie = np.array([paire[1] for paire in paires_triees])
    cumul_reel = np.cumsum(y_true_trie) / np.sum(y_true_trie)
    cumul_population = np.arange(1, len(cumul_reel) + 1) / len(cumul_reel)
    aire_sous_courbe = np.trapezoid(cumul_reel, cumul_population)
    gini = 2 * (0.5 - aire_sous_courbe)
    return cumul_population, cumul_reel, float(gini)


def calculer_gini_decroissant_calibration(
    contexte: ContexteExperience,
    tweedie: ResultatsModeleTweedie,
) -> dict[str, Any]:
    """Reproduit la section Gini décroissant et calibration par décile du notebook.

    Parameters
    ----------
    contexte:
        Contexte d'expérience contenant les données de test.
    tweedie:
        Résultats du modèle Tweedie entraîné.

    Returns
    -------
    dict[str, Any]
        Dictionnaire avec le Gini décroissant et le DataFrame de calibration
        par décile.
    """
    y_true = contexte.y_test_tweedie.values
    y_pred = tweedie.predictions_test.values

    # --- Gini décroissant ---
    ordre_decroissant = np.argsort(-y_pred)
    y_true_trie = y_true[ordre_decroissant]
    lx = np.arange(1, len(y_true) + 1) / len(y_true)
    ly_decroissant = np.cumsum(y_true_trie) / np.sum(y_true_trie)
    aire_lorenz = np.trapezoid(ly_decroissant, lx)
    gini_decroissant = 2 * aire_lorenz - 1

    # --- Calibration par décile ---
    df_calibration = pd.DataFrame({"y_true": y_true, "y_pred": y_pred})
    df_calibration["decile"] = pd.qcut(
        df_calibration["y_pred"],
        q=10,
        labels=False,
        duplicates="drop",
    )
    df_calibration["decile"] = 10 - df_calibration["decile"]
    calibration = (
        df_calibration.groupby("decile")[["y_true", "y_pred"]]
        .mean()
        .sort_index()
    )

    return {
        "gini_decroissant": float(gini_decroissant),
        "calibration": calibration,
    }


# ============================================================
# Validation par segment
# ============================================================

def construire_validation_segments(
    contexte: ContexteExperience,
    tweedie: ResultatsModeleTweedie,
) -> pd.DataFrame:
    """Construit la validation par segment d'âge du conducteur.

    Compare les primes réelles et prédites par tranche d'âge,
    et calcule l'écart relatif en pourcentage.

    Parameters
    ----------
    contexte:
        Contexte d'expérience contenant les données de test.
    tweedie:
        Résultats du modèle Tweedie entraîné.

    Returns
    -------
    pd.DataFrame
        DataFrame segmenté par tranche d'âge avec colonnes
        Reel, Pred_Tweedie et Difference_%.
    """
    index_test = contexte.x_test_tweedie.index
    exposition = contexte.df.loc[index_test, "exposure"]
    prime_pure_tweedie = (
        tweedie.resultat.predict(
            sm.add_constant(contexte.x_test_tweedie, has_constant="add")
        )
        * exposition
    )

    df_validation = pd.DataFrame(index=index_test)
    df_validation["Reel"] = contexte.df.loc[index_test, "Cost_claims_year"]
    df_validation["Pred_Tweedie"] = prime_pure_tweedie

    # --- Identification de la tranche d'âge depuis les colonnes OHE ---
    colonnes_age = [
        colonne
        for colonne in contexte.x_final_df.columns
        if "age_driver_band" in colonne
    ]
    df_validation["Tranche_Age"] = (
        contexte.x_final_df.loc[index_test, colonnes_age]
        .idxmax(axis=1)
        .str.replace("cat__age_driver_band_", "", regex=False)
    )

    segmentation = (
        df_validation.groupby("Tranche_Age")[["Reel", "Pred_Tweedie"]]
        .mean()
        .round(2)
    )
    segmentation["Difference_%"] = (
        (segmentation["Pred_Tweedie"] / segmentation["Reel"]) - 1
    ) * 100
    return segmentation.sort_values("Reel", ascending=False)


# ============================================================
# Exports publics du module
# ============================================================

__all__ = [
    "calculer_coefficient_gini",
    "calculer_gini_decroissant_calibration",
    "construire_validation_segments",
    "evaluer_equilibre_financier_tweedie",
    "evaluer_predictions_tweedie",
]