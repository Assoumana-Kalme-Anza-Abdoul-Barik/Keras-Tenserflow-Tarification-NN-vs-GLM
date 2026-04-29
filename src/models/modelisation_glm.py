"""Modélisation GLM Tweedie pour la tarification de la prime pure.

Ce module expose uniquement le modèle GLM Tweedie, son contexte de données
et sa fonction d'entraînement. Toute la logique est identique au notebook
d'origine — seul le périmètre a été réduit à la production.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import statsmodels.api as sm
from sklearn.compose import ColumnTransformer


# ============================================================
# Chemin par défaut
# ============================================================

CHEMIN_DONNEES_DEFAUT = Path(__file__).resolve().parents[2] / "data" / "processed"


# ============================================================
# Constantes de variables
# ============================================================

COLONNES_BINAIRES = ["Payment", "Area", "Second_driver", "has_lapsed"]

COLONNES_QUALITATIVES = [
    "Distribution_channel",
    "Type_risk",
    "Type_fuel",
    "Payment",
    "Area",
    "Second_driver",
    "has_lapsed",
]

COLONNES_QUANTITATIVES = [
    "age_driver",
    "vehicle_age",
    "contract_age",
    "licence_seniority",
    "Power",
    "Value_vehicle",
    "Seniority",
    "N_claims_history",
]

VARIABLES_RETENUES = [
    "Type_risk_grouped",
    "Dist_channel_grouped",
    "Type_fuel",
    "Area",
    "Second_driver",
    "age_driver_band",
    "vehicle_age_band",
    "Power_band",
    "licence_seniority_band",
    "contract_age_band",
    "Value_vehicle_capped",
    "N_claims_past_capped",
]

VARIABLES_CATEGORIELLES = [
    "Type_risk_grouped",
    "Dist_channel_grouped",
    "Type_fuel",
    "Area",
    "Second_driver",
    "age_driver_band",
    "vehicle_age_band",
    "Power_band",
    "licence_seniority_band",
    "contract_age_band",
]

VARIABLES_NUMERIQUES = ["Value_vehicle_capped", "N_claims_past_capped"]

COLONNES_A_SUPPRIMER = [
    "cat__Power_band_nan",
    "cat__Power_band_Forte_91-120",
    "cat__Power_band_Moyenne_61-90",
    "cat__Power_band_Très_forte_121+",
    "cat__Area_1",
    "num__Value_vehicle_capped",
    "cat__age_driver_band_26-35",
    "cat__age_driver_band_36-50",
    "cat__age_driver_band_51-65",
]


# ============================================================
# Structures de données
# ============================================================

@dataclass
class ContexteExperience:
    """Contexte complet du pipeline : données, préprocesseur et splits Tweedie."""

    chemin_donnees: Path
    df: pd.DataFrame
    preprocesseur: ColumnTransformer
    variables_retenues: list[str]
    variables_categorielles: list[str]
    variables_numeriques: list[str]
    colonnes_a_supprimer: list[str]
    x_final_df: pd.DataFrame
    x_global_epure: pd.DataFrame
    x_train_tweedie: pd.DataFrame
    x_test_tweedie: pd.DataFrame
    y_train_tweedie: pd.Series
    y_test_tweedie: pd.Series


@dataclass
class ResultatsModeleTweedie:
    """Résultats complets du modèle GLM Tweedie."""

    resultat: Any
    x_train_sm: pd.DataFrame
    x_test_sm: pd.DataFrame
    predictions_test: pd.Series


# ============================================================
# Entraînement du modèle Tweedie
# ============================================================

def entrainer_modele_tweedie(
    contexte: ContexteExperience,
) -> ResultatsModeleTweedie:
    """Entraîne le modèle GLM Tweedie sur la prime pure.

    Paramètres du modèle (identiques au notebook) :
    - Famille : Tweedie avec var_power=1.5
    - Lien : log
    - Variable cible : pure_premium = Cost_claims_year / exposure

    Parameters
    ----------
    contexte:
        Contexte d'expérience contenant les splits Tweedie.

    Returns
    -------
    ResultatsModeleTweedie
        Dataclass contenant le modèle fitté, les matrices de design
        et les prédictions sur le jeu de test.
    """
    x_train_sm = sm.add_constant(contexte.x_train_tweedie)
    resultat = sm.GLM(
        endog=contexte.y_train_tweedie,
        exog=x_train_sm,
        family=sm.families.Tweedie(
            var_power=1.5,
            link=sm.families.links.log(),
        ),
    ).fit()

    x_test_sm = sm.add_constant(contexte.x_test_tweedie)
    predictions_test = pd.Series(
        resultat.predict(x_test_sm),
        index=contexte.x_test_tweedie.index,
        name="prime_pure_predite",
    )

    return ResultatsModeleTweedie(
        resultat=resultat,
        x_train_sm=x_train_sm,
        x_test_sm=x_test_sm,
        predictions_test=predictions_test,
    )


# ============================================================
# Exports publics du module
# ============================================================

__all__ = [
    "CHEMIN_DONNEES_DEFAUT",
    "COLONNES_A_SUPPRIMER",
    "COLONNES_BINAIRES",
    "COLONNES_QUALITATIVES",
    "COLONNES_QUANTITATIVES",
    "ContexteExperience",
    "ResultatsModeleTweedie",
    "VARIABLES_CATEGORIELLES",
    "VARIABLES_NUMERIQUES",
    "VARIABLES_RETENUES",
    "entrainer_modele_tweedie",
]