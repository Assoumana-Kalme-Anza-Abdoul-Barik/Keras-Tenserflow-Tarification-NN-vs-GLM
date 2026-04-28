"""Preprocessing du pipeline GLM Tweedie.

Ce module expose les fonctions de chargement, de feature engineering
et de construction de la matrice de design utilisees par le modele GLM Tweedie.
Toute la logique est identique au notebook d'origine — seule la structure
a ete reorganisee pour la mise en production.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder


# ============================================================
# Chemins et constantes globales
# ============================================================

CHEMIN_DONNEES_DEFAUT = Path(__file__).resolve().parents[2] / "data" / "processed"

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
class DonneesReference:
    """Donnees brutes chargees depuis le dossier `data/processed`."""

    df: pd.DataFrame
    x_train_frequence: pd.DataFrame
    x_test_frequence: pd.DataFrame
    y_train_frequence: pd.Series
    y_test_frequence: pd.Series
    exposition_train_frequence: pd.Series
    exposition_test_frequence: pd.Series
    x_train_severite: pd.DataFrame
    x_test_severite: pd.DataFrame
    y_train_severite: pd.Series
    y_test_severite: pd.Series


@dataclass
class ContexteExperience:
    """Contexte complet du pipeline : donnees, preprocesseur et splits Tweedie."""

    chemin_donnees: Path
    donnees_reference: DonneesReference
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


# ============================================================
# Chargement des données
# ============================================================

def _charger_serie(chemin: Path) -> pd.Series:
    """Charge un fichier parquet et retourne une Serie pandas."""
    return pd.read_parquet(chemin).squeeze()


def charger_donnees(
    chemin_donnees: str | Path = CHEMIN_DONNEES_DEFAUT,
) -> DonneesReference:
    """Charge l'ensemble des fichiers pretraites depuis le dossier processed.

    Parameters
    ----------
    chemin_donnees:
        Chemin vers le dossier contenant les fichiers parquet.

    Returns
    -------
    DonneesReference
        Dataclass contenant le DataFrame principal et les splits train/test.
    """
    base = Path(chemin_donnees)
    return DonneesReference(
        df=pd.read_parquet(base / "df_clean.parquet"),
        x_train_frequence=pd.read_parquet(base / "X_train_frequency.parquet"),
        x_test_frequence=pd.read_parquet(base / "X_test_frequency.parquet"),
        y_train_frequence=_charger_serie(base / "y_train_frequency.parquet"),
        y_test_frequence=_charger_serie(base / "y_test_frequency.parquet"),
        exposition_train_frequence=_charger_serie(
            base / "exposure_train_frequency.parquet"
        ),
        exposition_test_frequence=_charger_serie(
            base / "exposure_test_frequency.parquet"
        ),
        x_train_severite=pd.read_parquet(base / "X_train_severity.parquet"),
        x_test_severite=pd.read_parquet(base / "X_test_severity.parquet"),
        y_train_severite=_charger_serie(base / "y_train_severity.parquet"),
        y_test_severite=_charger_serie(base / "y_test_severity.parquet"),
    )


# ============================================================
# Préparation et feature engineering
# ============================================================

def preparer_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Convertit les colonnes binaires en chaines de caracteres pour la visualisation.

    Parameters
    ----------
    df:
        DataFrame brut charge depuis les fichiers parquet.

    Returns
    -------
    pd.DataFrame
        DataFrame avec les colonnes binaires castees en str.
    """
    df_prepare = df.copy()
    for colonne in COLONNES_BINAIRES:
        df_prepare[colonne] = df_prepare[colonne].astype(str)
    return df_prepare


def appliquer_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Applique l'ensemble des transformations de variables definies dans le notebook.

    Transformations effectuees (dans l'ordre) :
    - Regroupement de modalites (Type_risk, Distribution_channel)
    - Ecrêtage au 99e percentile (Power, Value_vehicle, contract_age, N_claims_past)
    - Discretisation en bandes (age, vehicule, puissance, permis, contrat)
    - Calcul de la prime pure (pure_premium = Cost_claims_year / exposure)

    Parameters
    ----------
    df:
        DataFrame brut issu du chargement.

    Returns
    -------
    pd.DataFrame
        DataFrame enrichi avec toutes les variables transformees.
    """
    df_prepare = df.copy()

    # --- Regroupement des modalites rares ---
    df_prepare["Type_risk_grouped"] = df_prepare["Type_risk"].replace({"4": "2"})
    mode_dist = df_prepare["Distribution_channel"].mode()[0]
    df_prepare["Dist_channel_grouped"] = df_prepare["Distribution_channel"].replace(
        {"unknown": mode_dist}
    )

    # --- Ecrêtage au 99e percentile ---
    for colonne in ["Power", "Value_vehicle", "contract_age"]:
        valeur_plafond = df_prepare[colonne].quantile(0.99)
        df_prepare[f"{colonne}_capped"] = df_prepare[colonne].clip(
            upper=valeur_plafond
        )

    df_prepare["N_claims_past"] = (
        df_prepare["N_claims_history"] - df_prepare["N_claims_year"]
    ).clip(lower=0)
    plafond_historique = df_prepare["N_claims_past"].quantile(0.99)
    df_prepare["N_claims_past_capped"] = df_prepare["N_claims_past"].clip(
        upper=plafond_historique
    )

    # --- Discretisation de l'age du conducteur ---
    bornes_age = [17, 25, 35, 50, 65, 100]
    libelles_age = ["18-25", "26-35", "36-50", "51-65", "65+"]
    df_prepare["age_driver_band"] = pd.cut(
        df_prepare["age_driver"],
        bins=bornes_age,
        labels=libelles_age,
    )

    # --- Discretisation de l'age du vehicule ---
    bornes_age_vehicule = [-1, 3, 7, 12, 50]
    libelles_age_vehicule = ["0-3_ans", "4-7_ans", "8-12_ans", "13_ans_et_plus"]
    df_prepare["vehicle_age_band"] = pd.cut(
        df_prepare["vehicle_age"],
        bins=bornes_age_vehicule,
        labels=libelles_age_vehicule,
    )

    # --- Discretisation de la puissance ---
    bornes_puissance = [0, 60, 90, 120, df_prepare["Power_capped"].max()]
    libelles_puissance = [
        "Faible_0-60",
        "Moyenne_61-90",
        "Forte_91-120",
        "Très_forte_121+",
    ]
    df_prepare["Power_band"] = pd.cut(
        df_prepare["Power_capped"],
        bins=bornes_puissance,
        labels=libelles_puissance,
    )

    # --- Discretisation de l'anciennete du permis ---
    bornes_permis = [-1, 2, 5, 10, 100]
    libelles_permis = [
        "Jeune_permis_0-2",
        "Intermediaire_3-5",
        "Confirme_6-10",
        "Expert_11+",
    ]
    df_prepare["licence_seniority_band"] = pd.cut(
        df_prepare["licence_seniority"],
        bins=bornes_permis,
        labels=libelles_permis,
    )

    # --- Discretisation de l'anciennete du contrat ---
    bornes_contrat = [-1, 1, 3, 5, df_prepare["contract_age_capped"].max()]
    libelles_contrat = [
        "Nouveau_0-1",
        "Recent_2-3",
        "Fidele_4-5",
        "Tres_fidele_6+",
    ]
    df_prepare["contract_age_band"] = pd.cut(
        df_prepare["contract_age_capped"],
        bins=bornes_contrat,
        labels=libelles_contrat,
    )

    # --- Calcul de la prime pure (variable cible Tweedie) ---
    df_prepare["pure_premium"] = (
        df_prepare["Cost_claims_year"] / df_prepare["exposure"]
    )

    return df_prepare


# ============================================================
# Construction de la matrice de design
# ============================================================

def construire_matrice_design(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, ColumnTransformer]:
    """Encode les variables retenues via OneHotEncoder et passthrough numerique.

    Parameters
    ----------
    df:
        DataFrame issu de `appliquer_feature_engineering`.

    Returns
    -------
    tuple[pd.DataFrame, ColumnTransformer]
        - x_final_df : matrice encodee avec noms de colonnes.
        - preprocesseur : transformateur sklearn ajuste, reutilisable en inference.
    """
    x_final = df[VARIABLES_RETENUES].copy()
    preprocesseur = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(drop="first", sparse_output=False),
                VARIABLES_CATEGORIELLES,
            ),
            ("num", "passthrough", VARIABLES_NUMERIQUES),
        ]
    )
    x_encode = preprocesseur.fit_transform(x_final)
    noms_colonnes = preprocesseur.get_feature_names_out()
    x_final_df = pd.DataFrame(x_encode, columns=noms_colonnes, index=df.index)
    return x_final_df, preprocesseur


# ============================================================
# Construction du contexte complet
# ============================================================

def construire_contexte(
    chemin_donnees: str | Path = CHEMIN_DONNEES_DEFAUT,
) -> ContexteExperience:
    """Orchestre le pipeline complet de preprocessing et retourne le contexte Tweedie.

    Etapes executees :
    1. Chargement des donnees depuis le dossier processed.
    2. Feature engineering (bandes, ecrêtage, prime pure).
    3. Encodage de la matrice de design.
    4. Split train/test pour le modele Tweedie (random_state=42).

    Parameters
    ----------
    chemin_donnees:
        Chemin vers le dossier contenant les fichiers parquet.

    Returns
    -------
    ContexteExperience
        Contexte complet pret a etre consomme par `modelisation_glm.py`.
    """
    donnees_reference = charger_donnees(chemin_donnees)
    df = appliquer_feature_engineering(donnees_reference.df)
    x_final_df, preprocesseur = construire_matrice_design(df)

    # --- Suppression des colonnes non retenues pour Tweedie ---
    x_global_epure = x_final_df.drop(
        columns=COLONNES_A_SUPPRIMER,
        errors="ignore",
    )

    # --- Split train/test Tweedie ---
    x_train_tweedie, x_test_tweedie, y_train_tweedie, y_test_tweedie = (
        train_test_split(
            x_global_epure,
            df["pure_premium"],
            test_size=0.2,
            random_state=42,
        )
    )

    return ContexteExperience(
        chemin_donnees=Path(chemin_donnees),
        donnees_reference=donnees_reference,
        df=df,
        preprocesseur=preprocesseur,
        variables_retenues=VARIABLES_RETENUES.copy(),
        variables_categorielles=VARIABLES_CATEGORIELLES.copy(),
        variables_numeriques=VARIABLES_NUMERIQUES.copy(),
        colonnes_a_supprimer=COLONNES_A_SUPPRIMER.copy(),
        x_final_df=x_final_df,
        x_global_epure=x_global_epure,
        x_train_tweedie=x_train_tweedie,
        x_test_tweedie=x_test_tweedie,
        y_train_tweedie=y_train_tweedie,
        y_test_tweedie=y_test_tweedie,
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
    "DonneesReference",
    "VARIABLES_CATEGORIELLES",
    "VARIABLES_NUMERIQUES",
    "VARIABLES_RETENUES",
    "appliquer_feature_engineering",
    "charger_donnees",
    "construire_contexte",
    "construire_matrice_design",
    "preparer_dataframe",
]