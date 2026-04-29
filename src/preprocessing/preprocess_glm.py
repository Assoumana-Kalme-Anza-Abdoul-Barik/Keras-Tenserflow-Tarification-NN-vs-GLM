"""Prétraitement des données d'assurance pour le modèle GLM Tweedie.

Workflow attendu
----------------
1. Exécuter save_processed_data() une seule fois.
   → Sauvegarde dans data/processed/ :
       - df_clean.parquet   (DataFrame nettoyé + features métier)
       - df_clean.csv       (même contenu, lisible dans Excel/Sheets)

2. Le pipeline principal appelle construire_contexte() qui :
   - Charge df_clean.parquet
   - Applique le feature engineering Tweedie
   - Construit la matrice de design encodée
   - Retourne les splits train/test prêts pour l'entraînement

Différences avec le pipeline NN
--------------------------------
- Pas de log transform sur la cible (le GLM Tweedie gère via la fonction de lien)
- Pas de StandardScaler (coefficients GLM interprétables directement)
- OneHotEncoder avec drop='first' (évite la colinéarité parfaite)
- Cible unique : prime pure = Cost_claims_year / exposure
- Sauvegarde en parquet (plus pratique que .npy pour statsmodels)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import gdown
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# ============================================================
# Constantes — chargement brut
# ============================================================

DATE_COLS = [
    "Date_start_contract",
    "Date_last_renewal",
    "Date_next_renewal",
    "Date_birth",
    "Date_driving_licence",
    "Date_lapse",
]

DROP_COLS = [
    "ID",
    "Premium",
    "N_claims_year",
    "Cost_claims_year",
    "exposure",
    "Year_matriculation",
    "Date_start_contract",
    "Date_last_renewal",
    "Date_next_renewal",
    "Date_birth",
    "Date_driving_licence",
    "Date_lapse",
]

PROCESSED_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data", "processed",
)

DRIVE_FILE_ID = "1N5sETk44fpuZ-coIjgfadujY-87mtEV8"
RAW_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data", "raw",
)
RAW_FILEPATH = os.path.join(RAW_DIR, "insurance_data.csv")

CHEMIN_DONNEES_DEFAUT = Path(PROCESSED_DIR)


# ============================================================
# Constantes — feature engineering Tweedie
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
# Structure de données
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


# ============================================================
# Téléchargement depuis Google Drive
# ============================================================

def download_raw_data() -> str:
    """Télécharge le CSV depuis Google Drive dans data/raw/ si absent.

    Returns
    -------
    str
        Chemin local vers le fichier téléchargé.
    """
    os.makedirs(RAW_DIR, exist_ok=True)
    if os.path.exists(RAW_FILEPATH):
        print(f"[download] Fichier déjà présent : {RAW_FILEPATH}")
        return RAW_FILEPATH

    print("[download] Téléchargement depuis Google Drive …")
    gdown.download(id=DRIVE_FILE_ID, output=RAW_FILEPATH, quiet=False)
    print(f"[download] Fichier sauvegardé : {RAW_FILEPATH}")
    return RAW_FILEPATH


# ============================================================
# Chargement brut
# ============================================================

def load_data(path: str) -> pd.DataFrame:
    """Charge le CSV brut depuis le chemin fourni.

    Parameters
    ----------
    path:
        Chemin vers le fichier CSV brut.

    Returns
    -------
    pd.DataFrame
        DataFrame brut non transformé.
    """
    return pd.read_csv(path, sep=";", na_values=["", "NA"], low_memory=False)


# ============================================================
# Nettoyage et ingénierie de features brutes
# ============================================================

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Applique les corrections de types et de valeurs aberrantes.

    Parameters
    ----------
    df:
        DataFrame brut issu de load_data().

    Returns
    -------
    pd.DataFrame
        DataFrame avec les dates parsées et les valeurs corrigées.
    """
    df = df.copy()
    df["Distribution_channel"] = (
        df["Distribution_channel"].astype(str).replace({"00/01/1900": "unknown"})
    )
    for col in DATE_COLS:
        df[col] = pd.to_datetime(df[col], format="%d/%m/%Y", errors="coerce")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calcule les variables dérivées nécessaires au modèle Tweedie.

    Variables créées :
    - age_driver, licence_seniority, contract_age, vehicle_age
    - has_lapsed, exposure
    - Type_risk converti en str pour l'encodage OHE
    - N_doors : 0 remplacé par NaN (valeur aberrante)

    Parameters
    ----------
    df:
        DataFrame issu de clean_data().

    Returns
    -------
    pd.DataFrame
        DataFrame enrichi avec toutes les variables métier.
    """
    df = df.copy()
    ref_date = df["Date_last_renewal"]

    df["age_driver"] = (ref_date - df["Date_birth"]).dt.days / 365.25
    df["licence_seniority"] = (
        (ref_date - df["Date_driving_licence"]).dt.days / 365.25
    ).clip(lower=0)
    df["contract_age"] = (
        (ref_date - df["Date_start_contract"]).dt.days / 365.25
    ).clip(lower=0)
    df["vehicle_age"] = ref_date.dt.year - df["Year_matriculation"]
    df["has_lapsed"] = df["Date_lapse"].notna().astype(int)
    df["exposure"] = (
        (df["Date_next_renewal"] - df["Date_last_renewal"]).dt.days / 365.25
    ).clip(lower=1e-6)

    # --- Corrections ---
    df["Type_risk"] = df["Type_risk"].astype(str)
    df["N_doors"] = df["N_doors"].replace(0, np.nan)

    return df


def prepare_dataframe(path: str) -> pd.DataFrame:
    """Charge, nettoie et enrichit le DataFrame en une seule étape.

    Parameters
    ----------
    path:
        Chemin vers le fichier CSV brut.

    Returns
    -------
    pd.DataFrame
        DataFrame prêt pour la sauvegarde et la modélisation.
    """
    df = load_data(path)
    df = clean_data(df)
    df = engineer_features(df)
    return df


# ============================================================
# Extraction de la matrice de features
# ============================================================

def get_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Supprime les colonnes cibles et administratives du DataFrame.

    Parameters
    ----------
    df:
        DataFrame enrichi issu de prepare_dataframe().

    Returns
    -------
    pd.DataFrame
        Matrice de features prête pour le préprocesseur sklearn.
    """
    return df.drop(columns=DROP_COLS)


# ============================================================
# Pipeline sklearn
# ============================================================

def get_feature_types(X: pd.DataFrame) -> tuple[list, list]:
    """Identifie les colonnes numériques et catégorielles.

    Parameters
    ----------
    X:
        Matrice de features issue de get_feature_matrix().

    Returns
    -------
    tuple[list, list]
        (numeric_features, categorical_features)
    """
    numeric = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical = X.select_dtypes(include=["object"]).columns.tolist()
    return numeric, categorical


def build_preprocessor(
    numeric_features: list,
    categorical_features: list,
) -> ColumnTransformer:
    """Construit le préprocesseur sklearn adapté au GLM Tweedie.

    Transformations appliquées :
    - Numériques : imputation médiane uniquement (pas de scaling)
    - Catégorielles : imputation mode + OneHotEncoder avec drop='first'

    Parameters
    ----------
    numeric_features:
        Liste des colonnes numériques.
    categorical_features:
        Liste des colonnes catégorielles.

    Returns
    -------
    ColumnTransformer
        Préprocesseur sklearn non fitté.
    """
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )


def _to_dataframe(X_proc, preprocessor) -> pd.DataFrame:
    """Convertit la sortie du ColumnTransformer en DataFrame nommé.

    Parameters
    ----------
    X_proc:
        Tableau numpy issu du ColumnTransformer.
    preprocessor:
        ColumnTransformer fitté utilisé pour récupérer les noms de colonnes.

    Returns
    -------
    pd.DataFrame
        DataFrame avec les noms de colonnes issus du préprocesseur.
    """
    feature_names = preprocessor.get_feature_names_out()
    return pd.DataFrame(X_proc, columns=feature_names)


# ============================================================
# Sauvegarde des données prétraitées
# ============================================================

def save_processed_data(data_path: str, out_dir: str = PROCESSED_DIR) -> None:
    """Charge les données brutes, applique le prétraitement et sauvegarde.

    Fichiers générés dans out_dir :
    - df_clean.parquet  (DataFrame nettoyé + features métier)
    - df_clean.csv      (même contenu, lisible dans Excel/Sheets)

    À lancer une seule fois par la personne en charge du prétraitement.

    Parameters
    ----------
    data_path:
        Chemin vers le fichier CSV brut.
    out_dir:
        Dossier de destination des fichiers prétraités.
    """
    os.makedirs(out_dir, exist_ok=True)

    print(f"[1/1] Chargement et nettoyage depuis {data_path} …")
    df = prepare_dataframe(data_path)
    df.to_parquet(os.path.join(out_dir, "df_clean.parquet"), index=True)
    df.to_csv(os.path.join(out_dir, "df_clean.csv"), index=True, sep=";")
    print(f"      → df_clean.parquet + df_clean.csv sauvegardés ({df.shape[0]} lignes)")
    print(f"\nPrétraitement GLM Tweedie terminé. Fichiers dans : {out_dir}")


# ============================================================
# Chargement des données prétraitées
# ============================================================

def load_processed_data(out_dir: str = PROCESSED_DIR) -> dict:
    """Charge le DataFrame prétraité depuis out_dir.

    Si le fichier est absent, lance automatiquement le pipeline complet
    (téléchargement + preprocessing) avant de charger.

    Parameters
    ----------
    out_dir:
        Dossier contenant les fichiers prétraités.

    Returns
    -------
    dict
        Dictionnaire avec la clé 'df' contenant le DataFrame nettoyé.
    """
    expected_file = os.path.join(out_dir, "df_clean.parquet")
    if not os.path.exists(expected_file):
        print(f"[load] Fichiers prétraités absents dans {out_dir}")
        print("[load] Lancement automatique du pipeline...")
        raw_path = download_raw_data()
        save_processed_data(raw_path, out_dir)

    return {
        "df": pd.read_parquet(os.path.join(out_dir, "df_clean.parquet")),
    }


# ============================================================
# Feature engineering Tweedie
# ============================================================

def appliquer_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Applique les transformations de variables spécifiques au modèle Tweedie.

    Transformations effectuées (dans l'ordre) :
    - Regroupement de modalités (Type_risk, Distribution_channel)
    - Écrêtage au 99e percentile (Power, Value_vehicle, contract_age, N_claims_past)
    - Discrétisation en bandes (âge, véhicule, puissance, permis, contrat)
    - Calcul de la prime pure (pure_premium = Cost_claims_year / exposure)

    Parameters
    ----------
    df:
        DataFrame issu de load_processed_data().

    Returns
    -------
    pd.DataFrame
        DataFrame enrichi avec toutes les variables transformées.
    """
    df_prepare = df.copy()

    # --- Regroupement des modalités rares ---
    df_prepare["Type_risk_grouped"] = df_prepare["Type_risk"].replace({"4": "2"})
    mode_dist = df_prepare["Distribution_channel"].mode()[0]
    df_prepare["Dist_channel_grouped"] = df_prepare["Distribution_channel"].replace(
        {"unknown": mode_dist}
    )

    # --- Écrêtage au 99e percentile ---
    for colonne in ["Power", "Value_vehicle", "contract_age"]:
        valeur_plafond = df_prepare[colonne].quantile(0.99)
        df_prepare[f"{colonne}_capped"] = df_prepare[colonne].clip(upper=valeur_plafond)

    df_prepare["N_claims_past"] = (
        df_prepare["N_claims_history"] - df_prepare["N_claims_year"]
    ).clip(lower=0)
    plafond_historique = df_prepare["N_claims_past"].quantile(0.99)
    df_prepare["N_claims_past_capped"] = df_prepare["N_claims_past"].clip(
        upper=plafond_historique
    )

    # --- Discrétisation de l'âge du conducteur ---
    bornes_age = [17, 25, 35, 50, 65, 100]
    libelles_age = ["18-25", "26-35", "36-50", "51-65", "65+"]
    df_prepare["age_driver_band"] = pd.cut(
        df_prepare["age_driver"], bins=bornes_age, labels=libelles_age,
    )

    # --- Discrétisation de l'âge du véhicule ---
    bornes_age_vehicule = [-1, 3, 7, 12, 50]
    libelles_age_vehicule = ["0-3_ans", "4-7_ans", "8-12_ans", "13_ans_et_plus"]
    df_prepare["vehicle_age_band"] = pd.cut(
        df_prepare["vehicle_age"], bins=bornes_age_vehicule, labels=libelles_age_vehicule,
    )

    # --- Discrétisation de la puissance ---
    bornes_puissance = [0, 60, 90, 120, df_prepare["Power_capped"].max()]
    libelles_puissance = ["Faible_0-60", "Moyenne_61-90", "Forte_91-120", "Très_forte_121+"]
    df_prepare["Power_band"] = pd.cut(
        df_prepare["Power_capped"], bins=bornes_puissance, labels=libelles_puissance,
    )

    # --- Discrétisation de l'ancienneté du permis ---
    bornes_permis = [-1, 2, 5, 10, 100]
    libelles_permis = ["Jeune_permis_0-2", "Intermediaire_3-5", "Confirme_6-10", "Expert_11+"]
    df_prepare["licence_seniority_band"] = pd.cut(
        df_prepare["licence_seniority"], bins=bornes_permis, labels=libelles_permis,
    )

    # --- Discrétisation de l'ancienneté du contrat ---
    bornes_contrat = [-1, 1, 3, 5, df_prepare["contract_age_capped"].max()]
    libelles_contrat = ["Nouveau_0-1", "Recent_2-3", "Fidele_4-5", "Tres_fidele_6+"]
    df_prepare["contract_age_band"] = pd.cut(
        df_prepare["contract_age_capped"], bins=bornes_contrat, labels=libelles_contrat,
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
    """Encode les variables retenues via OneHotEncoder et passthrough numérique.

    Parameters
    ----------
    df:
        DataFrame issu de appliquer_feature_engineering().

    Returns
    -------
    tuple[pd.DataFrame, ColumnTransformer]
        - x_final_df : matrice encodée avec noms de colonnes.
        - preprocesseur : transformateur sklearn ajusté, réutilisable en inférence.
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

    Étapes exécutées :
    1. Chargement de df_clean.parquet depuis le dossier processed.
    2. Feature engineering (bandes, écrêtage, prime pure).
    3. Encodage de la matrice de design.
    4. Split train/test pour le modèle Tweedie (random_state=42).

    Parameters
    ----------
    chemin_donnees:
        Chemin vers le dossier contenant df_clean.parquet.

    Returns
    -------
    ContexteExperience
        Contexte complet prêt à être consommé par modelisation_glm.py.
    """
    donnees = load_processed_data(str(chemin_donnees))
    df = appliquer_feature_engineering(donnees["df"])
    x_final_df, preprocesseur = construire_matrice_design(df)

    # --- Suppression des colonnes non retenues pour Tweedie ---
    x_global_epure = x_final_df.drop(columns=COLONNES_A_SUPPRIMER, errors="ignore")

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
# Inférence sur nouvelles données
# ============================================================

def preprocess_new_data(raw_df: pd.DataFrame, preprocessor) -> pd.DataFrame:
    """Prétraite un nouveau DataFrame avec un préprocesseur déjà fitté.

    Utilisé en production pour scorer de nouvelles polices sans ré-entraîner.

    Parameters
    ----------
    raw_df:
        DataFrame brut après clean_data() et engineer_features().
    preprocessor:
        ColumnTransformer chargé depuis un fichier .joblib.

    Returns
    -------
    pd.DataFrame
        DataFrame prêt à passer dans le GLM Tweedie.
    """
    X = get_feature_matrix(raw_df)
    X_proc = preprocessor.transform(X)
    return _to_dataframe(X_proc, preprocessor)


# ============================================================
# Point d'entrée
# ============================================================

if __name__ == "__main__":
    path = download_raw_data()
    save_processed_data(path)