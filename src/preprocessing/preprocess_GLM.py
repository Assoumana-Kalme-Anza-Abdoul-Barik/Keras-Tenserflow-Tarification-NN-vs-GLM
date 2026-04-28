"""Prétraitement des données d'assurance pour le modèle GLM Tweedie.

Workflow attendu
----------------
1. Exécuter save_processed_data() une seule fois.
   → Sauvegarde dans data/processed/ :
       - df_clean.parquet   (DataFrame nettoyé + features métier)
       - df_clean.csv       (même contenu, lisible dans Excel/Sheets)

2. Le module de modélisation charge ces fichiers via load_processed_data().

Différences avec le pipeline NN
--------------------------------
- Pas de log transform sur la cible (le GLM Tweedie gère via la fonction de lien)
- Pas de StandardScaler (coefficients GLM interprétables directement)
- OneHotEncoder avec drop='first' (évite la colinéarité parfaite)
- Cible unique : prime pure = Cost_claims_year / exposure
- Sauvegarde en parquet (plus pratique que .npy pour statsmodels)
"""

import os

import gdown
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# ============================================================
# Constantes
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

# Google Drive
DRIVE_FILE_ID = "1N5sETk44fpuZ-coIjgfadujY-87mtEV8"
RAW_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data", "raw",
)
RAW_FILEPATH = os.path.join(RAW_DIR, "insurance_data.csv")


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
# Nettoyage et ingénierie de features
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