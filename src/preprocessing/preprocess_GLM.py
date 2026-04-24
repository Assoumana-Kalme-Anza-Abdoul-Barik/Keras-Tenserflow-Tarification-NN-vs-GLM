"""
Prétraitement des données d'assurance pour modèles GLM.

Workflow attendu
----------------
1. Exécuter run_preprocessing_pipeline() une seule fois.
   → Sauvegarde dans data/processed/ :
       - df_clean.parquet          (DataFrame nettoyé + features métier)
       - df_clean.csv              (même contenu, lisible dans Excel/Sheets)
       - X_train/test_frequency.parquet   (features fréquence)
       - y_train/test_frequency.parquet   (cible = N_claims_year)
       - X_train/test_severity.parquet    (features sévérité, filtrés sur sinistrés)
       - y_train/test_severity.parquet    (cible = coût moyen par sinistre)
       - preprocessor_*.joblib            (transformeurs sklearn fittés)

2. L'entraînement GLM charge ces fichiers via load_processed_data().

Différences avec le pipeline NN
-------------------------------
- Pas de log transform sur les cibles (le GLM gère via la fonction de lien)
- Pas de StandardScaler (coefficients GLM interprétables directement)
- OneHotEncoder avec drop='first' (évite la colinéarité parfaite)
- Deux cibles distinctes : fréquence (tous les contrats) et sévérité
  (uniquement les contrats sinistrés, avec cible = coût moyen par sinistre)
- Sauvegarde en parquet (plus pratique que .npy pour GLM avec statsmodels/sklearn)
"""

import os
import numpy as np
import pandas as pd
import joblib
import gdown

from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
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
    "data", "processed"
)

# Google Drive
DRIVE_FILE_ID = "1N5sETk44fpuZ-coIjgfadujY-87mtEV8"
RAW_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data", "raw"
)
RAW_FILEPATH = os.path.join(RAW_DIR, "insurance_data.csv")


# ============================================================
# Téléchargement depuis Google Drive
# ============================================================

def download_raw_data() -> str:
    """Télécharge le CSV depuis Google Drive dans data/raw/ si absent."""
    os.makedirs(RAW_DIR, exist_ok=True)
    if os.path.exists(RAW_FILEPATH):
        print(f"[download] Fichier déjà présent : {RAW_FILEPATH}")
        return RAW_FILEPATH

    print("[download] Téléchargement depuis Google Drive …")
    gdown.download(id=DRIVE_FILE_ID, output=RAW_FILEPATH, quiet=False)
    print(f"[download] Fichier sauvegardé : {RAW_FILEPATH}")
    return RAW_FILEPATH


# ============================================================
# Chargement brut — IDENTIQUE au pipeline NN
# ============================================================

def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path, sep=";", na_values=["", "NA"], low_memory=False)


# ============================================================
# Nettoyage & ingénierie de features — IDENTIQUE au pipeline NN
# ============================================================

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Distribution_channel"] = (
        df["Distribution_channel"].astype(str).replace({"00/01/1900": "unknown"})
    )
    for col in DATE_COLS:
        df[col] = pd.to_datetime(df[col], format="%d/%m/%Y", errors="coerce")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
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
    df["has_lapsed"]  = df["Date_lapse"].notna().astype(int)
    df["exposure"]    = (
        (df["Date_next_renewal"] - df["Date_last_renewal"]).dt.days / 365.25
    ).clip(lower=1e-6)

    # ── Corrections ──────────────────────────────────────────────────────────
    df["Type_risk"] = df["Type_risk"].astype(str)      # catégorielle OHE
    df["N_doors"]   = df["N_doors"].replace(0, np.nan) # 0 aberrant → NaN
    return df


def prepare_dataframe(path: str) -> pd.DataFrame:
    """Charge, nettoie et enrichit le DataFrame en une seule étape."""
    df = load_data(path)
    df = clean_data(df)
    df = engineer_features(df)
    return df


# ============================================================
# Extraction features / cibles — SPÉCIFIQUE GLM
# ============================================================

def get_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=DROP_COLS)


def get_frequency_target(df: pd.DataFrame) -> pd.Series:
    """
    Cible pour le GLM fréquence (Poisson).

    N_claims_year = nombre de sinistres déclarés sur l'année.
    Pas de transformation : le GLM Poisson gère via le lien log.
    """
    return df["N_claims_year"].fillna(0).astype(int)


def get_severity_target(df: pd.DataFrame) -> pd.Series:
    """
    Cible pour le GLM sévérité (Gamma).

    Coût moyen par sinistre = Cost_claims_year / N_claims_year.
    Défini uniquement pour les contrats sinistrés (N_claims_year > 0).
    Pas de transformation : le GLM Gamma gère via le lien log.
    """
    mask = df["N_claims_year"] > 0
    severity = df.loc[mask, "Cost_claims_year"] / df.loc[mask, "N_claims_year"]
    return severity


def get_severity_mask(df: pd.DataFrame) -> pd.Series:
    """Masque booléen des contrats avec au moins un sinistre."""
    return df["N_claims_year"] > 0


# ============================================================
# Pipeline sklearn — SPÉCIFIQUE GLM
# ============================================================

def get_feature_types(X: pd.DataFrame):
    """Retourne (numeric_features, categorical_features)."""
    numeric = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical = X.select_dtypes(include=["object"]).columns.tolist()
    return numeric, categorical


def build_preprocessor(
    numeric_features: list, categorical_features: list
) -> ColumnTransformer:
    """
    Preprocessor adapté aux GLM :
      - Numériques : imputation médiane uniquement (pas de scaling)
      - Catégorielles : imputation mode + OneHot avec drop='first'
        (la modalité de référence est droppée pour éviter la colinéarité parfaite)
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
    """
    Transforme la sortie du ColumnTransformer en DataFrame avec noms de colonnes,
    pratique pour statsmodels et l'interprétation des coefficients GLM.
    """
    feature_names = preprocessor.get_feature_names_out()
    return pd.DataFrame(X_proc, columns=feature_names)


# ============================================================
# Sauvegarde & chargement des données prétraitées
# ============================================================

def save_processed_data(data_path: str, out_dir: str = PROCESSED_DIR) -> None:
    """
    Charge les données brutes, applique le prétraitement GLM et sauvegarde :
      - data/processed/df_clean.parquet (+ .csv)
      - data/processed/X_train_frequency.parquet + y_train_frequency.parquet + ...
      - data/processed/X_train_severity.parquet  + y_train_severity.parquet  + ...
      - data/processed/preprocessor_frequency.joblib
      - data/processed/preprocessor_severity.joblib

    À lancer une seule fois par la personne en charge du prétraitement.
    """
    os.makedirs(out_dir, exist_ok=True)

    # ---- Étape commune : nettoyage + features ----
    print(f"[1/3] Chargement et nettoyage depuis {data_path} …")
    df = prepare_dataframe(data_path)
    df.to_parquet(os.path.join(out_dir, "df_clean.parquet"), index=True)
    df.to_csv(os.path.join(out_dir, "df_clean.csv"), index=True, sep=";")
    print(f"      → df_clean.parquet + df_clean.csv sauvegardés ({df.shape[0]} lignes)")

    X = get_feature_matrix(df)
    numeric_features, categorical_features = get_feature_types(X)

    # ---- GLM Fréquence : tous les contrats ----
    print("[2/3] Prétraitement — GLM fréquence (Poisson) …")
    y_freq = get_frequency_target(df)
    X_train_f, X_test_f, y_train_f, y_test_f = train_test_split(
        X, y_freq, test_size=0.2, random_state=42
    )
    # Exposition alignée sur le split fréquence
    exposure_freq = df["exposure"]
    exp_train_f = exposure_freq.loc[X_train_f.index]
    exp_test_f  = exposure_freq.loc[X_test_f.index]

    exp_train_f.to_frame("exposure").to_parquet(
        os.path.join(out_dir, "exposure_train_frequency.parquet")
    )
    exp_test_f.to_frame("exposure").to_parquet(
        os.path.join(out_dir, "exposure_test_frequency.parquet")
    )


    preprocessor_f = build_preprocessor(numeric_features, categorical_features)
    X_train_f_proc = _to_dataframe(preprocessor_f.fit_transform(X_train_f), preprocessor_f)
    X_test_f_proc  = _to_dataframe(preprocessor_f.transform(X_test_f), preprocessor_f)

    X_train_f_proc.to_parquet(os.path.join(out_dir, "X_train_frequency.parquet"))
    X_test_f_proc.to_parquet(os.path.join(out_dir, "X_test_frequency.parquet"))
    y_train_f.to_frame("N_claims_year").to_parquet(os.path.join(out_dir, "y_train_frequency.parquet"))
    y_test_f.to_frame("N_claims_year").to_parquet(os.path.join(out_dir, "y_test_frequency.parquet"))
    joblib.dump(preprocessor_f, os.path.join(out_dir, "preprocessor_frequency.joblib"))
    print(f"      → fréquence OK ({len(y_train_f)} train / {len(y_test_f)} test)")

    # ---- GLM Sévérité : uniquement les contrats sinistrés ----
    print("[3/3] Prétraitement — GLM sévérité (Gamma) …")
    mask = get_severity_mask(df)
    df_sin = df.loc[mask].copy()
    X_sin = get_feature_matrix(df_sin)
    y_sev = get_severity_target(df)  # déjà filtré sur N_claims_year > 0

    X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(
        X_sin, y_sev, test_size=0.2, random_state=42
    )
    preprocessor_s = build_preprocessor(numeric_features, categorical_features)
    X_train_s_proc = _to_dataframe(preprocessor_s.fit_transform(X_train_s), preprocessor_s)
    X_test_s_proc  = _to_dataframe(preprocessor_s.transform(X_test_s), preprocessor_s)

    X_train_s_proc.to_parquet(os.path.join(out_dir, "X_train_severity.parquet"))
    X_test_s_proc.to_parquet(os.path.join(out_dir, "X_test_severity.parquet"))
    y_train_s.to_frame("avg_claim_cost").to_parquet(os.path.join(out_dir, "y_train_severity.parquet"))
    y_test_s.to_frame("avg_claim_cost").to_parquet(os.path.join(out_dir, "y_test_severity.parquet"))
    joblib.dump(preprocessor_s, os.path.join(out_dir, "preprocessor_severity.joblib"))
    print(f"      → sévérité OK ({len(y_train_s)} train / {len(y_test_s)} test — sinistrés uniquement)")

    print(f"\nPrétraitement GLM terminé. Fichiers dans : {out_dir}")


def load_processed_data(out_dir: str = PROCESSED_DIR) -> dict:
    """
    Charge tous les fichiers prétraités GLM depuis out_dir.
    Si les fichiers n'existent pas encore, lance automatiquement le pipeline
    (téléchargement + preprocessing) avant de charger.

    Returns
    -------
    dict avec les clés :
      df,
      preprocessor_frequency, preprocessor_severity,
      X_train_frequency, X_test_frequency, y_train_frequency, y_test_frequency,
      X_train_severity,  X_test_severity,  y_train_severity,  y_test_severity
    """
    # Si les fichiers n'existent pas, on lance le pipeline complet
    expected_file = os.path.join(out_dir, "df_clean.parquet")
    if not os.path.exists(expected_file):
        print(f"[load] Fichiers prétraités absents dans {out_dir}")
        print("[load] Lancement automatique du pipeline...")
        raw_path = download_raw_data()
        save_processed_data(raw_path, out_dir)

    def pq(name):
        return pd.read_parquet(os.path.join(out_dir, name))

    def jbl(name):
        return joblib.load(os.path.join(out_dir, name))

    return {
        "df": pq("df_clean.parquet"),

        "preprocessor_frequency": jbl("preprocessor_frequency.joblib"),
        "preprocessor_severity":  jbl("preprocessor_severity.joblib"),

        "X_train_frequency": pq("X_train_frequency.parquet"),
        "X_test_frequency":  pq("X_test_frequency.parquet"),
        "y_train_frequency": pq("y_train_frequency.parquet").squeeze(),
        "y_test_frequency":  pq("y_test_frequency.parquet").squeeze(),

        "X_train_severity": pq("X_train_severity.parquet"),
        "X_test_severity":  pq("X_test_severity.parquet"),
        "y_train_severity": pq("y_train_severity.parquet").squeeze(),
        "y_test_severity":  pq("y_test_severity.parquet").squeeze(),
        "exposure_train_frequency": pq("exposure_train_frequency.parquet").squeeze(),
        "exposure_test_frequency":  pq("exposure_test_frequency.parquet").squeeze(),
    }

def preprocess_new_data(raw_df: pd.DataFrame, preprocessor) -> pd.DataFrame:
    """
    Prétraite un nouveau DataFrame (données de production) avec un preprocessor
    déjà fitté, sans ré-entraîner.

    Parameters
    ----------
    raw_df       : DataFrame brut (après clean_data + engineer_features)
    preprocessor : ColumnTransformer chargé depuis un .joblib

    Returns
    -------
    DataFrame prêt à passer dans le GLM (avec noms de colonnes).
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