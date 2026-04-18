"""
Prétraitement des données d'assurance.

Workflow attendu
----------------
1. Exécuter run_preprocessing_pipeline() une seule fois.
   → Sauvegarde dans data/processed/ :
       - df_clean.parquet          (DataFrame nettoyé + features métier, pour l'entraînement)
       - df_clean.csv              (même contenu, lisible directement dans Excel/Sheets)
       - X_train/test_*.npy        (matrices prétraitées)
       - y_train/test_*.npy        (cibles)
       - preprocessor_*.joblib     (transformeurs sklearn fittés)
       - test_f_indices.npy        (index du jeu de test fréquence)

2. L'entraînement et la prédiction chargent ces fichiers via load_processed_data().
   Personne n'a besoin de relancer le prétraitement.
"""

import os
import numpy as np
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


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


# ============================================================
# Chargement brut
# ============================================================

def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path, sep=";", na_values=["", "NA"], low_memory=False)


# ============================================================
# Nettoyage & ingénierie de features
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
    df["licence_seniority"] = (ref_date - df["Date_driving_licence"]).dt.days / 365.25
    df["contract_age"] = (ref_date - df["Date_start_contract"]).dt.days / 365.25
    df["vehicle_age"] = ref_date.dt.year - df["Year_matriculation"]
    df["has_lapsed"] = df["Date_lapse"].notna().astype(int)
    return df


def prepare_dataframe(path: str) -> pd.DataFrame:
    """Charge, nettoie et enrichit le DataFrame en une seule étape."""
    df = load_data(path)
    df = clean_data(df)
    df = engineer_features(df)
    return df


# ============================================================
# Extraction features / cibles
# ============================================================

def get_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=DROP_COLS)


def get_premium_target(df: pd.DataFrame, log_transform: bool = True) -> pd.Series:
    y = df["Premium"].copy()
    return np.log1p(y) if log_transform else y


def get_pure_premium_target(df: pd.DataFrame, log_transform: bool = True) -> pd.Series:
    """
    Retourne la cible pour le modèle prime pure directe.

    La prime pure = Cost_claims_year (coût total des sinistres sur l'année).
    Les contrats sans sinistre ont une valeur 0.
    log1p est appliqué pour réduire l'asymétrie de la distribution.
    """
    y = df["Cost_claims_year"].fillna(0).astype(float)
    return np.log1p(y) if log_transform else y


# ============================================================
# Pipeline sklearn
# ============================================================

def get_feature_types(X: pd.DataFrame):
    """Retourne (numeric_features, categorical_features)."""
    numeric = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical = X.select_dtypes(include=["object"]).columns.tolist()
    return numeric, categorical


def build_preprocessor(
    numeric_features: list, categorical_features: list
) -> ColumnTransformer:
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )


# ============================================================
# Sauvegarde & chargement des données prétraitées
# ============================================================

def _to_dense(X) -> np.ndarray:
    return X.toarray() if hasattr(X, "toarray") else X


def save_processed_data(data_path: str, out_dir: str = PROCESSED_DIR) -> None:
    """
    Charge les données brutes, applique tout le prétraitement et sauvegarde :
      - data/processed/df_clean.parquet
      - data/processed/X_train_premium.npy  + y_train_premium.npy  + ...
      - data/processed/X_train_pure_premium.npy + y_train_pure_premium.npy + ...
      - data/processed/preprocessor_premium.joblib
      - data/processed/preprocessor_pure_premium.joblib

    À lancer une seule fois par la personne en charge du prétraitement.
    """
    os.makedirs(out_dir, exist_ok=True)

    print(f"[1/3] Chargement et nettoyage depuis {data_path} …")
    df = prepare_dataframe(data_path)
    df.to_parquet(os.path.join(out_dir, "df_clean.parquet"), index=True)
    df.to_csv(os.path.join(out_dir, "df_clean.csv"), index=True, sep=";")
    print(f"      → df_clean.parquet + df_clean.csv sauvegardés ({df.shape[0]} lignes)")

    X = get_feature_matrix(df)
    numeric_features, categorical_features = get_feature_types(X)

    # ---- Prime directe ----
    print("[2/3] Prétraitement — prime directe …")
    y_log = get_premium_target(df, log_transform=True)
    X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(
        X, y_log, test_size=0.2, random_state=42
    )
    preprocessor_p = build_preprocessor(numeric_features, categorical_features)
    X_train_p_proc = _to_dense(preprocessor_p.fit_transform(X_train_p))
    X_test_p_proc = _to_dense(preprocessor_p.transform(X_test_p))

    np.save(os.path.join(out_dir, "X_train_premium.npy"), X_train_p_proc)
    np.save(os.path.join(out_dir, "X_test_premium.npy"),  X_test_p_proc)
    np.save(os.path.join(out_dir, "y_train_premium.npy"), y_train_p.values)
    np.save(os.path.join(out_dir, "y_test_premium.npy"),  y_test_p.values)
    joblib.dump(preprocessor_p, os.path.join(out_dir, "preprocessor_premium.joblib"))
    print("      → prime directe OK")

    # ---- Premium sans log ----
    print("[3/4] Prétraitement — premium sans log …")
    y_direct = get_premium_target(df, log_transform=False)
    X_train_d, X_test_d, y_train_d, y_test_d = train_test_split(
        X, y_direct, test_size=0.2, random_state=42
    )
    preprocessor_d = build_preprocessor(numeric_features, categorical_features)
    X_train_d_proc = _to_dense(preprocessor_d.fit_transform(X_train_d))
    X_test_d_proc  = _to_dense(preprocessor_d.transform(X_test_d))

    np.save(os.path.join(out_dir, "X_train_premium_direct.npy"), X_train_d_proc)
    np.save(os.path.join(out_dir, "X_test_premium_direct.npy"),  X_test_d_proc)
    np.save(os.path.join(out_dir, "y_train_premium_direct.npy"), y_train_d.values)
    np.save(os.path.join(out_dir, "y_test_premium_direct.npy"),  y_test_d.values)
    joblib.dump(preprocessor_d, os.path.join(out_dir, "preprocessor_premium_direct.joblib"))
    print("      → premium direct OK")

    # ---- Prime pure directe ----
    print("[4/4] Prétraitement — prime pure directe …")
    y_pure = get_pure_premium_target(df, log_transform=True)
    X_train_pp, X_test_pp, y_train_pp, y_test_pp = train_test_split(
        X, y_pure, test_size=0.2, random_state=42
    )
    preprocessor_pp = build_preprocessor(numeric_features, categorical_features)
    X_train_pp_proc = _to_dense(preprocessor_pp.fit_transform(X_train_pp))
    X_test_pp_proc  = _to_dense(preprocessor_pp.transform(X_test_pp))

    np.save(os.path.join(out_dir, "X_train_pure_premium.npy"), X_train_pp_proc)
    np.save(os.path.join(out_dir, "X_test_pure_premium.npy"),  X_test_pp_proc)
    np.save(os.path.join(out_dir, "y_train_pure_premium.npy"), y_train_pp.values)
    np.save(os.path.join(out_dir, "y_test_pure_premium.npy"),  y_test_pp.values)
    joblib.dump(preprocessor_pp, os.path.join(out_dir, "preprocessor_pure_premium.joblib"))
    print("      → prime pure OK")

    print(f"\nPrétraitement terminé. Fichiers dans : {out_dir}")


def load_processed_data(out_dir: str = PROCESSED_DIR) -> dict:
    """
    Charge tous les fichiers prétraités depuis out_dir.

    Returns
    -------
    dict avec les clés :
      df,
      preprocessor_premium, preprocessor_premium_direct, preprocessor_pure_premium,
      X_train_premium, X_test_premium, y_train_premium, y_test_premium,
      X_train_premium_direct, X_test_premium_direct, y_train_premium_direct, y_test_premium_direct,
      X_train_pure_premium, X_test_pure_premium, y_train_pure_premium, y_test_pure_premium
    """
    def npy(name):
        return np.load(os.path.join(out_dir, name))

    def jbl(name):
        return joblib.load(os.path.join(out_dir, name))

    return {
        "df": pd.read_parquet(os.path.join(out_dir, "df_clean.parquet")),

        "preprocessor_premium":        jbl("preprocessor_premium.joblib"),
        "preprocessor_premium_direct": jbl("preprocessor_premium_direct.joblib"),
        "preprocessor_pure_premium":   jbl("preprocessor_pure_premium.joblib"),

        "X_train_premium": npy("X_train_premium.npy"),
        "X_test_premium":  npy("X_test_premium.npy"),
        "y_train_premium": npy("y_train_premium.npy"),
        "y_test_premium":  npy("y_test_premium.npy"),

        "X_train_premium_direct": npy("X_train_premium_direct.npy"),
        "X_test_premium_direct":  npy("X_test_premium_direct.npy"),
        "y_train_premium_direct": npy("y_train_premium_direct.npy"),
        "y_test_premium_direct":  npy("y_test_premium_direct.npy"),

        "X_train_pure_premium": npy("X_train_pure_premium.npy"),
        "X_test_pure_premium":  npy("X_test_pure_premium.npy"),
        "y_train_pure_premium": npy("y_train_pure_premium.npy"),
        "y_test_pure_premium":  npy("y_test_pure_premium.npy"),
    }


def preprocess_new_data(raw_df: pd.DataFrame, preprocessor) -> np.ndarray:
    """
    Prétraite un nouveau DataFrame (données de production) avec un preprocessor
    déjà fitté, sans ré-entraîner.

    Parameters
    ----------
    raw_df       : DataFrame brut (après clean_data + engineer_features)
    preprocessor : ColumnTransformer chargé depuis un .joblib

    Returns
    -------
    np.ndarray dense prêt à passer dans le modèle Keras
    """
    X = get_feature_matrix(raw_df)
    X_proc = preprocessor.transform(X)
    return X_proc.toarray() if hasattr(X_proc, "toarray") else X_proc
