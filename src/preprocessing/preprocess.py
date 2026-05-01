"""
preprocess.py — Prétraitement pour la tarification directe (M2)

Workflow
--------
  python src/main.py preprocess   ← une seule fois
"""

import os
import numpy as np
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ── Constantes ────────────────────────────────────────────────────────────────

DATE_COLS = [
    "Date_start_contract", "Date_last_renewal", "Date_next_renewal",
    "Date_birth", "Date_driving_licence", "Date_lapse",
]

DROP_COLS = [
    "ID", "Premium", "N_claims_year", "Cost_claims_year",
    "Date_start_contract", "Date_last_renewal", "Date_next_renewal",
    "Date_birth", "Date_driving_licence", "Date_lapse",
]

RANDOM_STATE = 42
TEST_SIZE    = 0.2


# ── Chargement & nettoyage ────────────────────────────────────────────────────

def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path, sep=";", na_values=["", "NA"], low_memory=False)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Distribution_channel"] = (
        df["Distribution_channel"].astype(str).replace({"00/01/1900": "unknown"})
    )
    for col in DATE_COLS:
        df[col] = pd.to_datetime(df[col], format="%d/%m/%Y", errors="coerce")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df  = df.copy()
    ref = df["Date_last_renewal"]
    df["age_driver"]        = (ref - df["Date_birth"]).dt.days / 365.25
    df["licence_seniority"] = (ref - df["Date_driving_licence"]).dt.days / 365.25
    df["contract_age"]      = (ref - df["Date_start_contract"]).dt.days / 365.25
    df["vehicle_age"]       = ref.dt.year - df["Year_matriculation"]
    df["has_lapsed"]        = df["Date_lapse"].notna().astype(int)
    return df


# ── Features / cible ─────────────────────────────────────────────────────────

def get_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=[c for c in DROP_COLS if c in df.columns])


def get_target(df: pd.DataFrame) -> np.ndarray:
    """Cible : Premium brut (€), sans transformation."""
    return df["Premium"].values.astype(float)


# ── Pipeline sklearn ──────────────────────────────────────────────────────────

def _build_preprocessor(num_features: list, cat_features: list) -> ColumnTransformer:
    return ColumnTransformer(transformers=[
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler",  StandardScaler()),
        ]), num_features),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot",  OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cat_features),
    ])


def _to_dense(X) -> np.ndarray:
    return X.toarray() if hasattr(X, "toarray") else np.asarray(X)


# ── Sauvegarde (run once) ─────────────────────────────────────────────────────

def save_processed_data(data_path: str, out_dir: str) -> None:
    """
    Charge, nettoie, split et sauvegarde les artefacts dans out_dir.

    Fichiers produits
    -----------------
    df_clean.parquet / df_clean.csv
    X_train.npy, X_test.npy
    y_train.npy, y_test.npy
    preprocessor.joblib
    """
    os.makedirs(out_dir, exist_ok=True)

    print(f"[1/3] Chargement : {data_path}")
    df = engineer_features(clean_data(load_data(data_path)))
    df.to_parquet(os.path.join(out_dir, "df_clean.parquet"), index=True)
    df.to_csv(    os.path.join(out_dir, "df_clean.csv"), index=True, sep=";")
    print(f"      {df.shape[0]:,} lignes · {df.shape[1]} colonnes")

    print("[2/3] Split train/test …")
    idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(idx, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    print(f"      Train : {len(train_idx):,}  |  Test : {len(test_idx):,}")

    X    = get_feature_matrix(df)
    nums = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cats = X.select_dtypes(include=["object"]).columns.tolist()
    y    = get_target(df)

    print("[3/3] Fit-transform …")
    prep = _build_preprocessor(nums, cats)
    X_tr = _to_dense(prep.fit_transform(X.iloc[train_idx]))
    X_te = _to_dense(prep.transform(X.iloc[test_idx]))

    np.save(os.path.join(out_dir, "X_train.npy"), X_tr)
    np.save(os.path.join(out_dir, "X_test.npy"),  X_te)
    np.save(os.path.join(out_dir, "y_train.npy"), y[train_idx])
    np.save(os.path.join(out_dir, "y_test.npy"),  y[test_idx])
    joblib.dump(prep, os.path.join(out_dir, "preprocessor.joblib"))

    print(f"      X_train : {X_tr.shape}")
    print(f"\n✓ Prétraitement terminé → {out_dir}")


# ── Chargement ────────────────────────────────────────────────────────────────

def load_processed_data(out_dir: str) -> dict:
    """Charge les artefacts produits par save_processed_data()."""
    npy = lambda f: np.load(os.path.join(out_dir, f))
    return {
        "X_train":      npy("X_train.npy"),
        "X_test":       npy("X_test.npy"),
        "y_train":      npy("y_train.npy"),
        "y_test":       npy("y_test.npy"),
        "preprocessor": joblib.load(os.path.join(out_dir, "preprocessor.joblib")),
    }


# ── Inférence production ──────────────────────────────────────────────────────

def preprocess_new_data(raw_df: pd.DataFrame, preprocessor) -> np.ndarray:
    """Transform seul — ne pas appeler fit_transform en production."""
    return _to_dense(preprocessor.transform(get_feature_matrix(raw_df)))
