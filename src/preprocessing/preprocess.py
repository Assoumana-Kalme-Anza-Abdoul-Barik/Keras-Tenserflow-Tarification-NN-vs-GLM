"""
preprocess.py — Pipeline de prétraitement (version épurée)
===========================================================

Workflow
--------
1. save_processed_data(data_path, out_dir)
       → À lancer UNE seule fois.
       → Produit un split unique (même indices pour les 3 cibles),
         3 jeux de features/cibles, 3 preprocessors fittés.

2. load_processed_data(out_dir)
       → Charge tout ce qui est nécessaire pour l'entraînement.

3. preprocess_new_data(raw_df, preprocessor)
       → Prétraite de nouvelles données en production (transform seul).

Corrections vs version précédente
----------------------------------
- Un seul train_test_split → indices cohérents entre les 3 cibles.
- Séparation nette load / clean / engineer / split / fit_transform.
- Suppression des redondances (3 blocs quasi-identiques → boucle).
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


# ── Constantes ───────────────────────────────────────────────────────────────

DATE_COLS = [
    "Date_start_contract", "Date_last_renewal", "Date_next_renewal",
    "Date_birth", "Date_driving_licence", "Date_lapse",
]

# Colonnes à exclure de la matrice X (identifiants, cibles, dates brutes)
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
    """Nettoyage minimal : conversion dates, correction valeurs aberrantes."""
    df = df.copy()
    df["Distribution_channel"] = (
        df["Distribution_channel"].astype(str).replace({"00/01/1900": "unknown"})
    )
    for col in DATE_COLS:
        df[col] = pd.to_datetime(df[col], format="%d/%m/%Y", errors="coerce")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Features métier dérivées des dates.

    age_driver         : âge du conducteur au dernier renouvellement
    licence_seniority  : ancienneté du permis (années)
    contract_age       : ancienneté du contrat (années)
    vehicle_age        : âge du véhicule (années)
    has_lapsed         : indicateur de résiliation passée (0/1)
    """
    df = df.copy()
    ref = df["Date_last_renewal"]
    df["age_driver"]        = (ref - df["Date_birth"]).dt.days / 365.25
    df["licence_seniority"] = (ref - df["Date_driving_licence"]).dt.days / 365.25
    df["contract_age"]      = (ref - df["Date_start_contract"]).dt.days / 365.25
    df["vehicle_age"]       = ref.dt.year - df["Year_matriculation"]
    df["has_lapsed"]        = df["Date_lapse"].notna().astype(int)
    return df


# ── Extraction features / cibles ─────────────────────────────────────────────

def get_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=[c for c in DROP_COLS if c in df.columns])


def _get_targets(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """
    Retourne les 3 cibles sous forme de dict.

    premium_log    : log1p(Premium)          → modèle 1
    premium_direct : Premium brut            → modèle 2
    pure_premium   : log1p(Cost_claims_year) → modèle 3
    """
    return {
        "premium_log":    np.log1p(df["Premium"].values),
        "premium_direct": df["Premium"].values.astype(float),
        "pure_premium":   np.log1p(df["Cost_claims_year"].fillna(0).values),
    }


# ── Pipeline sklearn ──────────────────────────────────────────────────────────

def build_preprocessor(numeric_features: list, categorical_features: list) -> ColumnTransformer:
    return ColumnTransformer(transformers=[
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler",  StandardScaler()),
        ]), numeric_features),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot",  OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical_features),
    ])


def _to_dense(X) -> np.ndarray:
    return X.toarray() if hasattr(X, "toarray") else np.asarray(X)


# ── Sauvegarde (run once) ─────────────────────────────────────────────────────

def save_processed_data(data_path: str, out_dir: str) -> None:
    """
    Prétraite toutes les données et sauvegarde dans out_dir.

    Fichiers produits
    -----------------
    df_clean.parquet / .csv
    X_train_<name>.npy, X_test_<name>.npy       (features prétraitées)
    y_train_<name>.npy, y_test_<name>.npy       (cibles)
    preprocessor_<name>.joblib                  (ColumnTransformer fitté)
    train_idx.npy, test_idx.npy                 (indices du split)
    """
    os.makedirs(out_dir, exist_ok=True)

    # ── 1. Chargement & nettoyage ────────────────────────────────────────────
    print(f"[1/3] Chargement : {data_path}")
    df = engineer_features(clean_data(load_data(data_path)))
    df.to_parquet(os.path.join(out_dir, "df_clean.parquet"), index=True)
    df.to_csv(   os.path.join(out_dir, "df_clean.csv"), index=True, sep=";")
    print(f"      {df.shape[0]:,} lignes, {df.shape[1]} colonnes")

    # ── 2. Split unique (indices partagés entre toutes les cibles) ───────────
    print("[2/3] Split train/test …")
    idx       = np.arange(len(df))
    train_idx, test_idx = train_test_split(idx, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    np.save(os.path.join(out_dir, "train_idx.npy"), train_idx)
    np.save(os.path.join(out_dir, "test_idx.npy"),  test_idx)
    print(f"      Train: {len(train_idx):,} | Test: {len(test_idx):,}")

    X    = get_feature_matrix(df)
    nums = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cats = X.select_dtypes(include=["object"]).columns.tolist()

    X_train_raw = X.iloc[train_idx]
    X_test_raw  = X.iloc[test_idx]
    targets     = _get_targets(df)

    # ── 3. Prétraitement par cible ────────────────────────────────────────────
    print("[3/3] Fit-transform preprocessors …")
    for name, y_all in targets.items():
        prep = build_preprocessor(nums, cats)
        X_tr = _to_dense(prep.fit_transform(X_train_raw))
        X_te = _to_dense(prep.transform(X_test_raw))

        np.save(os.path.join(out_dir, f"X_train_{name}.npy"), X_tr)
        np.save(os.path.join(out_dir, f"X_test_{name}.npy"),  X_te)
        np.save(os.path.join(out_dir, f"y_train_{name}.npy"), y_all[train_idx])
        np.save(os.path.join(out_dir, f"y_test_{name}.npy"),  y_all[test_idx])
        joblib.dump(prep, os.path.join(out_dir, f"preprocessor_{name}.joblib"))
        print(f"      [{name}] → X_train {X_tr.shape}")

    print(f"\n✓ Prétraitement terminé → {out_dir}")


# ── Chargement ────────────────────────────────────────────────────────────────

def load_processed_data(out_dir: str) -> dict:
    """
    Charge tous les artefacts produits par save_processed_data().

    Returns
    -------
    dict avec les clés :
      df,
      train_idx, test_idx,
      preprocessor_<name>,
      X_train_<name>, X_test_<name>, y_train_<name>, y_test_<name>
      pour name in {premium_log, premium_direct, pure_premium}
    """
    npy = lambda f: np.load(os.path.join(out_dir, f))
    jbl = lambda f: joblib.load(os.path.join(out_dir, f))

    names = ["premium_log", "premium_direct", "pure_premium"]
    data  = {
        "df":        pd.read_parquet(os.path.join(out_dir, "df_clean.parquet")),
        "train_idx": npy("train_idx.npy"),
        "test_idx":  npy("test_idx.npy"),
    }
    for name in names:
        data[f"preprocessor_{name}"]  = jbl(f"preprocessor_{name}.joblib")
        data[f"X_train_{name}"]       = npy(f"X_train_{name}.npy")
        data[f"X_test_{name}"]        = npy(f"X_test_{name}.npy")
        data[f"y_train_{name}"]       = npy(f"y_train_{name}.npy")
        data[f"y_test_{name}"]        = npy(f"y_test_{name}.npy")
    return data


# ── Inférence production ──────────────────────────────────────────────────────

def preprocess_new_data(raw_df: pd.DataFrame, preprocessor) -> np.ndarray:
    """
    Applique un preprocessor déjà fitté sur de nouvelles données (transform seul).
    raw_df doit avoir subi clean_data() + engineer_features() au préalable.
    """
    X = get_feature_matrix(raw_df)
    return _to_dense(preprocessor.transform(X))
