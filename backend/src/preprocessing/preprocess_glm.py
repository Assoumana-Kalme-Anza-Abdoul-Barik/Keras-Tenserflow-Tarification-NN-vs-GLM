"""
preprocess_glm.py — Prétraitement des données pour le GLM Tweedie.

Workflow
--------
1. save_processed_data()  ← une seule fois (produit df_clean.parquet)
2. construire_contexte()  ← appelé à chaque entraînement :
   - charge df_clean.parquet
   - feature engineering Tweedie (bandes, écrêtage, prime pure)
   - encodage OHE drop='first'
   - split train/test

Différences avec le pipeline NN
---------------------------------
- Pas de StandardScaler (coefficients GLM directement interprétables)
- OHE avec drop='first' (évite la colinéarité parfaite)
- Cible unique : pure_premium = Cost_claims_year / exposure
- Stockage en parquet (adapté aux DataFrames nommés statsmodels)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# ── Chemins ───────────────────────────────────────────────────────────────────
# backend/src/preprocessing/preprocess_glm.py → parents[2] = backend/

_BACKEND = Path(__file__).resolve().parents[2]

PROCESSED_DIR = str(_BACKEND / "data" / "processed" / "glm")
RAW_DIR       = str(_BACKEND / "data" / "raw")
RAW_FILEPATH  = str(_BACKEND / "data" / "raw" / "insurance.csv")

CHEMIN_DONNEES_DEFAUT = _BACKEND / "data" / "processed" / "glm"


# ── Constantes — chargement brut ──────────────────────────────────────────────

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


# ── Constantes — feature engineering Tweedie ─────────────────────────────────

COLONNES_BINAIRES = ["Payment", "Area", "Second_driver", "has_lapsed"]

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


# ── Structure de données ──────────────────────────────────────────────────────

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


# ── Chargement brut ───────────────────────────────────────────────────────────

def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path, sep=";", na_values=["", "NA"], low_memory=False)


# ── Nettoyage et ingénierie de features brutes ────────────────────────────────

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Distribution_channel"] = (
        df["Distribution_channel"].astype(str).replace({"00/01/1900": "unknown"})
    )
    for col in DATE_COLS:
        df[col] = pd.to_datetime(df[col], format="%d/%m/%Y", errors="coerce")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calcule les variables dérivées nécessaires au modèle Tweedie."""
    df = df.copy()
    ref_date = df["Date_last_renewal"]

    df["age_driver"]        = (ref_date - df["Date_birth"]).dt.days / 365.25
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

    df["Type_risk"] = df["Type_risk"].astype(str)
    df["N_doors"]   = df["N_doors"].replace(0, np.nan)

    return df


def prepare_dataframe(path: str) -> pd.DataFrame:
    return engineer_features(clean_data(load_data(path)))


# ── Extraction de la matrice de features ──────────────────────────────────────

def get_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=[c for c in DROP_COLS if c in df.columns])


# ── Pipeline sklearn ──────────────────────────────────────────────────────────

def get_feature_types(X: pd.DataFrame) -> tuple[list, list]:
    numeric     = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical = X.select_dtypes(include=["object"]).columns.tolist()
    return numeric, categorical


def build_preprocessor(
    numeric_features: list,
    categorical_features: list,
) -> ColumnTransformer:
    """Préprocesseur GLM : imputation médiane + OHE drop='first' (pas de scaling)."""
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
            ]), numeric_features),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot",  OneHotEncoder(drop="first", handle_unknown="ignore",
                                          sparse_output=False)),
            ]), categorical_features),
        ]
    )


def _to_dataframe(X_proc, preprocessor) -> pd.DataFrame:
    return pd.DataFrame(X_proc, columns=preprocessor.get_feature_names_out())


# ── Sauvegarde des données prétraitées ────────────────────────────────────────

def save_processed_data(
    data_path: str = RAW_FILEPATH,
    out_dir:   str = PROCESSED_DIR,
) -> None:
    """Charge, nettoie, enrichit et sauvegarde df_clean dans out_dir.

    Fichiers produits :
      df_clean.parquet  (DataFrame nettoyé + features métier)
      df_clean.csv      (même contenu, lisible dans Excel)
    """
    os.makedirs(out_dir, exist_ok=True)

    print(f"[1/1] Chargement depuis {data_path} …")
    df = prepare_dataframe(data_path)
    df.to_parquet(os.path.join(out_dir, "df_clean.parquet"), index=True)
    df.to_csv(os.path.join(out_dir, "df_clean.csv"), index=True, sep=";")
    print(f"      df_clean.parquet + df_clean.csv ({df.shape[0]:,} lignes)")
    print(f"\n✓ Prétraitement GLM terminé → {out_dir}")


# ── Chargement des données prétraitées ────────────────────────────────────────

def load_processed_data(out_dir: str = PROCESSED_DIR) -> dict:
    """Charge df_clean.parquet.

    Lève FileNotFoundError si absent (lancer save_processed_data d'abord).
    """
    expected = os.path.join(out_dir, "df_clean.parquet")
    if not os.path.exists(expected):
        raise FileNotFoundError(
            f"Données prétraitées introuvables : {expected}\n"
            "Lance d'abord : python src/main_glm.py preprocess"
        )
    return {"df": pd.read_parquet(expected)}


# ── Feature engineering Tweedie ───────────────────────────────────────────────

def appliquer_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Regroupements, écrêtage, discrétisation et calcul de la prime pure."""
    df = df.copy()

    # --- Regroupement des modalités rares ---
    df["Type_risk_grouped"] = df["Type_risk"].replace({"4": "2"})
    mode_dist = df["Distribution_channel"].mode()[0]
    df["Dist_channel_grouped"] = df["Distribution_channel"].replace(
        {"unknown": mode_dist}
    )

    # --- Écrêtage au 99e percentile ---
    for col in ["Power", "Value_vehicle", "contract_age"]:
        plafond = df[col].quantile(0.99)
        df[f"{col}_capped"] = df[col].clip(upper=plafond)

    df["N_claims_past"] = (
        df["N_claims_history"] - df["N_claims_year"]
    ).clip(lower=0)
    df["N_claims_past_capped"] = df["N_claims_past"].clip(
        upper=df["N_claims_past"].quantile(0.99)
    )

    # --- Discrétisation ---
    df["age_driver_band"] = pd.cut(
        df["age_driver"],
        bins=[17, 25, 35, 50, 65, 100],
        labels=["18-25", "26-35", "36-50", "51-65", "65+"],
    )
    df["vehicle_age_band"] = pd.cut(
        df["vehicle_age"],
        bins=[-1, 3, 7, 12, 50],
        labels=["0-3_ans", "4-7_ans", "8-12_ans", "13_ans_et_plus"],
    )
    df["Power_band"] = pd.cut(
        df["Power_capped"],
        bins=[0, 60, 90, 120, df["Power_capped"].max()],
        labels=["Faible_0-60", "Moyenne_61-90", "Forte_91-120", "Très_forte_121+"],
    )
    df["licence_seniority_band"] = pd.cut(
        df["licence_seniority"],
        bins=[-1, 2, 5, 10, 100],
        labels=["Jeune_permis_0-2", "Intermediaire_3-5", "Confirme_6-10", "Expert_11+"],
    )
    df["contract_age_band"] = pd.cut(
        df["contract_age_capped"],
        bins=[-1, 1, 3, 5, df["contract_age_capped"].max()],
        labels=["Nouveau_0-1", "Recent_2-3", "Fidele_4-5", "Tres_fidele_6+"],
    )

    # --- Cible Tweedie ---
    df["pure_premium"] = df["Cost_claims_year"] / df["exposure"]

    return df


# ── Construction de la matrice de design ──────────────────────────────────────

def construire_matrice_design(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, ColumnTransformer]:
    """Encode les variables retenues (OHE drop='first')."""
    x_final = df[VARIABLES_RETENUES].copy()
    preprocesseur = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(drop="first", sparse_output=False),
             VARIABLES_CATEGORIELLES),
            ("num", "passthrough", VARIABLES_NUMERIQUES),
        ]
    )
    x_encode  = preprocesseur.fit_transform(x_final)
    x_final_df = pd.DataFrame(
        x_encode,
        columns=preprocesseur.get_feature_names_out(),
        index=df.index,
    )
    return x_final_df, preprocesseur


# ── Construction du contexte complet ─────────────────────────────────────────

def construire_contexte(
    chemin_donnees: str | Path = CHEMIN_DONNEES_DEFAUT,
) -> ContexteExperience:
    """Orchestre le pipeline complet et retourne le contexte Tweedie.

    Étapes :
    1. Chargement de df_clean.parquet
    2. Feature engineering (bandes, écrêtage, prime pure)
    3. Encodage OHE
    4. Split train/test (random_state=42)
    """
    donnees = load_processed_data(str(chemin_donnees))
    df      = appliquer_feature_engineering(donnees["df"])
    x_final_df, preprocesseur = construire_matrice_design(df)

    x_global_epure = x_final_df.drop(
        columns=COLONNES_A_SUPPRIMER, errors="ignore"
    )

    x_train, x_test, y_train, y_test = train_test_split(
        x_global_epure,
        df["pure_premium"],
        test_size=0.2,
        random_state=42,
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
        x_train_tweedie=x_train,
        x_test_tweedie=x_test,
        y_train_tweedie=y_train,
        y_test_tweedie=y_test,
    )


# ── Inférence sur nouvelles données ──────────────────────────────────────────

def preprocess_new_data(
    raw_df: pd.DataFrame,
    preprocessor: ColumnTransformer,
) -> pd.DataFrame:
    """Applique le préprocesseur fitté à un nouveau DataFrame."""
    X     = get_feature_matrix(raw_df)
    X_proc = preprocessor.transform(X)
    return _to_dataframe(X_proc, preprocessor)
