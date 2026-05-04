"""
model_loader.py — Chargement unique des modèles et artefacts au démarrage de l'API.

Tous les objets lourds (Keras, joblib, DataFrames) sont mis en cache
dans un singleton ModelStore pour ne pas être rechargés à chaque requête.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

BACKEND     = Path(__file__).resolve().parents[2]
METRICS_DIR = BACKEND / "outputs" / "metrics"
MODELS_NN   = BACKEND / "outputs" / "models" / "nn"
MODELS_GLM  = BACKEND / "outputs" / "models" / "glm"
DATA_NN     = BACKEND / "data" / "processed" / "nn"
DATA_GLM    = BACKEND / "data" / "processed" / "glm"


def _load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class ModelStore:
    """Singleton contenant tous les artefacts chargés."""

    _instance: "ModelStore | None" = None

    def __new__(cls) -> "ModelStore":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._loaded = False
        return cls._instance

    def load(self) -> None:
        if self._loaded:
            return

        print("  [ModelStore] Chargement des modèles …")

        # ── Keras NN ──────────────────────────────────────────────────────────
        from tensorflow import keras
        self.nn_model = keras.models.load_model(
            str(MODELS_NN / "model_premium_direct.keras")
        )
        self.nn_preprocessor = joblib.load(MODELS_NN / "preprocesseur.joblib")

        # ── GLM ───────────────────────────────────────────────────────────────
        self.glm_model       = joblib.load(MODELS_GLM / "modele_tweedie.joblib")
        self.glm_preprocessor = joblib.load(MODELS_GLM / "preprocesseur.joblib")

        # ── Données ───────────────────────────────────────────────────────────
        self.df_nn      = pd.read_parquet(DATA_NN / "df_clean.parquet")
        self.test_idx   = np.load(DATA_NN / "test_idx.npy")
        self.X_train_nn = np.load(DATA_NN / "X_train_premium_direct.npy")

        # ── Métriques JSON ────────────────────────────────────────────────────
        self.nn_model_info  = _load_json(METRICS_DIR / "nn_model_info.json")
        self.nn_history     = _load_json(METRICS_DIR / "nn_history.json")
        self.nn_metrics     = _load_json(METRICS_DIR / "nn_metrics.json")

        self.glm_model_info = _load_json(METRICS_DIR / "glm_model_info.json")
        self.glm_metrics    = _load_json(METRICS_DIR / "glm_metrics.json")
        self.glm_coefs      = pd.read_csv(METRICS_DIR / "glm_coefficients.csv").to_dict("records")
        self.glm_calibration     = pd.read_csv(METRICS_DIR / "glm_calibration.csv").to_dict("records")
        self.glm_financial       = _load_json(METRICS_DIR / "glm_financial_balance.json")
        self.glm_segments        = pd.read_csv(METRICS_DIR / "glm_segment_validation.csv").to_dict("records")
        self.glm_gini            = _load_json(METRICS_DIR / "glm_gini.json")

        self.comparison = _load_json(METRICS_DIR / "comparison.json")

        # ── Noms de features NN (pour SHAP) ──────────────────────────────────
        self.nn_feature_names = list(self.nn_preprocessor.get_feature_names_out())

        self._loaded = True
        print("  [ModelStore] ✓ Prêt")

    # ── Accesseurs pratiques ──────────────────────────────────────────────────

    def df_test(self) -> pd.DataFrame:
        return self.df_nn.iloc[self.test_idx].reset_index(drop=True)

    def is_ready(self) -> bool:
        return self._loaded


store = ModelStore()
