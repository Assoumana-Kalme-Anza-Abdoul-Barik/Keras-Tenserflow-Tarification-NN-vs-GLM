"""
glm_service.py — Prédiction GLM Tweedie et métriques sur un batch.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from api.services.model_loader import store
from src.preprocessing.preprocess_glm import (
    appliquer_feature_engineering,
    construire_matrice_design,
    VARIABLES_RETENUES,
    COLONNES_A_SUPPRIMER,
    prepare_dataframe,
)


def _build_design_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Applique feature engineering + préprocesseur GLM → matrice statsmodels."""
    df_fe = appliquer_feature_engineering(df.copy())
    x_final = df_fe[VARIABLES_RETENUES].copy()
    x_enc = store.glm_preprocessor.transform(x_final)
    x_df = pd.DataFrame(
        x_enc,
        columns=store.glm_preprocessor.get_feature_names_out(),
        index=df_fe.index,
    )
    x_epure = x_df.drop(columns=COLONNES_A_SUPPRIMER, errors="ignore")
    return sm.add_constant(x_epure, has_constant="add"), df_fe


def predict_batch(df_raw: pd.DataFrame) -> np.ndarray:
    """Retourne les prédictions GLM (prime pure €/exposition)."""
    x_sm, _ = _build_design_matrix(df_raw)
    return store.glm_model.predict(x_sm).values


def sample_and_predict(n: int = 100, seed: int = 42) -> dict:
    """Tire n lignes du jeu de test GLM, prédit, calcule les métriques."""
    from src.evaluation.evaluation_glm import evaluer_predictions_complet
    from src.models.model_glm import ResultatsModeleTweedie, ContexteExperience
    from src.preprocessing.preprocess_glm import construire_contexte, CHEMIN_DONNEES_DEFAUT

    contexte = construire_contexte(chemin_donnees=CHEMIN_DONNEES_DEFAUT)

    # Tirage dans le jeu de test
    n_test = len(contexte.y_test_tweedie)
    rng = np.random.default_rng(seed)
    idx = rng.choice(n_test, size=min(n, n_test), replace=False)
    idx_sorted = np.sort(idx)

    y_sample = contexte.y_test_tweedie.iloc[idx_sorted]
    x_sample = contexte.x_test_tweedie.iloc[idx_sorted]
    x_sm = sm.add_constant(x_sample, has_constant="add")
    preds = pd.Series(
        store.glm_model.predict(x_sm).values,
        index=y_sample.index,
        name="prime_pure_predite",
    )

    tweedie_sample = ResultatsModeleTweedie(
        resultat=store.glm_model,
        x_train_sm=None,
        x_test_sm=x_sm,
        predictions_test=preds,
    )

    # Contexte minimal pour evaluer_predictions_complet
    class _CtxProxy:
        def __init__(self):
            self.y_test_tweedie = y_sample

    metrics_raw = {
        "mae":   float(np.mean(np.abs(y_sample.values - preds.values))),
        "rmse":  float(np.sqrt(np.mean((y_sample.values - preds.values) ** 2))),
    }
    mask = y_sample.values > 0
    if mask.any():
        metrics_raw["mape_sinistres"] = float(
            np.mean(np.abs((y_sample.values[mask] - preds.values[mask]) / y_sample.values[mask])) * 100
        )

    return {
        "predictions": preds.tolist(),
        "y_true":      y_sample.tolist(),
        "metrics":     metrics_raw,
    }
