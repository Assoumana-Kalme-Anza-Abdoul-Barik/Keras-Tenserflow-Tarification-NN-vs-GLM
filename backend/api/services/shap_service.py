"""
shap_service.py — Calcul SHAP pour le réseau de neurones.

Utilise KernelExplainer avec un background kmeans (100 clusters)
pour rester raisonnable en temps de calcul.
"""

from __future__ import annotations

import numpy as np
import shap

from api.services.model_loader import store

_explainer: shap.KernelExplainer | None = None


def _get_explainer() -> shap.KernelExplainer:
    global _explainer
    if _explainer is not None:
        return _explainer

    X_train = store.X_train_nn.astype(np.float32)

    def _predict(X: np.ndarray) -> np.ndarray:
        return store.nn_model.predict(X.astype(np.float32), verbose=0).flatten()

    background = shap.kmeans(X_train, k=100)
    _explainer = shap.KernelExplainer(_predict, background)
    return _explainer


def compute_shap(X: np.ndarray, nsamples: int = 100) -> dict:
    """Calcule les valeurs SHAP pour un batch X (n_samples × n_features).

    Returns
    -------
    dict avec :
      shap_values : list[list[float]]  shape (n_samples, n_features)
      feature_names : list[str]
      base_value : float
    """
    explainer = _get_explainer()
    sv = explainer.shap_values(X.astype(np.float32), nsamples=nsamples)

    return {
        "shap_values":   sv.tolist(),
        "feature_names": store.nn_feature_names,
        "base_value":    float(explainer.expected_value),
    }


def compute_shap_for_sample(n: int = 20, seed: int = 42, nsamples: int = 100) -> dict:
    """Tire n lignes du jeu de test et retourne leurs valeurs SHAP."""
    df_test = store.df_test()
    df_sample = df_test.sample(n=min(n, len(df_test)), random_state=seed).reset_index(drop=True)

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from src.preprocessing.preprocess_nn import engineer_features, clean_data, preprocess_new_data

    df_clean = engineer_features(clean_data(df_sample.copy()))
    X = preprocess_new_data(df_clean, store.nn_preprocessor).astype(np.float32)

    result = compute_shap(X, nsamples=nsamples)
    result["predictions"] = store.nn_model.predict(X, verbose=0).flatten().tolist()
    if "Premium" in df_sample.columns:
        result["y_true"] = df_sample["Premium"].tolist()
    return result
