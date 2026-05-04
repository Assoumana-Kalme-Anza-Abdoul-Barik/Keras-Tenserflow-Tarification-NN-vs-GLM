"""
nn_service.py — Prédiction NN et métriques sur un batch de données.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from api.services.model_loader import store


def predict_batch(df_raw: pd.DataFrame) -> np.ndarray:
    """Transforme un DataFrame brut et retourne les prédictions NN (Prime brute €)."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

    from src.preprocessing.preprocess_nn import engineer_features, clean_data, preprocess_new_data

    df_clean = engineer_features(clean_data(df_raw.copy()))
    X = preprocess_new_data(df_clean, store.nn_preprocessor)
    preds = store.nn_model.predict(X, verbose=0).flatten()
    return preds


def sample_and_predict(n: int = 100, seed: int = 42) -> dict:
    """Tire n lignes aléatoires du jeu de test, prédit, calcule les métriques."""
    from src.evaluation.metrics import compute_metrics

    df_test = store.df_test()
    df_sample = df_test.sample(n=min(n, len(df_test)), random_state=seed).reset_index(drop=True)

    preds = predict_batch(df_sample)

    result = {"predictions": preds.tolist(), "sample": df_sample.to_dict(orient="records")}

    if "Premium" in df_sample.columns:
        y_true = df_sample["Premium"].values.astype(float)
        metrics = compute_metrics(y_true, preds)
        result["metrics"] = {k: float(v) for k, v in metrics.items()}

    return result
