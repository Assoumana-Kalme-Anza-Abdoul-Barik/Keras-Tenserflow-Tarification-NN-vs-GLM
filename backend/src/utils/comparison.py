"""
comparison.py — Génère un fichier de comparaison unifié NN vs GLM.

Appelé automatiquement à la fin de chaque entraînement.
Si les métriques de l'autre modèle ne sont pas encore disponibles,
la section correspondante est marquée null dans le JSON.

Sorties
-------
  backend/outputs/metrics/comparison.json
  backend/outputs/metrics/comparison.csv
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

BACKEND     = Path(__file__).resolve().parents[2]
METRICS_DIR = BACKEND / "outputs" / "metrics"


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def generate_comparison() -> dict:
    """
    Lit nn_model_info.json et glm_model_info.json et produit
    comparison.json / comparison.csv.

    La section d'un modèle est null si son fichier est absent.
    """
    nn_info  = _load_json(METRICS_DIR / "nn_model_info.json")
    glm_info = _load_json(METRICS_DIR / "glm_model_info.json")

    comparison = {
        "note": (
            "Cibles différentes : NN prédit Premium (€) brut, "
            "GLM prédit pure_premium (€/exposition). "
            "Les métriques absolues (MAE, RMSE) ne sont pas directement comparables. "
            "R², MAPE et Gini sont comparables."
        ),
        "nn": _build_nn_section(nn_info),
        "glm": _build_glm_section(glm_info),
    }

    _save(comparison)
    return comparison


def _build_nn_section(info: dict | None) -> dict | None:
    if info is None:
        return None

    train = info.get("train_metrics", {})
    test  = info.get("test_metrics", {})

    return {
        "model_type":        info.get("model_type"),
        "target":            info.get("target"),
        "description":       info.get("description"),
        "architecture": {
            "input_dim":         info.get("input_dim"),
            "hidden_layers":     info.get("hidden_layers"),
            "output_activation": info.get("output_activation"),
            "optimizer":         info.get("optimizer"),
            "learning_rate":     info.get("learning_rate"),
            "loss_function":     info.get("loss_function"),
            "total_params":      info.get("total_params"),
            "trainable_params":  info.get("trainable_params"),
        },
        "data": {
            "n_train": info.get("n_train"),
            "n_test":  info.get("n_test"),
        },
        "train_metrics": {
            "best_epoch":   info.get("best_epoch"),
            "epochs_run":   info.get("epochs_run"),
            "loss_mse":     train.get("loss_mse"),
            "mae":          train.get("mae"),
            "val_loss_mse": train.get("val_loss_mse"),
            "val_mae":      train.get("val_mae"),
        },
        "test_metrics": {
            "mae":   test.get("mae"),
            "rmse":  test.get("rmse"),
            "r2":    test.get("r2"),
            "mape":  test.get("mape"),
            "gini":  test.get("gini"),
        },
    }


def _build_glm_section(info: dict | None) -> dict | None:

    if info is None:
        return None

    train = info.get("train_metrics", {})
    test  = info.get("test_metrics", {})

    return {
        "model_type":  info.get("model_type"),
        "target":      info.get("target"),
        "description": info.get("description"),
        "architecture": {
            "family":         info.get("family"),
            "var_power":      info.get("var_power"),
            "link":           info.get("link"),
            "n_features":     info.get("n_features"),
            "feature_names":  info.get("feature_names"),
        },
        "data": {
            "n_train": info.get("n_train"),
            "n_test":  info.get("n_test"),
        },
        "train_metrics": {
            "deviance":       train.get("deviance"),
            "null_deviance":  train.get("null_deviance"),
            "pseudo_r2_cs":   train.get("pseudo_r2_cs"),
            "aic":            train.get("aic"),
            "bic_llf":        train.get("bic_llf"),
            "log_likelihood": train.get("log_likelihood"),
            "n_iterations":   train.get("n_iterations"),
        },
        "test_metrics": {
            "mae":             test.get("mae"),
            "rmse":            test.get("rmse"),
            "r2":              test.get("r2"),
            "mape_sinistres":  test.get("mape_sinistres"),
            "gini":            test.get("gini"),
            "pct_zero_claims": test.get("pct_zero_claims"),
        },
    }


def _save(comparison: dict) -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    # JSON
    json_path = METRICS_DIR / "comparison.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2, ensure_ascii=False)

    # CSV — vue à plat côte à côte pour l'API
    rows = []
    for model_key in ("nn", "glm"):
        section = comparison.get(model_key)
        if section is None:
            continue
        base = {
            "model":       model_key.upper(),
            "model_type":  section.get("model_type", ""),
            "target":      section.get("target", ""),
        }
        for split in ("train_metrics", "test_metrics"):
            for metric, value in (section.get(split) or {}).items():
                rows.append({
                    **base,
                    "split":  split.replace("_metrics", ""),
                    "metric": metric,
                    "value":  value,
                })

    if rows:
        pd.DataFrame(rows).to_csv(METRICS_DIR / "comparison.csv", index=False)

    print(f"  Comparaison → comparison.json  |  comparison.csv")
