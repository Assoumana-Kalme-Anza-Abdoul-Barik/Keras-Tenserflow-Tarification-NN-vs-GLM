"""
main_nn.py — Pipeline NN tarification directe (M2 Premium brut)
================================================================

Appelé par src/main.py via : python src/main.py nn <commande>

Commandes disponibles
---------------------
  preprocess   ← une seule fois
  train        ← entraîne et sauvegarde le modèle
  predict      ← prédit sur les données par défaut
  predict csv  ← prédit sur un nouveau fichier
  all          ← enchaîne les 3 étapes
"""

import os
import sys
import numpy as np
import pandas as pd
import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing.preprocess_nn import (
    save_processed_data, load_processed_data,
    load_data, clean_data, engineer_features, preprocess_new_data,
)
from src.models.model_nn          import build_model, get_callbacks
from src.utils.helpers         import predict, save_model, load_model, plot_training_history
from src.evaluation.metrics    import compute_metrics, print_metrics, save_predictions

# ── Config ────────────────────────────────────────────────────────────────────

DATA_PATH     = "data/raw/insurance.csv"
PROCESSED_DIR = "data/processed/nn"
MODELS_DIR    = "outputs/models/nn"
PLOTS_DIR     = "outputs/plots/nn"
PREDS_DIR     = "data/processed/nn"

USAGE_NN = """
Usage NN :
  python src/main.py nn preprocess
  python src/main.py nn train
  python src/main.py nn predict
  python src/main.py nn predict mon_fichier.csv
  python src/main.py nn all
"""

# ── GPU Metal (Mac M2) ────────────────────────────────────────────────────────

def _setup_gpu() -> None:
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        tf.config.experimental.set_memory_growth(gpus[0], True)
        print(f"✓ GPU Metal actif : {gpus[0].name}")
    else:
        print("  CPU uniquement")


# ── Étapes ────────────────────────────────────────────────────────────────────

def step_preprocess() -> None:
    print("\n" + "="*50)
    print("  [NN] PRÉTRAITEMENT")
    print("="*50)
    save_processed_data(DATA_PATH, PROCESSED_DIR)


def step_train() -> None:
    print("\n" + "="*50)
    print("  [NN] ENTRAÎNEMENT — M2 Premium direct")
    print("="*50)
    _setup_gpu()

    d = load_processed_data(PROCESSED_DIR)

    model = build_model(input_dim=d["X_train"].shape[1])
    model.summary()

    history = model.fit(
        d["X_train"], d["y_train"],
        validation_split = 0.2,
        epochs           = 100,
        batch_size       = 512,
        callbacks        = get_callbacks(),
        verbose          = 1,
    )

    plot_training_history(history, out_dir=PLOTS_DIR)

    y_pred  = predict(model, d["X_test"])
    metrics = compute_metrics(d["y_test"], y_pred)
    print_metrics(metrics)
    save_predictions(d["y_test"], y_pred,
                     os.path.join(PREDS_DIR, "predictions_nn.csv"))
    save_model(model, "model_premium_direct", out_dir=MODELS_DIR)

    print("\n✓ Modèle sauvegardé. Lance : python src/main.py nn predict")


def step_predict(data_path: str = DATA_PATH) -> None:
    print("\n" + "="*50)
    print("  [NN] PRÉDICTION")
    print("="*50)
    import joblib

    model = load_model("model_premium_direct", out_dir=MODELS_DIR)
    prep  = joblib.load(os.path.join(PROCESSED_DIR, "preprocessor.joblib"))

    raw_df = engineer_features(clean_data(load_data(data_path)))
    X_new  = preprocess_new_data(raw_df, prep)
    preds  = predict(model, X_new)

    result = pd.DataFrame({"Prime_predite_NN": preds.round(2)})
    if "Premium" in raw_df.columns:
        result.insert(0, "Prime_reelle", raw_df["Premium"].values)
        print_metrics(compute_metrics(raw_df["Premium"].values, preds))

    out = os.path.join(PREDS_DIR, "predictions_nn_nouvelles.csv")
    result.to_csv(out, index=False)
    print(f"✓ Prédictions sauvegardées : {out}")
    print(result.head(10).to_string())


# ── Dispatcher ────────────────────────────────────────────────────────────────

def main_nn(args: list[str]) -> None:
    if not args:
        print(USAGE_NN); sys.exit(1)

    cmd = args[0].lower()

    if   cmd == "preprocess": step_preprocess()
    elif cmd == "train":       step_train()
    elif cmd == "predict":
        path = args[1] if len(args) > 1 else DATA_PATH
        step_predict(path)
    elif cmd == "all":
        step_preprocess(); step_train(); step_predict()
    else:
        print(f"Commande inconnue : '{cmd}'"); print(USAGE_NN); sys.exit(1)
