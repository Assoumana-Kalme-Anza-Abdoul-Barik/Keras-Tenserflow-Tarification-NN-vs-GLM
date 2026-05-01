"""
main.py — Tarification directe par réseau de neurones (M2)
==========================================================

Usage
-----
  python src/main.py preprocess          ← une seule fois
  python src/main.py train               ← entraîne et sauvegarde
  python src/main.py predict             ← prédit sur les données par défaut
  python src/main.py predict data.csv    ← prédit sur un nouveau fichier
  python src/main.py all                 ← enchaîne les 3 étapes
"""

import os, sys
import numpy as np
import pandas as pd
import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing.preprocess import (
    save_processed_data, load_processed_data,
    load_data, clean_data, engineer_features, preprocess_new_data,
)
from src.models.model      import build_model, get_callbacks
from src.utils.helpers     import predict, save_model, load_model, plot_training_history
from src.evaluation.metrics import compute_metrics, print_metrics, save_predictions

# ── Config ────────────────────────────────────────────────────────────────────

DATA_PATH     = "data/raw/insurance.csv"
PROCESSED_DIR = "data/processed"
MODELS_DIR    = "outputs/models"
PLOTS_DIR     = "outputs/plots"
PREDS_DIR     = "data/processed"

# ── GPU Metal (Mac M2) ────────────────────────────────────────────────────────

def _setup_gpu():
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        tf.config.experimental.set_memory_growth(gpus[0], True)
        print(f"✓ GPU Metal actif : {gpus[0].name}")
    else:
        print("  CPU uniquement")


# ── Étape 1 — Prétraitement ───────────────────────────────────────────────────

def step_preprocess():
    print("\n" + "="*50)
    print("  PRÉTRAITEMENT")
    print("="*50)
    save_processed_data(DATA_PATH, PROCESSED_DIR)


# ── Étape 2 — Entraînement ────────────────────────────────────────────────────

def step_train():
    print("\n" + "="*50)
    print("  ENTRAÎNEMENT — Model Premium direct")
    print("="*50)
    _setup_gpu()

    d = load_processed_data(PROCESSED_DIR)

    model = build_model(input_dim=d["X_train"].shape[1])
    model.summary()

    history = model.fit(
        d["X_train"], d["y_train"],
        validation_split = 0.2,
        epochs           = 50,
        batch_size       = 512,
        callbacks        = get_callbacks(),
        verbose          = 1,
    )

    plot_training_history(history, out_dir=PLOTS_DIR)

    y_pred = predict(model, d["X_test"])
    metrics = compute_metrics(d["y_test"], y_pred)
    print_metrics(metrics)
    save_predictions(d["y_test"], y_pred,
                     os.path.join(PREDS_DIR, "predictions.csv"))
    save_model(model, "model_premium_direct", out_dir=MODELS_DIR)

    print("\n✓ Terminé. Lance : python src/main.py predict")


# ── Étape 3 — Prédiction ──────────────────────────────────────────────────────

def step_predict(data_path: str = DATA_PATH):
    print("\n" + "="*50)
    print("  PRÉDICTION")
    print("="*50)
    import joblib

    model = load_model("model_premium_direct", out_dir=MODELS_DIR)
    prep  = joblib.load(os.path.join(PROCESSED_DIR, "preprocessor.joblib"))

    raw_df = engineer_features(clean_data(load_data(data_path)))
    X_new  = preprocess_new_data(raw_df, prep)
    preds  = predict(model, X_new)

    result = pd.DataFrame({"Prime_predite": preds.round(2)})
    if "Premium" in raw_df.columns:
        result.insert(0, "Prime_reelle", raw_df["Premium"].values)
        metrics = compute_metrics(raw_df["Premium"].values, preds)
        print_metrics(metrics)

    out = os.path.join(PREDS_DIR, "nouvelles_predictions.csv")
    result.to_csv(out, index=False)
    print(f"✓ Prédictions sauvegardées : {out}")
    print(result.head(10).to_string())

# ============================================================
# Main
# ============================================================

USAGE = """
Usage :
  python src/main.py preprocess          ← étape 1
  python src/main.py train               ← étape 2
  python src/main.py predict             ← étape 3
  python src/main.py predict mon_csv.csv ← étape 3 sur nouveau fichier
  python src/main.py all                 ← 3 étapes d'un coup
"""

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(USAGE); sys.exit(1)

    cmd = sys.argv[1].lower()

    if   cmd == "preprocess": step_preprocess()
    elif cmd == "train":       step_train()
    elif cmd == "predict":
        path = sys.argv[2] if len(sys.argv) > 2 else DATA_PATH
        step_predict(path)
    elif cmd == "all":
        step_preprocess(); step_train(); step_predict()
    else:
        print(f"Commande inconnue : '{cmd}'"); print(USAGE); sys.exit(1)
