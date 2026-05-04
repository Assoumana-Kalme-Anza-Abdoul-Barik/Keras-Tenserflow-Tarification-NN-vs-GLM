"""
main_nn.py — Tarification directe par réseau de neurones
==========================================================

Usage (depuis backend/)
-----------------------
  python src/main_nn.py preprocess          ← une seule fois
  python src/main_nn.py train               ← entraîne et sauvegarde
  python src/main_nn.py predict             ← prédit sur les données par défaut
  python src/main_nn.py predict data.csv    ← prédit sur un nouveau fichier
  python src/main_nn.py all                 ← enchaîne les 3 étapes
"""

import os, sys
import numpy as np
import pandas as pd
import tensorflow as tf
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]   # backend/
sys.path.insert(0, str(BACKEND_DIR))

from src.preprocessing.preprocess_nn import (
    save_processed_data, load_processed_data,
    load_data, clean_data, engineer_features, preprocess_new_data,
)
from src.models.model_nn    import build_model, get_callbacks
from src.utils.helpers      import predict, save_model, load_model, plot_training_history
from src.evaluation.metrics import (
    compute_metrics, print_metrics,
    save_metrics, save_history, save_predictions,
)

# ── Config ────────────────────────────────────────────────────────────────────

DATA_PATH     = BACKEND_DIR / "data" / "raw" / "insurance.csv"
PROCESSED_DIR = BACKEND_DIR / "data" / "processed" / "nn"
MODELS_DIR    = BACKEND_DIR / "outputs" / "models" / "nn"
PLOTS_DIR     = BACKEND_DIR / "outputs" / "plots" / "nn"
METRICS_DIR   = BACKEND_DIR / "outputs" / "metrics"
PREDS_DIR     = BACKEND_DIR / "data" / "processed" / "nn"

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
    print("  PRÉTRAITEMENT NN")
    print("="*50)
    save_processed_data(str(DATA_PATH), str(PROCESSED_DIR))


# ── Étape 2 — Entraînement ────────────────────────────────────────────────────

def step_train():
    print("\n" + "="*50)
    print("  ENTRAÎNEMENT — Réseau de neurones (Premium direct)")
    print("="*50)
    _setup_gpu()

    d = load_processed_data(str(PROCESSED_DIR))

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

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    plot_training_history(history, out_dir=str(PLOTS_DIR))

    # ── Historique d'entraînement → JSON + CSV ──────────────────────────────
    save_history(history.history, out_dir=METRICS_DIR, stem="nn_history")

    # ── Métriques sur le jeu de test → JSON + CSV ───────────────────────────
    y_pred = predict(model, d["X_test"])
    metrics = compute_metrics(d["y_test"], y_pred)
    print_metrics(metrics, label="NN — Jeu de test")
    save_metrics(metrics, out_dir=METRICS_DIR, stem="nn_metrics")

    # ── Prédictions détaillées → CSV ────────────────────────────────────────
    save_predictions(d["y_test"], y_pred, path=PREDS_DIR / "predictions_nn.csv")

    save_model(model, "model_premium_direct", out_dir=str(MODELS_DIR))

    # ── Préprocesseur → outputs/models/nn/ ─────────────────────────────────
    import shutil
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PROCESSED_DIR / "preprocessor_premium_direct.joblib",
                 MODELS_DIR / "preprocesseur.joblib")
    print(f"Préprocesseur sauvegardé : {MODELS_DIR / 'preprocesseur.joblib'}")

    # ── Architecture + infos modèle → JSON + CSV ────────────────────────────
    h = history.history
    best_epoch = int(np.argmin(h["val_loss"])) + 1
    model_info = {
        "model_type":        "NeuralNetwork",
        "target":            "Premium (€)",
        "description":       "Prédiction directe de la prime brute (softplus output)",
        "input_dim":         int(d["X_train"].shape[1]),
        "output_dim":        1,
        "output_activation": "softplus",
        "hidden_layers": [
            {"units": 128, "activation": "relu", "batch_norm": True, "dropout": 0.25, "l2": 1e-4},
            {"units": 64,  "activation": "relu", "batch_norm": True, "dropout": 0.25, "l2": 1e-4},
            {"units": 32,  "activation": "relu", "batch_norm": True, "dropout": 0.25, "l2": 1e-4},
        ],
        "optimizer":         "Adam",
        "learning_rate":     5e-4,
        "amsgrad":           True,
        "loss_function":     "MSE",
        "total_params":      int(model.count_params()),
        "trainable_params":  int(sum(np.prod(v.shape) for v in model.trainable_variables)),
        "n_train":           int(d["X_train"].shape[0]),
        "n_test":            int(d["X_test"].shape[0]),
        "epochs_run":        len(h["loss"]),
        "best_epoch":        best_epoch,
        "train_metrics": {
            "loss_mse":  float(h["loss"][best_epoch - 1]),
            "mae":       float(h["mae"][best_epoch - 1]),
            "val_loss_mse": float(h["val_loss"][best_epoch - 1]),
            "val_mae":   float(h["val_mae"][best_epoch - 1]),
        },
        "test_metrics": {k: float(v) for k, v in metrics.items()},
    }
    save_metrics(model_info, out_dir=METRICS_DIR, stem="nn_model_info")

    # ── Comparaison NN vs GLM ───────────────────────────────────────────────
    from src.utils.comparison import generate_comparison
    generate_comparison()

    print("\n✓ Terminé. Lance : python src/main_nn.py predict")


# ── Étape 3 — Prédiction ──────────────────────────────────────────────────────

def step_predict(data_path=None):
    print("\n" + "="*50)
    print("  PRÉDICTION NN")
    print("="*50)
    import joblib

    if data_path is None:
        data_path = DATA_PATH

    model = load_model("model_premium_direct", out_dir=str(MODELS_DIR))
    prep  = joblib.load(PROCESSED_DIR / "preprocessor_premium_direct.joblib")

    raw_df = engineer_features(clean_data(load_data(str(data_path))))
    X_new  = preprocess_new_data(raw_df, prep)
    preds  = predict(model, X_new)

    if "Premium" in raw_df.columns:
        metrics = compute_metrics(raw_df["Premium"].values, preds)
        print_metrics(metrics, label="NN — Nouvelles données")
        # ── Métriques de prédiction → JSON + CSV ────────────────────────────
        save_metrics(metrics, out_dir=METRICS_DIR, stem="nn_predict_metrics")
        # ── Prédictions détaillées → CSV ────────────────────────────────────
        save_predictions(
            raw_df["Premium"].values, preds,
            path=PREDS_DIR / "predictions_nn_nouvelles.csv",
        )
    else:
        # Pas de vérité terrain : on sauvegarde juste les prédictions
        pd.DataFrame({
            "prime_predite": preds.round(4),
        }).to_csv(PREDS_DIR / "predictions_nn_nouvelles.csv", index=False)

    print(f"✓ Terminé — sorties dans {PREDS_DIR} et {METRICS_DIR}")


# ============================================================
# Main
# ============================================================

USAGE = """
Usage (depuis backend/) :
  python src/main_nn.py preprocess          ← étape 1
  python src/main_nn.py train               ← étape 2
  python src/main_nn.py predict             ← étape 3
  python src/main_nn.py predict mon_csv.csv ← étape 3 sur nouveau fichier
  python src/main_nn.py all                 ← 3 étapes d'un coup
"""

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(USAGE); sys.exit(1)

    cmd = sys.argv[1].lower()

    if   cmd == "preprocess": step_preprocess()
    elif cmd == "train":       step_train()
    elif cmd == "predict":
        path = Path(sys.argv[2]) if len(sys.argv) > 2 else None
        step_predict(path)
    elif cmd == "all":
        step_preprocess(); step_train(); step_predict()
    else:
        print(f"Commande inconnue : '{cmd}'"); print(USAGE); sys.exit(1)
