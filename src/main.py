"""
main_nn.py — Pipeline NN tarification directe (M2) + MLflow tracking
======================================================================

Usage
-----
  python src/main.py preprocess
  python src/main.py train
  python src/main.py predict
  python src/main.py predict mon_fichier.csv
  python src/main.py all

MLflow UI
---------
  mlflow ui --port 5000
  → http://localhost:5000
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import tensorflow as tf
import mlflow
import mlflow.keras

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing.preprocess import (
    save_processed_data, load_processed_data,
    load_data, clean_data, engineer_features, preprocess_new_data,
)
from src.models.model       import build_model, get_callbacks, HYPERPARAMS
from src.utils.helpers      import predict, save_model, load_model, plot_training_history
from src.evaluation.metrics import compute_metrics, print_metrics, save_predictions

# ── Config ────────────────────────────────────────────────────────────────────

DATA_PATH     = "data/raw/insurance.csv"
PROCESSED_DIR = "data/processed/nn"
MODELS_DIR    = "outputs/models/nn"
PLOTS_DIR     = "outputs/plots/nn"
PREDS_DIR     = "data/processed/nn"

MLFLOW_TRACKING_URI = "mlruns"          # dossier local — remplacer par URI serveur si besoin
MLFLOW_EXPERIMENT   = "nn_tarification_directe"

USAGE_NN = """
Usage :
  python src/main_nn.py preprocess
  python src/main_nn.py train
  python src/main_nn.py predict
  python src/main_nn.py predict mon_fichier.csv
  python src/main_nn.py all
"""

# ── GPU Metal (Mac M2) ────────────────────────────────────────────────────────

def _setup_gpu() -> None:
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        tf.config.experimental.set_memory_growth(gpus[0], True)
        print(f"✓ GPU Metal actif : {gpus[0].name}")
    else:
        print("  CPU uniquement")


# ── MLflow setup ──────────────────────────────────────────────────────────────

def _setup_mlflow() -> None:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)


# ── Callback MLflow (loss par epoch) ─────────────────────────────────────────

class MLflowEpochLogger(tf.keras.callbacks.Callback):
    """Logue loss et MAE train/val à chaque epoch dans MLflow."""

    def on_epoch_end(self, epoch: int, logs: dict = None) -> None:
        if logs:
            mlflow.log_metrics({
                "train_loss": logs.get("loss",     0),
                "val_loss":   logs.get("val_loss", 0),
                "train_mae":  logs.get("mae",      0),
                "val_mae":    logs.get("val_mae",  0),
            }, step=epoch)


# ── Étape 1 — Prétraitement ───────────────────────────────────────────────────

def step_preprocess() -> None:
    print("\n" + "="*50)
    print("  [NN] PRÉTRAITEMENT")
    print("="*50)
    save_processed_data(DATA_PATH, PROCESSED_DIR)


# ── Étape 2 — Entraînement + MLflow ──────────────────────────────────────────

def step_train() -> None:
    print("\n" + "="*50)
    print("  [NN] ENTRAÎNEMENT — M2 Premium direct")
    print("="*50)
    _setup_gpu()
    _setup_mlflow()

    d         = load_processed_data(PROCESSED_DIR)
    input_dim = d["X_train"].shape[1]

    with mlflow.start_run(run_name="nn_premium_direct") as run:

        # ── 1. Log des hyperparamètres ────────────────────────────────────────
        mlflow.log_params({
            "input_dim":     input_dim,
            "units":         str(HYPERPARAMS["units"]),
            "dropout":       HYPERPARAMS["dropout"],
            "l2":            HYPERPARAMS["l2"],
            "learning_rate": HYPERPARAMS["lr"],
            "batch_size":    512,
            "optimizer":     "Adam_AMSGrad",
            "output_activation": "softplus",
            "loss":          "mse",
            "train_samples": d["X_train"].shape[0],
            "test_samples":  d["X_test"].shape[0],
            "n_features":    input_dim,
        })

        # ── 2. Entraînement ───────────────────────────────────────────────────
        model    = build_model(input_dim=input_dim)
        t_start  = time.time()

        history = model.fit(
            d["X_train"], d["y_train"],
            validation_split = 0.2,
            epochs           = 100,
            batch_size       = 512,
            callbacks        = get_callbacks() + [MLflowEpochLogger()],
            verbose          = 1,
        )

        train_duration = time.time() - t_start
        best_epoch     = int(np.argmin(history.history["val_loss"])) + 1

        # ── 3. Log métriques d'entraînement ──────────────────────────────────
        mlflow.log_metrics({
            "best_epoch":       best_epoch,
            "total_epochs":     len(history.history["loss"]),
            "best_val_loss":    float(min(history.history["val_loss"])),
            "final_train_loss": float(history.history["loss"][-1]),
            "train_duration_s": round(train_duration, 2),
        })

        # ── 4. Courbes d'entraînement → artefact MLflow ───────────────────────
        os.makedirs(PLOTS_DIR, exist_ok=True)
        plot_training_history(history, out_dir=PLOTS_DIR)
        mlflow.log_artifact(os.path.join(PLOTS_DIR, "training_curves.png"),
                            artifact_path="plots")

        # ── 5. Évaluation sur le test set ─────────────────────────────────────
        y_pred  = predict(model, d["X_test"])
        metrics = compute_metrics(d["y_test"], y_pred)
        print_metrics(metrics)

        mlflow.log_metrics({
            "test_mae":  round(metrics["mae"],  4),
            "test_rmse": round(metrics["rmse"], 4),
            "test_r2":   round(metrics["r2"],   4),
            "test_mape": round(metrics["mape"], 4),
            "test_gini": round(metrics["gini"], 4),
        })

        # ── 6. Prédictions → artefact MLflow ──────────────────────────────────
        preds_path = os.path.join(PREDS_DIR, "predictions_nn.csv")
        save_predictions(d["y_test"], y_pred, preds_path)
        mlflow.log_artifact(preds_path, artifact_path="predictions")

        # ── 7. Sauvegarde modèle Keras + log MLflow ───────────────────────────
        os.makedirs(MODELS_DIR, exist_ok=True)
        save_model(model, "model_premium_direct", out_dir=MODELS_DIR)
        mlflow.keras.log_model(
            model,
            artifact_path = "model",
            registered_model_name = "nn_premium_direct",
        )

        print(f"\n✓ Run MLflow : {run.info.run_id}")
        print(f"  Experiment  : {MLFLOW_EXPERIMENT}")
        print(f"  Best epoch  : {best_epoch}")
        print(f"  Durée       : {train_duration:.1f}s")
        print(f"\n  mlflow ui --port 5000  →  http://localhost:5000")


# ── Étape 3 — Prédiction ──────────────────────────────────────────────────────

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


if __name__ == "__main__":
    main_nn(sys.argv[1:])
