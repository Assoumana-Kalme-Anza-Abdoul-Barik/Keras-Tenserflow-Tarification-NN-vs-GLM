"""
Point d'entrée principal — DMA 2026

3 étapes indépendantes à lancer dans l'ordre :

  python src/main.py preprocess   ← Fait une seule fois par la personne data
  python src/main.py train        ← Entraîne et sauvegarde les modèles .keras
  python src/main.py predict      ← Charge les .keras et fait des prédictions

Après l'étape train, personne n'a besoin de ré-entraîner.
Les modèles .keras sont dans outputs/models/ et se chargent directement.
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing.preprocess import (
    save_processed_data,
    load_processed_data,
    clean_data,
    engineer_features,
    load_data,
    preprocess_new_data,
)
from src.models.model import (
    build_premium_model,
    build_premium_direct_model,
    get_callbacks,
)
from src.utils.helpers import save_model, load_model, predict_real_scale, plot_training_history
from evaluation.metrics import compute_regression_metrics, print_metrics, save_predictions


DATA_PATH     = "data/raw/insurance.csv"
PROCESSED_DIR = "data/processed"
OUTPUTS_DIR   = "outputs/"
MODELS_DIR    = OUTPUTS_DIR + "models/"
PLOTS_DIR     = OUTPUTS_DIR + "plots/"


# ============================================================
# ÉTAPE 1 — Prétraitement (à lancer une seule fois)
# ============================================================

def step1_preprocess():
    """
    Nettoie les données brutes, fitte les preprocessors et sauvegarde
    tout dans data/processed/.

    À exécuter une seule fois par la personne responsable des données.
    """
    print("\n" + "="*60)
    print("  ÉTAPE 1 — Prétraitement des données")
    print("="*60)
    save_processed_data(data_path=DATA_PATH, out_dir=PROCESSED_DIR)
    print("\n✓ Données prétraitées disponibles dans data/processed/")
    print("  Tu peux maintenant lancer : python src/main.py train")


# ============================================================
# ÉTAPE 2 — Entraînement (sauvegarde les modèles .keras)
# ============================================================

def step2_train():
    """
    Charge les données prétraitées, entraîne les 3 modèles et les
    sauvegarde au format .keras dans models/.

    Les modèles .keras peuvent ensuite être utilisés directement
    sans ré-entraînement.
    """
    print("\n" + "="*60)
    print("  ÉTAPE 2 — Entraînement des modèles")
    print("="*60)

    print("Chargement des données prétraitées …")
    d = load_processed_data(PROCESSED_DIR)

    callbacks = get_callbacks()

    # ---- Modèle 1 : Prime directe (prédit log(Premium)) ----
    print("\n--- Modèle 1 : Prime directe ---")
    model_p = build_premium_model(input_dim=d["X_train_premium"].shape[1])
    model_p.summary()
    history_p = model_p.fit(
        d["X_train_premium"], d["y_train_premium"],
        validation_split=0.2,
        epochs=100,
        batch_size=128,
        callbacks=callbacks,
        verbose=1,
    )
    plot_training_history(history_p, model_name="Prime directe (log)", out_dir=PLOTS_DIR)
    y_pred_p = predict_real_scale(model_p, d["X_test_premium"])
    y_true_p = np.expm1(d["y_test_premium"])
    print_metrics(compute_regression_metrics(y_true_p, y_pred_p), "Premium — avec log")
    save_predictions(y_true_p, y_pred_p, "data/processed/predictions_premium_log.csv")
    save_model(model_p, "model_premium", out_dir=MODELS_DIR)

    # ---- Modèle 2 : Premium sans log (prédit Premium brut) ----
    print("\n--- Modèle 2 : Premium sans log ---")
    model_pd = build_premium_direct_model(input_dim=d["X_train_premium_direct"].shape[1])
    model_pd.summary()
    history_pd = model_pd.fit(
        d["X_train_premium_direct"], d["y_train_premium_direct"],
        validation_split=0.2,
        epochs=100,
        batch_size=128,
        callbacks=callbacks,
        verbose=1,
    )
    plot_training_history(history_pd, model_name="Premium direct (sans log)", out_dir=PLOTS_DIR)
    y_pred_pd = predict_real_scale(model_pd, d["X_test_premium_direct"], inverse_fn=lambda x: x)
    y_true_pd = d["y_test_premium_direct"]
    print_metrics(compute_regression_metrics(y_true_pd, y_pred_pd), "Premium — sans log")
    save_predictions(y_true_pd, y_pred_pd, "data/processed/predictions_premium_direct.csv")
    save_model(model_pd, "model_premium_direct", out_dir=MODELS_DIR)

    print("\n✓ Modèles sauvegardés dans", MODELS_DIR)
    print("  Tu peux maintenant lancer : python src/main.py predict")


# ============================================================
# ÉTAPE 3 — Prédiction (charge les .keras, ne ré-entraîne pas)
# ============================================================

def step3_predict(new_data_path: str = DATA_PATH):
    """
    Charge le modèle .keras et le preprocessor depuis le disque,
    prédit sur de nouvelles données et compare avec les valeurs réelles
    si la colonne Premium est présente dans les données.

    Aucun ré-entraînement n'est nécessaire.

    Parameters
    ----------
    new_data_path : chemin vers le CSV (même format que insurance.csv)
    """
    import joblib
    import pandas as pd

    print("\n" + "="*60)
    print("  ÉTAPE 3 — Prédiction sur nouvelles données")
    print("="*60)

    # Chargement des deux modèles et preprocessors
    model_p  = load_model("model_premium",        out_dir=MODELS_DIR)
    model_pd = load_model("model_premium_direct", out_dir=MODELS_DIR)
    preprocessor_p  = joblib.load(os.path.join(PROCESSED_DIR, "preprocessor_premium.joblib"))
    preprocessor_pd = joblib.load(os.path.join(PROCESSED_DIR, "preprocessor_premium_direct.joblib"))

    # Chargement et prétraitement des nouvelles données
    print(f"\nChargement des données : {new_data_path}")
    raw_df = load_data(new_data_path)
    raw_df = clean_data(raw_df)
    raw_df = engineer_features(raw_df)

    X_new_p  = preprocess_new_data(raw_df, preprocessor_p)
    X_new_pd = preprocess_new_data(raw_df, preprocessor_pd)

    # Prédictions
    print("Prédictions en cours …")
    pred_log    = predict_real_scale(model_p,  X_new_p)
    pred_direct = predict_real_scale(model_pd, X_new_pd, inverse_fn=lambda x: x)

    results = pd.DataFrame({
        "Prime_pred_log":    pred_log,
        "Prime_pred_direct": pred_direct,
    })

    # Comparaison avec les valeurs réelles si disponibles
    if "Premium" in raw_df.columns:
        y_true = raw_df["Premium"].values
        results.insert(0, "Prime_reelle", y_true)

        print_metrics(compute_regression_metrics(y_true, pred_log),    "Premium — avec log")
        print_metrics(compute_regression_metrics(y_true, pred_direct), "Premium — sans log")

    out_path = os.path.join(PROCESSED_DIR, "nouvelles_predictions.csv")
    results.to_csv(out_path, index=False)
    print(f"\n✓ Prédictions sauvegardées dans {out_path}")
    print(results.head(10).to_string())

    return results


# ============================================================
# Main
# ============================================================

USAGE = """
Usage :
  python src/main.py preprocess   ← Étape 1 : nettoie et sauvegarde les données
  python src/main.py train        ← Étape 2 : entraîne et sauvegarde les modèles .keras
  python src/main.py predict      ← Étape 3 : prédit sans ré-entraîner
  python src/main.py all          ← Lance les 3 étapes d'un coup
"""

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(USAGE)
        sys.exit(1)

    cmd = sys.argv[1].lower()

    if cmd == "preprocess":
        step1_preprocess()
    elif cmd == "train":
        step2_train()
    elif cmd == "predict":
        data = sys.argv[2] if len(sys.argv) > 2 else DATA_PATH
        step3_predict(new_data_path=data)
    elif cmd == "all":
        step1_preprocess()
        step2_train()
        step3_predict()
    else:
        print(f"Commande inconnue : '{cmd}'")
        print(USAGE)
        sys.exit(1)
