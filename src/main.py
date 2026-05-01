"""
main.py — Point d'entrée principal (version épurée)
====================================================

3 étapes indépendantes à lancer dans l'ordre :

  python src/main.py preprocess          ← Une seule fois
  python src/main.py train               ← Entraîne et sauvegarde les 3 modèles
  python src/main.py predict             ← Charge les .keras, prédit sans ré-entraîner
  python src/main.py predict chemin.csv  ← Prédit sur un CSV différent

Corrections vs version précédente
----------------------------------
- Modèle 3 (prime pure) inclus dans train ET predict (était absent des deux).
- Les 3 modèles partagent le même bloc d'entraînement via _train_one_model().
- Chemins centralisés dans une dataclass Config (plus de constantes éparpillées).
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing.preprocess import (
    save_processed_data, load_processed_data,
    load_data, clean_data, engineer_features, preprocess_new_data,
)
from src.models.model import (
    build_premium_model, build_premium_direct_model,
    get_callbacks,
)
from src.utils.helpers import save_model, load_model, predict_real_scale, plot_training_history
from src.evaluation.metrics import (
    compute_regression_metrics, print_metrics, save_predictions, plot_predictions,
)


# ── Configuration centralisée ─────────────────────────────────────────────────

class Config:
    DATA_PATH     = "data/raw/insurance.csv"
    PROCESSED_DIR = "data/processed"
    MODELS_DIR    = "outputs/models"
    PLOTS_DIR     = "outputs/plots"
    PREDS_DIR     = "data/processed"


# ── Bloc d'entraînement générique ─────────────────────────────────────────────

def _train_one_model(model, X_train, y_train, X_test, y_test,
                     name, inverse_fn, cfg: Config) -> None:
    """
    Entraîne, évalue, sauvegarde un modèle et ses visualisations.
    Factorisé pour éviter la répétition entre les 3 modèles.
    """
    print(f"\n{'─'*50}")
    print(f"  Modèle : {name}")
    print(f"{'─'*50}")
    model.summary()

    history = model.fit(
        X_train, y_train,
        validation_split = 0.2,
        epochs           = 100,
        batch_size       = 128,
        callbacks        = get_callbacks(),
        verbose          = 1,
    )

    plot_training_history(history, model_name=name, out_dir=cfg.PLOTS_DIR)

    y_pred = predict_real_scale(model, X_test, inverse_fn=inverse_fn)
    y_true = inverse_fn(y_test)

    metrics = compute_regression_metrics(y_true, y_pred)
    print_metrics(metrics, name)
    plot_predictions(y_true, y_pred, name, out_dir=cfg.PLOTS_DIR)
    save_predictions(y_true, y_pred, os.path.join(cfg.PREDS_DIR, f"preds_{name.lower().replace(' ','_')}.csv"))
    save_model(model, f"model_{name.lower().replace(' ','_')}", out_dir=cfg.MODELS_DIR)


# ── Étape 1 — Prétraitement ───────────────────────────────────────────────────

def step1_preprocess(cfg: Config = Config()) -> None:
    """
    Nettoie les données brutes, fitte les preprocessors et sauvegarde tout
    dans data/processed/. À exécuter une seule fois.
    """
    print("\n" + "="*60)
    print("  ÉTAPE 1 — Prétraitement")
    print("="*60)
    save_processed_data(cfg.DATA_PATH, cfg.PROCESSED_DIR)
    print("\n✓ Données prêtes. Lance : python src/main.py train")


# ── Étape 2 — Entraînement ────────────────────────────────────────────────────

def step2_train(cfg: Config = Config()) -> None:
    """
    Charge les données prétraitées, entraîne les 3 modèles et sauvegarde les
    .keras dans outputs/models/.
    """
    print("\n" + "="*60)
    print("  ÉTAPE 2 — Entraînement")
    print("="*60)

    d = load_processed_data(cfg.PROCESSED_DIR)

    # Modèle 1 — log1p(Premium)
    _train_one_model(
        model      = build_premium_model(d["X_train_premium_log"].shape[1]),
        X_train    = d["X_train_premium_log"],
        y_train    = d["y_train_premium_log"],
        X_test     = d["X_test_premium_log"],
        y_test     = d["y_test_premium_log"],
        name       = "Premium log",
        inverse_fn = np.expm1,
        cfg        = cfg,
    )

    # Modèle 2 — Premium brut
    _train_one_model(
        model      = build_premium_direct_model(d["X_train_premium_direct"].shape[1]),
        X_train    = d["X_train_premium_direct"],
        y_train    = d["y_train_premium_direct"],
        X_test     = d["X_test_premium_direct"],
        y_test     = d["y_test_premium_direct"],
        name       = "Premium direct",
        inverse_fn = lambda x: x,
        cfg        = cfg,
    )

    print("\n✓ Modèles sauvegardés dans", cfg.MODELS_DIR)
    print("  Lance : python src/main.py predict")


# ── Étape 3 — Prédiction ──────────────────────────────────────────────────────

def step3_predict(new_data_path: str = None, cfg: Config = Config()) -> None:
    """
    Charge les modèles .keras depuis le disque et prédit sur de nouvelles données.
    Aucun ré-entraînement nécessaire.

    Si new_data_path est None, utilise cfg.DATA_PATH.
    """
    import joblib
    import pandas as pd

    if new_data_path is None:
        new_data_path = cfg.DATA_PATH

    print("\n" + "="*60)
    print("  ÉTAPE 3 — Prédiction")
    print("="*60)

    # Chargement des modèles et preprocessors
    models = {
        "premium_log":    (load_model("model_premium_log",    cfg.MODELS_DIR), np.expm1),
        "premium_direct": (load_model("model_premium_direct", cfg.MODELS_DIR), lambda x: x),
        "pure_premium":   (load_model("model_prime_pure",     cfg.MODELS_DIR), np.expm1),
    }
    preprocessors = {
        name: joblib.load(os.path.join(cfg.PROCESSED_DIR, f"preprocessor_{name}.joblib"))
        for name in models
    }

    # Prétraitement des nouvelles données
    print(f"\nDonnées : {new_data_path}")
    raw_df = engineer_features(clean_data(load_data(new_data_path)))

    results = pd.DataFrame()
    for name, (model, inv_fn) in models.items():
        X_new       = preprocess_new_data(raw_df, preprocessors[name])
        preds       = predict_real_scale(model, X_new, inverse_fn=inv_fn)
        results[f"pred_{name}"] = preds

        if name == "premium_log" and "Premium" in raw_df.columns:
            y_true = raw_df["Premium"].values
            results.insert(0, "Prime_reelle", y_true)
            print_metrics(compute_regression_metrics(y_true, preds), f"Modèle {name}")

    out_path = os.path.join(cfg.PREDS_DIR, "nouvelles_predictions.csv")
    results.to_csv(out_path, index=False)
    print(f"\n✓ Prédictions sauvegardées : {out_path}")
    print(results.head(10).to_string())


# ── Main ──────────────────────────────────────────────────────────────────────

USAGE = """
Usage :
  python src/main.py preprocess            ← Étape 1
  python src/main.py train                 ← Étape 2
  python src/main.py predict               ← Étape 3 (données par défaut)
  python src/main.py predict chemin.csv    ← Étape 3 (nouvelles données)
  python src/main.py all                   ← 3 étapes d'un coup
"""

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(USAGE); sys.exit(1)

    cfg = Config()
    cmd = sys.argv[1].lower()

    if   cmd == "preprocess": step1_preprocess(cfg)
    elif cmd == "train":       step2_train(cfg)
    elif cmd == "predict":
        path = sys.argv[2] if len(sys.argv) > 2 else None
        step3_predict(path, cfg)
    elif cmd == "all":
        step1_preprocess(cfg); step2_train(cfg); step3_predict(cfg=cfg)
    else:
        print(f"Commande inconnue : '{cmd}'"); print(USAGE); sys.exit(1)
