"""
main_glm.py — Pipeline GLM Tweedie pour la tarification de la prime pure.
==========================================================================

Usage (depuis backend/)
-----------------------
  python src/main_glm.py preprocess   ← une seule fois (produit df_clean.parquet)
  python src/main_glm.py train        ← entraîne et sauvegarde tout
  python src/main_glm.py predict      ← prédit sur le jeu de test (modèle chargé)
  python src/main_glm.py all          ← enchaîne les 3 étapes

Sorties (backend/outputs/)
--------------------------
  models/glm/modele_tweedie.joblib
  models/glm/preprocesseur.joblib
  metrics/glm_metrics.json / .csv          ← MAE, primes moyennes
  metrics/glm_model_info.json / .csv       ← AIC, BIC, déviance, nobs
  metrics/glm_coefficients.json / .csv     ← coefficients, std_err, p-value
  metrics/glm_gini.json / .csv             ← Gini décroissant + calibration décile
  metrics/glm_financial_balance.json / .csv← équilibre financier
  metrics/glm_segment_validation.json / .csv← validation par tranche d'âge
  metrics/glm_predict_metrics.json / .csv  ← métriques sur nouvelles données (predict)
  data/processed/glm/predictions_glm.csv   ← prédictions détaillées sur le test
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parents[1]   # backend/
sys.path.insert(0, str(BACKEND_DIR))

from src.models.model_glm import (
    CHEMIN_DONNEES_DEFAUT,
    ContexteExperience,
    ResultatsModeleTweedie,
    entrainer_modele_tweedie,
)
from src.preprocessing.preprocess_glm import (
    construire_contexte,
    save_processed_data,
    RAW_FILEPATH,
    PROCESSED_DIR,
)
from src.evaluation.evaluation_glm import (
    evaluer_predictions_tweedie,
    evaluer_predictions_complet,
    evaluer_equilibre_financier_tweedie,
    calculer_coefficient_gini,
    calculer_gini_decroissant_calibration,
    construire_validation_segments,
)

# ── Config ────────────────────────────────────────────────────────────────────

MODELS_DIR  = BACKEND_DIR / "outputs" / "models" / "glm"
METRICS_DIR = BACKEND_DIR / "outputs" / "metrics"
PREDS_DIR   = BACKEND_DIR / "data" / "processed" / "glm"


# ── Warnings statsmodels ──────────────────────────────────────────────────────

def _configurer_warnings() -> None:
    warnings.filterwarnings("ignore", message="The log link alias is deprecated.*",
                             category=FutureWarning)
    warnings.filterwarnings("ignore", message="divide by zero.*",
                             category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning,
                             module=r"statsmodels\..*")


# ── Sérialisation JSON ────────────────────────────────────────────────────────

def _to_builtin(val: Any) -> Any:
    if isinstance(val, dict):
        return {k: _to_builtin(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_to_builtin(v) for v in val]
    if isinstance(val, Path):
        return str(val)
    if isinstance(val, (np.floating, np.integer)):
        return val.item()
    return val


def _save_json(content: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_to_builtin(content), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


# ── Sauvegarde unifiée JSON + CSV ─────────────────────────────────────────────

def _save_metrics(data: dict | pd.DataFrame, stem: str) -> None:
    """Sauvegarde un dict scalaire ou un DataFrame en JSON et CSV."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = METRICS_DIR / f"{stem}.json"
    csv_path  = METRICS_DIR / f"{stem}.csv"

    if isinstance(data, pd.DataFrame):
        data.to_csv(csv_path)
        _save_json(data.to_dict(), json_path)
    else:
        _save_json(data, json_path)
        pd.DataFrame([{k: float(v) if isinstance(v, (int, float, np.floating))
                       else v for k, v in data.items()}]).to_csv(csv_path, index=False)

    print(f"  → {json_path.name}  |  {csv_path.name}")


# ── Étape 1 — Prétraitement ───────────────────────────────────────────────────

def step_preprocess() -> None:
    print("\n" + "="*55)
    print("  PRÉTRAITEMENT GLM")
    print("="*55)
    save_processed_data(data_path=RAW_FILEPATH, out_dir=PROCESSED_DIR)


# ── Étape 2 — Entraînement ────────────────────────────────────────────────────

def step_train() -> None:
    print("\n" + "="*55)
    print("  ENTRAÎNEMENT — GLM Tweedie (prime pure)")
    print("="*55)
    _configurer_warnings()

    # --- Pipeline ---
    contexte = construire_contexte(chemin_donnees=CHEMIN_DONNEES_DEFAUT)
    tweedie  = entrainer_modele_tweedie(contexte)
    print(tweedie.resultat.summary())

    # --- Sauvegarde du modèle ---
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(tweedie.resultat,   MODELS_DIR / "modele_tweedie.joblib")
    joblib.dump(contexte.preprocesseur, MODELS_DIR / "preprocesseur.joblib")
    print(f"\n✓ Modèle sauvegardé : {MODELS_DIR}")

    # ── Métriques de prédiction complètes → JSON + CSV ──────────────────────
    print("\n[1/5] Métriques prédiction …")
    metrics_pred = evaluer_predictions_complet(contexte, tweedie)
    _save_metrics(metrics_pred, "glm_metrics")

    # ── Architecture + informations du modèle → JSON + CSV ───────────────────
    print("[2/5] Informations du modèle …")
    r = tweedie.resultat
    model_info = {
        "model_type":         "GLM_Tweedie",
        "target":             "pure_premium (€/exposure)",
        "description":        "GLM Tweedie (var_power=1.5) — prime pure = coût/exposition",
        "family":             "Tweedie",
        "var_power":          1.5,
        "link":               "log",
        "n_features":         int(r.df_model),
        "feature_names":      list(r.model.exog_names),
        "n_train":            int(r.nobs),
        "n_test":             int(len(contexte.y_test_tweedie)),
        "train_metrics": {
            "deviance":       float(r.deviance),
            "null_deviance":  float(r.null_deviance),
            "pseudo_r2_cs":   float(r.pseudo_rsquared()),
            "aic":            float(r.aic),
            "bic_llf":        float(r.bic_llf),
            "log_likelihood": float(r.llf),
            "df_model":       int(r.df_model),
            "df_resid":       int(r.df_resid),
            "n_iterations":   int(r.fit_history["iteration"]),
        },
        "test_metrics": {k: float(v) for k, v in metrics_pred.items()},
    }
    _save_metrics(model_info, "glm_model_info")

    # ── Coefficients ─────────────────────────────────────────────────────────
    print("[3/5] Coefficients …")
    coef_df = pd.DataFrame({
        "variable":    tweedie.resultat.params.index,
        "coefficient": tweedie.resultat.params.values,
        "std_err":     tweedie.resultat.bse.values,
        "z_value":     tweedie.resultat.tvalues.values,
        "p_value":     tweedie.resultat.pvalues.values,
        "ci_lower":    tweedie.resultat.conf_int()[0].values,
        "ci_upper":    tweedie.resultat.conf_int()[1].values,
    })
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    coef_df.to_csv(METRICS_DIR / "glm_coefficients.csv", index=False)
    _save_json(coef_df.to_dict(orient="records"), METRICS_DIR / "glm_coefficients.json")
    print(f"  → glm_coefficients.json  |  glm_coefficients.csv")

    # ── Gini décroissant + calibration par décile ────────────────────────────
    print("[4/5] Gini + calibration …")
    gini_res = calculer_gini_decroissant_calibration(contexte, tweedie)
    calibration_df = gini_res["calibration"].reset_index()

    gini_scalars = {"gini_decroissant": gini_res["gini_decroissant"]}
    _save_metrics(gini_scalars, "glm_gini")
    calibration_df.to_csv(METRICS_DIR / "glm_calibration.csv", index=False)
    _save_json(calibration_df.to_dict(orient="records"),
               METRICS_DIR / "glm_calibration.json")
    print(f"  → glm_calibration.json  |  glm_calibration.csv")

    # ── Équilibre financier ───────────────────────────────────────────────────
    print("[5/5] Équilibre financier + segments …")
    bilan = evaluer_equilibre_financier_tweedie(contexte, tweedie)
    _save_metrics(bilan, "glm_financial_balance")

    # ── Validation par segments ───────────────────────────────────────────────
    seg_df = construire_validation_segments(contexte, tweedie)
    seg_df.to_csv(METRICS_DIR / "glm_segment_validation.csv")
    _save_json(seg_df.reset_index().to_dict(orient="records"),
               METRICS_DIR / "glm_segment_validation.json")
    print(f"  → glm_segment_validation.json  |  glm_segment_validation.csv")

    # ── Prédictions détaillées → CSV ─────────────────────────────────────────
    pd.DataFrame({
        "prime_pure_reelle":   contexte.y_test_tweedie.values,
        "prime_pure_predite":  tweedie.predictions_test.values,
        "erreur_absolue":      np.abs(contexte.y_test_tweedie.values
                                      - tweedie.predictions_test.values),
        "erreur_pourcentage":  (np.abs((contexte.y_test_tweedie.values
                                        - tweedie.predictions_test.values)
                                       / np.maximum(contexte.y_test_tweedie.values, 1e-6))
                                * 100),
    }).to_csv(PREDS_DIR / "predictions_glm.csv", index=False)
    print(f"  → predictions_glm.csv")

    # ── Comparaison NN vs GLM ───────────────────────────────────────────────
    from src.utils.comparison import generate_comparison
    generate_comparison()

    print(f"\n✓ Entraînement GLM terminé — sorties dans {METRICS_DIR}")


# ── Étape 3 — Prédiction ──────────────────────────────────────────────────────

def step_predict(data_path: str | Path | None = None) -> None:
    """Charge le modèle sauvegardé et prédit sur un nouveau fichier CSV.

    Si data_path est None, prédit à nouveau sur le jeu de test courant.
    """
    print("\n" + "="*55)
    print("  PRÉDICTION GLM")
    print("="*55)
    _configurer_warnings()

    modele = joblib.load(MODELS_DIR / "modele_tweedie.joblib")

    if data_path is None:
        # --- Prédiction sur le jeu de test courant ---
        contexte = construire_contexte(chemin_donnees=CHEMIN_DONNEES_DEFAUT)
        tweedie  = ResultatsModeleTweedie(
            resultat=modele,
            x_train_sm=None,
            x_test_sm=None,
            predictions_test=_predict_from_context(modele, contexte),
        )
        metrics = evaluer_predictions_tweedie(contexte, tweedie)
        _log_and_print(metrics, label="GLM Tweedie — jeu de test")
        _save_metrics(metrics, "glm_predict_metrics")
    else:
        # --- Prédiction sur nouvelles données ---
        from src.preprocessing.preprocess_glm import (
            prepare_dataframe,
            construire_matrice_design,
            COLONNES_A_SUPPRIMER,
            VARIABLES_RETENUES,
            appliquer_feature_engineering,
        )
        import statsmodels.api as sm

        df_raw = prepare_dataframe(str(data_path))
        df_fe  = appliquer_feature_engineering(df_raw)

        preprocesseur = joblib.load(MODELS_DIR / "preprocesseur.joblib")
        x_final       = df_fe[VARIABLES_RETENUES].copy()
        x_enc         = preprocesseur.transform(x_final)
        x_df          = pd.DataFrame(
            x_enc, columns=preprocesseur.get_feature_names_out(), index=df_fe.index
        )
        x_epure = x_df.drop(columns=COLONNES_A_SUPPRIMER, errors="ignore")
        x_sm    = sm.add_constant(x_epure, has_constant="add")
        preds   = modele.predict(x_sm)

        out = PREDS_DIR / "predictions_glm_nouvelles.csv"
        result_df = pd.DataFrame({"prime_pure_predite": preds.values.round(4)})

        if "pure_premium" in df_fe.columns:
            metrics = {
                "prime_pure_moyenne_reelle":  float(df_fe["pure_premium"].mean()),
                "prime_pure_moyenne_predite": float(preds.mean()),
                "mae": float(np.mean(np.abs(df_fe["pure_premium"].values - preds.values))),
            }
            _log_and_print(metrics, label="GLM — Nouvelles données")
            _save_metrics(metrics, "glm_predict_metrics")
            result_df.insert(0, "prime_pure_reelle", df_fe["pure_premium"].values.round(4))

        result_df.to_csv(out, index=False)
        print(f"✓ Prédictions sauvegardées : {out}")


def _predict_from_context(modele, contexte: ContexteExperience) -> pd.Series:
    import statsmodels.api as sm
    x_test_sm = sm.add_constant(contexte.x_test_tweedie, has_constant="add")
    return pd.Series(
        modele.predict(x_test_sm),
        index=contexte.x_test_tweedie.index,
        name="prime_pure_predite",
    )


def _log_and_print(metrics: dict, label: str) -> None:
    print(f"\n{'='*40}")
    print(f"  {label}")
    print(f"{'='*40}")
    for k, v in metrics.items():
        print(f"  {k:<35}: {v:.4f}")
    print(f"{'='*40}\n")


# ── Main ──────────────────────────────────────────────────────────────────────

USAGE = """
Usage (depuis backend/) :
  python src/main_glm.py preprocess          ← étape 1
  python src/main_glm.py train               ← étape 2
  python src/main_glm.py predict             ← étape 3 (jeu de test courant)
  python src/main_glm.py predict mon_csv.csv ← étape 3 sur nouveau fichier
  python src/main_glm.py all                 ← 3 étapes d'un coup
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
