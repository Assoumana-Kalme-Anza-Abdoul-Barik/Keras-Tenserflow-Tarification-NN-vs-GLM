"""
Entraînement des modèles GLM pour la tarification RC auto.

Deux modèles :
  - GLM Poisson (fréquence)  : N_claims_year ~ features
  - GLM Gamma   (sévérité)   : coût moyen par sinistre ~ features
                               (contrats sinistrés uniquement)

Un GLM Binomial Négatif est entraîné en comparaison pour valider
le choix de Poisson via l'AIC.

Usage
-----
Ligne de commande (depuis la racine du projet) :
    python -m src.models.glm_models
    # ou
    python src/models/glm_models.py

Dans du code :
    from src.models.glm_models import train_all_glm, load_glm_models

    results = train_all_glm()          # entraîne + sauvegarde + diagnostics
    models  = load_glm_models()        # recharge depuis models/
"""

import os
import sys
from pathlib import Path

# Permet de lancer le script directement (python src/models/glm_models.py)
# en ajoutant la racine du projet au path
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.preprocessing.preprocess_GLM import load_processed_data


# ============================================================
# Constantes
# ============================================================

MODELS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "models"
)

FREQ_MODEL_PATH = os.path.join(MODELS_DIR, "glm_frequency_poisson.joblib")
SEV_MODEL_PATH  = os.path.join(MODELS_DIR, "glm_severity_gamma.joblib")


# ============================================================
# Entraînement GLM Fréquence (Poisson, lien log)
# ============================================================

def train_glm_frequency(X_train: pd.DataFrame, y_train: pd.Series):
    """
    Entraîne un GLM Poisson avec lien log.
    Adapté pour une cible de comptage (nombre de sinistres).
    """
    # Réaligner les indices (sécurité si chargés depuis parquet)
    X_train = X_train.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)

    X_train_sm = sm.add_constant(X_train, has_constant="add")
    model = sm.GLM(
        y_train,
        X_train_sm,
        family=sm.families.Poisson(link=sm.families.links.Log()),
    ).fit()
    return model


# ============================================================
# Entraînement GLM Fréquence Binomiale Négative (alternative à Poisson)
# ============================================================

def train_glm_frequency_negbin(X_train: pd.DataFrame, y_train: pd.Series,
                                alphas_to_test=None, verbose=True):
    """
    Entraîne un GLM Binomial Négatif avec lien log et sélectionne
    le meilleur paramètre alpha par grid search sur l'AIC.

    Contrairement à sm.NegativeBinomial (fragile numériquement sur
    gros jeux de données), on utilise sm.GLM avec différentes valeurs
    d'alpha fixées, puis on retient celle qui minimise l'AIC.

    Parameters
    ----------
    alphas_to_test : list ou None
        Grille d'alphas à tester. Défaut : [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0]
        Note : alpha → 0 équivaut à Poisson.

    Returns
    -------
    Le modèle NegBin avec le meilleur alpha (AIC min).
    L'alpha retenu est stocké dans l'attribut ._alpha_used.
    """
    if alphas_to_test is None:
        alphas_to_test = [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0]

    X_train = X_train.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    X_train_sm = sm.add_constant(X_train, has_constant="add")

    best_aic = np.inf
    best_model = None
    best_alpha = None

    for alpha in alphas_to_test:
        try:
            model = sm.GLM(
                y_train,
                X_train_sm,
                family=sm.families.NegativeBinomial(alpha=alpha),
            ).fit()
            if verbose:
                print(f"        alpha={alpha:<7} → AIC={model.aic:.1f}")
            if model.aic < best_aic:
                best_aic = model.aic
                best_model = model
                best_alpha = alpha
        except Exception as e:
            if verbose:
                print(f"        alpha={alpha:<7} → échec ({type(e).__name__})")
            continue

    if best_model is None:
        raise RuntimeError("Aucune valeur d'alpha n'a convergé.")

    if verbose:
        print(f"        → alpha retenu = {best_alpha} (AIC={best_aic:.1f})")

    # On stocke l'alpha retenu pour pouvoir le récupérer ensuite
    best_model._alpha_used = best_alpha
    return best_model


# ============================================================
# Entraînement GLM Sévérité (Gamma, lien log)
# ============================================================

def train_glm_severity(X_train: pd.DataFrame, y_train: pd.Series):
    """
    Entraîne un GLM Gamma avec lien log.
    Adapté pour une cible strictement positive et asymétrique (coût moyen).
    """
    # Réaligner les indices (sécurité si chargés depuis parquet)
    X_train = X_train.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)

    X_train_sm = sm.add_constant(X_train, has_constant="add")
    model = sm.GLM(
        y_train,
        X_train_sm,
        family=sm.families.Gamma(link=sm.families.links.Log()),
    ).fit()
    return model


# ============================================================
# Prédiction (gère automatiquement l'ajout de la constante)
# ============================================================

def predict(model, X: pd.DataFrame) -> np.ndarray:
    """Applique un GLM fitté à un nouveau DataFrame (ajoute la constante)."""
    X = X.reset_index(drop=True)
    X_sm = sm.add_constant(X, has_constant="add")
    return model.predict(X_sm)


# ============================================================
# Métriques de base
# ============================================================

def summarize_model(model, name: str) -> dict:
    """Retourne un dict des métriques clés du modèle."""
    pseudo_r2 = 1 - model.deviance / model.null_deviance
    return {
        "name": name,
        "aic": float(model.aic),
        "deviance": float(model.deviance),
        "pseudo_r2": float(pseudo_r2),
        "n_obs": int(model.nobs),
        "df_resid": int(model.df_resid),
    }


# ============================================================
# Diagnostic : vérification de la surdispersion (Poisson)
# ============================================================

def check_dispersion(model_poisson) -> dict:
    """
    Teste l'hypothèse d'équidispersion du GLM Poisson via DEUX statistiques
    complémentaires calculées sur le jeu d'apprentissage :

      1. Paramètre de dispersion de Pearson :
             phi_P = sum((y_i - mu_i)^2 / mu_i) / (n - p)
         Sensible aux grands résidus.

      2. Ratio de déviance :
             phi_D = D / (n - p)
         Plus stable, mais peut sous-estimer en présence de nombreux zéros.

    Sous l'hypothèse Poisson, les deux statistiques devraient valoir ~1.
    Le calcul des deux apporte une double vérification du diagnostic.

    Interprétation (sur le plus grand des deux, par prudence) :
      - phi < 1.2      → équidispersion, Poisson validé
      - 1.2 ≤ phi < 1.5 → léger excès, toléré en pratique
      - 1.5 ≤ phi < 2.0 → surdispersion modérée, envisager NegBin
      - phi ≥ 2.0      → surdispersion forte, Poisson à rejeter

    Returns
    -------
    dict avec phi_pearson, phi_deviance, verdict, et recommandation
    """
    phi_P = model_poisson.pearson_chi2 / model_poisson.df_resid
    phi_D = model_poisson.deviance    / model_poisson.df_resid
    phi_max = max(phi_P, phi_D)  # on prend le plus conservateur pour le verdict

    if phi_max < 1.2:
        verdict = "équidispersion"
        reco = "Hypothèse Poisson validée — modèle à conserver."
    elif phi_max < 1.5:
        verdict = "léger excès"
        reco = "Poisson acceptable, mais envisager Quasi-Poisson pour des IC plus honnêtes."
    elif phi_max < 2.0:
        verdict = "surdispersion modérée"
        reco = "Remplacer Poisson par Binomiale Négative recommandé."
    else:
        verdict = "surdispersion forte"
        reco = "Poisson à rejeter. Passer à Binomiale Négative (ou Zero-Inflated)."

    return {
        "phi_pearson":    float(phi_P),
        "phi_deviance":   float(phi_D),
        "verdict":        verdict,
        "recommandation": reco,
    }


# ============================================================
# Comparaison objective Poisson vs Binomiale Négative
# ============================================================

def compare_poisson_vs_negbin(model_poisson, model_negbin) -> dict:
    """
    Compare objectivement Poisson vs Binomiale Négative via :
      - AIC (qualité ajustée de la complexité)
      - Log-vraisemblance (qualité d'ajustement brute)
      - alpha retenu (degré de surdispersion)

    Note : Poisson = cas limite de NegBin quand alpha → 0.
    Si alpha optimal ≈ 0, NegBin dégénère en Poisson et on garde Poisson
    par parcimonie.
    """
    delta_aic = model_negbin.aic - model_poisson.aic
    delta_llf = model_negbin.llf - model_poisson.llf
    alpha_hat = getattr(model_negbin, "_alpha_used", None)

    if delta_aic < -10:
        verdict = "NegBin clairement meilleur (ΔAIC < -10)"
        reco = "Basculer vers Binomiale Négative."
    elif delta_aic < -2:
        verdict = "NegBin légèrement meilleur (ΔAIC < -2)"
        reco = "NegBin recommandée, mais à vérifier avec d'autres critères."
    elif delta_aic > 2:
        verdict = "Poisson significativement meilleur (ΔAIC > 2)"
        reco = "Garder Poisson — la NegBin n'apporte rien."
    else:
        verdict = "Modèles équivalents (|ΔAIC| < 2)"
        reco = "Garder Poisson par parcimonie (principe d'Occam)."

    return {
        "aic_poisson":    float(model_poisson.aic),
        "aic_negbin":     float(model_negbin.aic),
        "delta_aic":      float(delta_aic),
        "llf_poisson":    float(model_poisson.llf),
        "llf_negbin":     float(model_negbin.llf),
        "delta_llf":      float(delta_llf),
        "alpha_negbin":   alpha_hat,
        "verdict":        verdict,
        "recommandation": reco,
    }


# ============================================================
# Sauvegarde & chargement
# ============================================================

def save_glm_models(model_freq, model_sev, out_dir: str = MODELS_DIR) -> None:
    """Sauvegarde les deux modèles GLM dans out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    joblib.dump(model_freq, FREQ_MODEL_PATH)
    joblib.dump(model_sev,  SEV_MODEL_PATH)
    print(f"[save] Modèles sauvegardés dans {out_dir}")


def load_glm_models(out_dir: str = MODELS_DIR) -> dict:
    """Recharge les deux modèles GLM depuis out_dir."""
    return {
        "frequency": joblib.load(FREQ_MODEL_PATH),
        "severity":  joblib.load(SEV_MODEL_PATH),
    }


# ============================================================
# Pipeline complet d'entraînement
# ============================================================

def train_all_glm() -> dict:
    """
    Charge les données prétraitées, entraîne les deux GLM,
    vérifie la surdispersion du modèle fréquence, compare
    Poisson vs Binomiale Négative, sauvegarde les modèles
    et retourne un résumé.
    """
    print("[1/5] Chargement des données prétraitées …")
    data = load_processed_data()

    print("[2/5] Entraînement GLM fréquence (Poisson, lien log) …")
    model_freq = train_glm_frequency(data["X_train_frequency"], data["y_train_frequency"])
    summary_freq = summarize_model(model_freq, "frequency (Poisson)")
    print(f"      AIC={summary_freq['aic']:.1f}  "
          f"déviance={summary_freq['deviance']:.1f}  "
          f"pseudo_R²={summary_freq['pseudo_r2']:.4f}")

    print("[3/5] Vérification de l'hypothèse d'équidispersion (Poisson) …")
    disp = check_dispersion(model_freq)
    print(f"      φ Pearson  = {disp['phi_pearson']:.3f}")
    print(f"      φ Déviance = {disp['phi_deviance']:.3f}")
    print(f"      Verdict    : {disp['verdict']}")
    print(f"      {disp['recommandation']}")

    print("[4/5] Comparaison Poisson vs Binomiale Négative (grid search sur alpha) …")
    model_negbin = train_glm_frequency_negbin(
        data["X_train_frequency"], data["y_train_frequency"]
    )
    comparison = compare_poisson_vs_negbin(model_freq, model_negbin)
    print(f"      AIC Poisson = {comparison['aic_poisson']:.1f}")
    print(f"      AIC NegBin  = {comparison['aic_negbin']:.1f}")
    print(f"      ΔAIC        = {comparison['delta_aic']:+.2f}")
    if comparison['alpha_negbin'] is not None:
        print(f"      alpha retenu= {comparison['alpha_negbin']}")
    print(f"      Verdict     : {comparison['verdict']}")
    print(f"      {comparison['recommandation']}")

    print("[5/5] Entraînement GLM sévérité (Gamma, lien log) …")
    model_sev = train_glm_severity(data["X_train_severity"], data["y_train_severity"])
    summary_sev = summarize_model(model_sev, "severity (Gamma)")
    print(f"      AIC={summary_sev['aic']:.1f}  "
          f"déviance={summary_sev['deviance']:.1f}  "
          f"pseudo_R²={summary_sev['pseudo_r2']:.4f}")

    save_glm_models(model_freq, model_sev)

    return {
        "model_frequency":         model_freq,
        "model_frequency_negbin":  model_negbin,
        "model_severity":          model_sev,
        "summary_frequency":       summary_freq,
        "summary_severity":        summary_sev,
        "dispersion_frequency":    disp,
        "comparison_poisson_negbin": comparison,
    }


# ============================================================
# Point d'entrée
# ============================================================

if __name__ == "__main__":
    train_all_glm()
    print("\nEntraînement GLM terminé.")