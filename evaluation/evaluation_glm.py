"""Utilitaires d'evaluation pour la refactorisation GLM modulaire."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import mean_absolute_error
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.models.modelisation_glm import ResultatsModelisation


def calculer_metriques_surdispersion(
    resultats: ResultatsModelisation,
) -> dict[str, float | str]:
    """Reproduit le diagnostic de surdispersion du modele de Poisson."""

    poisson = resultats.frequence.poisson
    ratio_deviance = poisson.deviance / poisson.df_resid
    ratio_pearson = poisson.pearson_chi2 / poisson.df_resid
    conclusion = (
        "surdispersion"
        if ratio_deviance > 1.2 or ratio_pearson > 1.2
        else "ok"
    )
    return {
        "ratio_deviance": ratio_deviance,
        "ratio_pearson": ratio_pearson,
        "conclusion": conclusion,
    }


def comparer_modeles_frequence(
    resultats: ResultatsModelisation,
) -> dict[str, float | str]:
    """Compare Poisson et Binomiale Negative comme dans le notebook."""

    y_train = resultats.contexte.y_train_frequence
    mu_nb = resultats.frequence.binomiale_negative.predict(
        resultats.frequence.x_train_sm
    )
    alpha = 1.0
    zeros_reels = float((y_train == 0).mean())
    zeros_predits_nb = (1 / (1 + alpha * mu_nb)) ** (1 / alpha)
    zeros_predits_moyenne = float(np.mean(zeros_predits_nb))
    ecart = abs(zeros_reels - zeros_predits_moyenne)

    return {
        "aic_poisson": resultats.frequence.poisson.aic,
        "aic_binomiale_negative": resultats.frequence.binomiale_negative.aic,
        "zeros_reels": zeros_reels,
        "zeros_predits_nb": zeros_predits_moyenne,
        "ecart_zero": ecart,
    }


def evaluer_zinb_contre_nb(
    resultats: ResultatsModelisation,
) -> dict[str, float | str | None]:
    """Compare la NB epuree et le ZINB epure."""

    zeros_reels = float((resultats.contexte.y_train_frequence == 0).mean())
    zinb_epure = resultats.frequence.zinb_epure

    if zinb_epure is None:
        return {
            "aic_nb_final": resultats.frequence.binomiale_negative_finale.aic,
            "aic_zinb_epure": None,
            "zeros_reels": zeros_reels,
            "zeros_predits_zinb": None,
            "modele_retenu": "binomiale_negative_finale",
        }

    probabilites_zinb = zinb_epure.predict(
        resultats.frequence.x_train_epure,
        exog_infl=resultats.frequence.x_train_epure,
        which="prob",
    )
    if hasattr(probabilites_zinb, "iloc"):
        prob_zero_moyenne = float(probabilites_zinb.iloc[:, 0].mean())
    else:
        prob_zero_moyenne = float(np.asarray(probabilites_zinb)[:, 0].mean())

    modele_retenu = (
        "zinb_epure"
        if zinb_epure.aic < resultats.frequence.binomiale_negative_finale.aic
        else "binomiale_negative_finale"
    )
    return {
        "aic_nb_final": resultats.frequence.binomiale_negative_finale.aic,
        "aic_zinb_epure": zinb_epure.aic,
        "zeros_reels": zeros_reels,
        "zeros_predits_zinb": prob_zero_moyenne,
        "modele_retenu": modele_retenu,
    }


def evaluer_zinb_force(
    resultats: ResultatsModelisation,
) -> dict[str, float | None]:
    """Calcule les indicateurs du ZINB force."""

    modele_force = resultats.frequence.zinb_force
    if modele_force is None:
        return {
            "aic_zinb_force": None,
            "zeros_predits_zinb": None,
        }

    probabilite_zero = modele_force.predict(
        resultats.frequence.x_train_epure,
        exog_infl=resultats.frequence.x_train_inflation,
        which="prob",
    )
    if hasattr(probabilite_zero, "iloc"):
        zeros_predits = float(probabilite_zero.iloc[:, 0].mean())
    else:
        zeros_predits = float(np.asarray(probabilite_zero)[:, 0].mean())

    return {
        "aic_zinb_force": modele_force.aic,
        "zeros_predits_zinb": zeros_predits,
    }


def construire_table_vif(resultats: ResultatsModelisation) -> pd.DataFrame:
    """Construit la table des VIF sur la matrice frequence."""

    x_train_sm = resultats.frequence.x_train_sm
    table_vif = pd.DataFrame({"Variable": x_train_sm.columns})
    table_vif["VIF"] = [
        variance_inflation_factor(x_train_sm.values, indice)
        for indice in range(x_train_sm.shape[1])
    ]
    return table_vif.sort_values(by="VIF", ascending=False).reset_index(drop=True)


def evaluer_equilibre_financier_tweedie(
    resultats: ResultatsModelisation,
) -> dict[str, float]:
    """Reproduit le bilan financier du modele Tweedie."""

    index_test = resultats.contexte.x_test_tweedie.index
    exposition = resultats.contexte.df.loc[index_test, "exposure"]
    prime_totale_predite = float(
        np.sum(resultats.tweedie.predictions_test * exposition)
    )
    cout_total_reel = float(np.sum(resultats.contexte.y_test_tweedie * exposition))
    ecart = (prime_totale_predite - cout_total_reel) / cout_total_reel
    return {
        "cout_total_reel": cout_total_reel,
        "prime_totale_predite": prime_totale_predite,
        "ecart": ecart,
    }


def evaluer_predictions_tweedie(
    resultats: ResultatsModelisation,
) -> dict[str, float]:
    """Calcule les metriques de prediction du Tweedie sur le test."""

    y_test = resultats.contexte.y_test_tweedie
    y_pred = resultats.tweedie.predictions_test
    return {
        "prime_pure_moyenne_reelle": float(y_test.mean()),
        "prime_pure_moyenne_predite": float(y_pred.mean()),
        "mae": float(mean_absolute_error(y_test, y_pred)),
    }


def calculer_coefficient_gini(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Calcule la courbe de Lorenz et le Gini comme dans le notebook."""

    paires_triees = sorted(zip(y_pred, y_true), key=lambda paire: paire[0])
    y_true_trie = np.array([paire[1] for paire in paires_triees])
    cumul_reel = np.cumsum(y_true_trie) / np.sum(y_true_trie)
    cumul_population = np.arange(1, len(cumul_reel) + 1) / len(cumul_reel)
    aire_sous_courbe = np.trapezoid(cumul_reel, cumul_population)
    gini = 2 * (0.5 - aire_sous_courbe)
    return cumul_population, cumul_reel, float(gini)


def evaluer_diagnostics_gamma(
    resultats: ResultatsModelisation,
) -> dict[str, Any]:
    """Retourne les elements du diagnostic Gamma final."""

    residus = resultats.severite.gamma_final.resid_deviance
    ratio_pearson = (
        resultats.severite.gamma_final.pearson_chi2
        / resultats.severite.gamma_final.df_resid
    )
    return {
        "residus": residus,
        "ratio_pearson": float(ratio_pearson),
    }


def comparer_gamma_et_inverse_gaussienne(
    resultats: ResultatsModelisation,
) -> dict[str, float]:
    """Compare les modeles Gamma final et Inverse-Gaussienne."""

    inverse_gaussienne = resultats.severite.inverse_gaussienne
    return {
        "aic_gamma": resultats.severite.gamma_final.aic,
        "aic_inverse_gaussienne": inverse_gaussienne.aic,
        "ratio_pearson_inverse_gaussienne": float(
            inverse_gaussienne.pearson_chi2 / inverse_gaussienne.df_resid
        ),
    }


def comparer_tweedie_vs_frequence_severite(
    resultats: ResultatsModelisation,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Compare Tweedie et l'approche Frequence x Severite."""

    modele_zinb_force = resultats.frequence.zinb_force
    if modele_zinb_force is None:
        raise ValueError(
            "Le ZINB force n'est pas disponible. "
            "Lancez le pipeline complet avant cette comparaison."
        )

    x_test_t_sm = sm.add_constant(resultats.contexte.x_test_tweedie, has_constant="add")
    exposition_test = resultats.contexte.df.loc[
        resultats.contexte.x_test_tweedie.index,
        "exposure",
    ]

    x_test_inflation = x_test_t_sm[
        [
            colonne
            for colonne in resultats.contexte.colonnes_inflation
            if colonne in x_test_t_sm.columns
        ]
    ]
    prediction_frequence_zinb = modele_zinb_force.predict(
        exog=x_test_t_sm,
        exog_infl=x_test_inflation,
        exposure=exposition_test,
    )

    x_test_original = resultats.contexte.x_final_df.loc[
        resultats.contexte.x_test_tweedie.index
    ]
    colonnes_severite = [
        colonne
        for colonne in resultats.contexte.variables_severite_finales
        if colonne in x_test_original.columns
    ]
    x_test_severite = sm.add_constant(
        x_test_original[colonnes_severite],
        has_constant="add",
    )
    prediction_severite_ig = resultats.severite.inverse_gaussienne.predict(
        x_test_severite
    )

    prime_pure_decomposee = prediction_frequence_zinb * prediction_severite_ig
    prime_pure_tweedie = (
        resultats.tweedie.resultat.predict(x_test_t_sm) * exposition_test
    )

    df_comparaison = pd.DataFrame(
        {
            "Réel (Obsérvé)": resultats.contexte.df.loc[
                resultats.contexte.x_test_tweedie.index,
                "Cost_claims_year",
            ],
            "Prédiction Tweedie": prime_pure_tweedie,
            "Prédiction Freq x Sev": prime_pure_decomposee,
        }
    )
    biais_tweedie = (
        df_comparaison["Prédiction Tweedie"].sum()
        / df_comparaison["Réel (Obsérvé)"].sum()
    ) - 1
    biais_decompose = (
        df_comparaison["Prédiction Freq x Sev"].sum()
        / df_comparaison["Réel (Obsérvé)"].sum()
    ) - 1
    metriques = {
        "biais_tweedie": float(biais_tweedie),
        "biais_frequence_x_severite": float(biais_decompose),
    }
    return df_comparaison, metriques


def construire_validation_segments(
    resultats: ResultatsModelisation,
) -> pd.DataFrame:
    """Construit la validation par segment d'age."""

    index_test = resultats.contexte.x_test_tweedie.index
    exposition = resultats.contexte.df.loc[index_test, "exposure"]
    prime_pure_tweedie = (
        resultats.tweedie.resultat.predict(
            sm.add_constant(resultats.contexte.x_test_tweedie, has_constant="add")
        )
        * exposition
    )

    df_validation = pd.DataFrame(index=index_test)
    df_validation["Reel"] = resultats.contexte.df.loc[index_test, "Cost_claims_year"]
    df_validation["Pred_Tweedie"] = prime_pure_tweedie

    colonnes_age = [
        colonne
        for colonne in resultats.contexte.x_final_df.columns
        if "age_driver_band" in colonne
    ]
    df_validation["Tranche_Age"] = (
        resultats.contexte.x_final_df.loc[index_test, colonnes_age]
        .idxmax(axis=1)
        .str.replace("cat__age_driver_band_", "", regex=False)
    )

    segmentation = (
        df_validation.groupby("Tranche_Age")[["Reel", "Pred_Tweedie"]]
        .mean()
        .round(2)
    )
    segmentation["Difference_%"] = (
        (segmentation["Pred_Tweedie"] / segmentation["Reel"]) - 1
    ) * 100
    return segmentation.sort_values("Reel", ascending=False)


def construire_table_comparaison_modeles(
    resultats: ResultatsModelisation,
) -> pd.DataFrame:
    """Construit la table finale de comparaison des modeles."""

    ratio_poisson = (
        resultats.frequence.poisson.pearson_chi2
        / resultats.frequence.poisson.df_resid
    )
    ratio_nb = (
        resultats.frequence.binomiale_negative_finale.pearson_chi2
        / resultats.frequence.binomiale_negative_finale.df_resid
    )
    ratio_gamma = (
        resultats.severite.gamma_final.pearson_chi2
        / resultats.severite.gamma_final.df_resid
    )
    ratio_ig = (
        resultats.severite.inverse_gaussienne.pearson_chi2
        / resultats.severite.inverse_gaussienne.df_resid
    )
    ratio_tweedie = (
        resultats.tweedie.resultat.pearson_chi2
        / resultats.tweedie.resultat.df_resid
    )

    lignes = [
        {
            "Modèle": "Poisson (Fréquence)",
            "AIC": f"{resultats.frequence.poisson.aic:.2f}",
            "Ratio Pearson": f"{ratio_poisson:.4f}",
            "Usage Métier": "Comptage (Bruit élevé)",
        },
        {
            "Modèle": "Binomiale Négative Épurée",
            "AIC": f"{resultats.frequence.binomiale_negative_finale.aic:.2f}",
            "Ratio Pearson": f"{ratio_nb:.4f}",
            "Usage Métier": "Comptage (Robuste)",
        },
    ]

    if resultats.frequence.zinb_force is not None:
        lignes.append(
            {
                "Modèle": "ZINB (Zéro-Inflated) Forcé",
                "AIC": f"{resultats.frequence.zinb_force.aic:.2f}",
                "Ratio Pearson": "N/A",
                "Usage Métier": "Comptage (Précision Zéros)",
            }
        )

    lignes.extend(
        [
            {
                "Modèle": "Sévérité (Gamma) Épurée",
                "AIC": f"{resultats.severite.gamma_final.aic:.2f}",
                "Ratio Pearson": f"{ratio_gamma:.4f}",
                "Usage Métier": "Coût moyen (Standard)",
            },
            {
                "Modèle": "Sévérité (Inv.-Gaussienne)",
                "AIC": f"{resultats.severite.inverse_gaussienne.aic:.2f}",
                "Ratio Pearson": f"{ratio_ig:.4f}",
                "Usage Métier": "Coût moyen (Queue lourde)",
            },
            {
                "Modèle": "Tweedie (Prime Pure Directe)",
                "AIC": f"{resultats.tweedie.resultat.aic:.2f}",
                "Ratio Pearson": f"{ratio_tweedie:.4f}",
                "Usage Métier": "Tarif direct (Tout-en-un)",
            },
        ]
    )

    return pd.DataFrame(lignes)


def construire_recommandation_finale(
    resultats: ResultatsModelisation,
) -> dict[str, float | str]:
    """Construit la recommandation finale telle que lue dans le notebook."""

    bilan_tweedie = evaluer_equilibre_financier_tweedie(resultats)
    _, _, score_gini = calculer_coefficient_gini(
        resultats.contexte.y_test_tweedie.values,
        resultats.tweedie.predictions_test.values,
    )

    meilleur_modele_frequence = "Binomiale Négative Épurée"
    aic_meilleur_modele_frequence = resultats.frequence.binomiale_negative_finale.aic

    if resultats.frequence.zinb_force is not None:
        meilleur_modele_frequence = "ZINB Forcé"
        aic_meilleur_modele_frequence = resultats.frequence.zinb_force.aic
    elif resultats.frequence.resultat_final is resultats.frequence.zinb_epure:
        meilleur_modele_frequence = "ZINB Épuré"
        aic_meilleur_modele_frequence = resultats.frequence.zinb_epure.aic

    return {
        "meilleur_modele_frequence": meilleur_modele_frequence,
        "aic_meilleur_modele_frequence": float(aic_meilleur_modele_frequence),
        "meilleur_modele_severite": "Inverse-Gaussienne",
        "aic_meilleur_modele_severite": float(
            resultats.severite.inverse_gaussienne.aic
        ),
        "modele_recommande_production": "Tweedie",
        "biais_tweedie": float(bilan_tweedie["ecart"]),
        "score_gini": float(score_gini),
    }


def calculer_gini_decroissant_calibration(
    resultats: ResultatsModelisation,
) -> dict[str, Any]:
    """Reproduit la section Gini decroissant et calibration par decile."""

    y_true = resultats.contexte.y_test_tweedie.values
    y_pred = resultats.tweedie.predictions_test.values

    ordre_decroissant = np.argsort(-y_pred)
    y_true_trie = y_true[ordre_decroissant]

    lx = np.arange(1, len(y_true) + 1) / len(y_true)
    ly_decroissant = np.cumsum(y_true_trie) / np.sum(y_true_trie)
    aire_lorenz = np.trapezoid(ly_decroissant, lx)
    gini_decroissant = 2 * aire_lorenz - 1

    df_calibration = pd.DataFrame({"y_true": y_true, "y_pred": y_pred})
    df_calibration["decile"] = pd.qcut(
        df_calibration["y_pred"],
        q=10,
        labels=False,
        duplicates="drop",
    )
    df_calibration["decile"] = 10 - df_calibration["decile"]
    calibration = (
        df_calibration.groupby("decile")[["y_true", "y_pred"]]
        .mean()
        .sort_index()
    )

    return {
        "gini_decroissant": float(gini_decroissant),
        "calibration": calibration,
    }


__all__ = [
    "calculer_coefficient_gini",
    "calculer_gini_decroissant_calibration",
    "calculer_metriques_surdispersion",
    "comparer_gamma_et_inverse_gaussienne",
    "comparer_modeles_frequence",
    "comparer_tweedie_vs_frequence_severite",
    "construire_recommandation_finale",
    "construire_table_comparaison_modeles",
    "construire_table_vif",
    "construire_validation_segments",
    "evaluer_diagnostics_gamma",
    "evaluer_equilibre_financier_tweedie",
    "evaluer_predictions_tweedie",
    "evaluer_zinb_contre_nb",
    "evaluer_zinb_force",
]
