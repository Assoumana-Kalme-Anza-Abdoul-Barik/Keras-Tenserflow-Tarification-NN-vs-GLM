"""Utilitaires de visualisation pour la refactorisation GLM modulaire."""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from evaluation.evaluation_glm import (
    calculer_coefficient_gini,
    comparer_tweedie_vs_frequence_severite,
    evaluer_diagnostics_gamma,
)
from src.models.modelisation_glm import (
    COLONNES_QUALITATIVES,
    COLONNES_QUANTITATIVES,
    ResultatsModelisation,
    preparer_dataframe_visualisation,
)

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.dpi"] = 120


def obtenir_resume_types_variables(df: pd.DataFrame) -> pd.DataFrame:
    """Construit la table de synthese des types de variables."""

    return pd.DataFrame(
        {
            "Type": df.dtypes,
            "Valeurs_Uniques": df.nunique(),
            "Exemple_Valeur": df.iloc[0],
        }
    )


def tracer_distributions_qualitatives(
    df: pd.DataFrame,
    colonnes: list[str] | None = None,
) -> plt.Figure:
    """Trace les distributions qualitatives du notebook."""

    colonnes = colonnes or COLONNES_QUALITATIVES
    df_trace = preparer_dataframe_visualisation(df)
    nombre_colonnes = 3
    nombre_lignes = math.ceil(len(colonnes) / nombre_colonnes)
    figure, axes = plt.subplots(
        nombre_lignes,
        nombre_colonnes,
        figsize=(15, 4 * nombre_lignes),
    )
    axes = np.atleast_1d(axes).flatten()

    for indice, colonne in enumerate(colonnes):
        sns.countplot(
            data=df_trace,
            x=colonne,
            ax=axes[indice],
            palette="viridis",
            edgecolor="black",
            alpha=0.8,
        )
        axes[indice].set_title(f"Distribution : {colonne}", weight="bold")
        axes[indice].set_ylabel("Nombre de contrats")
        axes[indice].set_xlabel("")

    for axe in axes[len(colonnes):]:
        figure.delaxes(axe)

    figure.tight_layout()
    return figure


def tracer_distributions_quantitatives(
    df: pd.DataFrame,
    colonnes: list[str] | None = None,
) -> plt.Figure:
    """Trace les distributions quantitatives du notebook."""

    colonnes = colonnes or COLONNES_QUANTITATIVES
    nombre_colonnes = 3
    nombre_lignes = math.ceil(len(colonnes) / nombre_colonnes)
    figure, axes = plt.subplots(
        nombre_lignes,
        nombre_colonnes,
        figsize=(15, 4 * nombre_lignes),
    )
    axes = np.atleast_1d(axes).flatten()

    for indice, colonne in enumerate(colonnes):
        sns.histplot(
            data=df,
            x=colonne,
            ax=axes[indice],
            color="#2a9d8f",
            kde=True,
            edgecolor="white",
            bins=30,
        )
        axes[indice].set_title(f"Distribution : {colonne}", weight="bold")
        axes[indice].set_ylabel("Frequence")
        axes[indice].set_xlabel("")

    for axe in axes[len(colonnes):]:
        figure.delaxes(axe)

    figure.tight_layout()
    return figure


def tracer_courbe_lorenz(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> tuple[plt.Figure, float]:
    """Trace la courbe de Lorenz du notebook."""

    population, cumul_reel, score_gini = calculer_coefficient_gini(y_true, y_pred)
    figure, axe = plt.subplots(figsize=(9, 6))
    axe.plot(
        population,
        cumul_reel,
        label=f"Modele Tweedie (Gini = {score_gini:.3f})",
        color="#e76f51",
        lw=3,
    )
    axe.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Modele Aleatoire (Gini = 0)")
    axe.fill_between(
        population,
        population,
        cumul_reel,
        color="#e76f51",
        alpha=0.15,
    )
    axe.set_title("Performance du Modele : Courbe de Lorenz", weight="bold")
    axe.set_xlabel(
        "Fraction cumulee de la population triee par prime predite",
    )
    axe.set_ylabel("Fraction cumulee de la charge sinistre reelle")
    axe.legend(loc="upper left")
    axe.grid(True, linestyle=":", alpha=0.6)
    figure.tight_layout()
    return figure, score_gini


def tracer_relativites_tweedie(
    resultats: ResultatsModelisation,
) -> tuple[plt.Figure, pd.Series]:
    """Trace les relativites du modele Tweedie."""

    coefficients = resultats.tweedie.resultat.params.drop("const")
    relativites = np.exp(coefficients).sort_values()

    figure, axe = plt.subplots(figsize=(10, 8))
    relativites.plot(
        kind="barh",
        color="#264653",
        edgecolor="black",
        alpha=0.8,
        ax=axe,
    )
    axe.axvline(x=1, color="red", linestyle="--", label="Reference")
    axe.set_title("Impact des variables sur la Prime Pure (Tweedie)", weight="bold")
    axe.set_xlabel("Multiplicateur de Prime")
    axe.set_ylabel("Variables")
    axe.legend()
    axe.grid(axis="x", linestyle=":", alpha=0.6)
    figure.tight_layout()
    return figure, relativites


def tracer_diagnostics_gamma(
    resultats: ResultatsModelisation,
) -> tuple[plt.Figure, float]:
    """Trace les diagnostics du Gamma final."""

    donnees_diagnostic = evaluer_diagnostics_gamma(resultats)
    residus = donnees_diagnostic["residus"]
    figure, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].scatter(
        resultats.severite.gamma_final.predict(),
        residus,
        alpha=0.3,
        color="#457b9d",
    )
    axes[0].axhline(y=0, color="red", linestyle="--")
    axes[0].set_title("Residus de Deviance vs Predictions", weight="bold")
    axes[0].set_xlabel("Cout Moyen Predit")
    axes[0].set_ylabel("Residus")

    stats.probplot(residus, dist="norm", plot=axes[1])
    axes[1].get_lines()[0].set_markerfacecolor("#457b9d")
    axes[1].get_lines()[0].set_markeredgecolor("#457b9d")
    axes[1].get_lines()[0].set_alpha(0.3)
    axes[1].set_title("Q-Q Plot des Residus de Deviance", weight="bold")

    figure.tight_layout()
    return figure, float(donnees_diagnostic["ratio_pearson"])


def tracer_qq_inverse_gaussienne(resultats: ResultatsModelisation) -> plt.Figure:
    """Trace le Q-Q plot du modele Inverse-Gaussienne."""

    figure = plt.figure(figsize=(7, 5))
    stats.probplot(
        resultats.severite.inverse_gaussienne.resid_deviance,
        dist="norm",
        plot=plt,
    )
    plt.gca().get_lines()[0].set_markerfacecolor("#e63946")
    plt.gca().get_lines()[0].set_alpha(0.3)
    plt.title("Q-Q Plot : Loi Inverse-Gaussienne", weight="bold")
    plt.grid(True, linestyle=":", alpha=0.6)
    figure.tight_layout()
    return figure


def calculer_lift_chart(
    df_evaluation: pd.DataFrame,
    colonne_cible: str,
    colonne_prediction: str,
    nombre_bins: int = 10,
) -> pd.DataFrame:
    """Calcule les moyennes par decile pour un lift chart."""

    df_trie = df_evaluation.sort_values(colonne_prediction).copy()
    df_trie["bin"] = pd.qcut(np.arange(len(df_trie)), nombre_bins, labels=False)
    return df_trie.groupby("bin").agg(
        {colonne_cible: "mean", colonne_prediction: "mean"}
    )


def tracer_double_lift_chart(
    resultats: ResultatsModelisation,
) -> tuple[plt.Figure, pd.DataFrame, pd.DataFrame]:
    """Trace le double lift chart Tweedie vs Frequence x Severite."""

    df_comparaison, _ = comparer_tweedie_vs_frequence_severite(resultats)
    df_evaluation = pd.DataFrame(
        {
            "Reel": df_comparaison["Réel (Obsérvé)"],
            "Tweedie": df_comparaison["Prédiction Tweedie"],
            "Freq_x_Sev": df_comparaison["Prédiction Freq x Sev"],
        }
    )

    lift_tweedie = calculer_lift_chart(df_evaluation, "Reel", "Tweedie")
    lift_decompose = calculer_lift_chart(df_evaluation, "Reel", "Freq_x_Sev")

    figure, axe = plt.subplots(figsize=(10, 6))
    axe.plot(
        lift_tweedie.index,
        lift_tweedie["Reel"],
        "ko-",
        label="Reel (Moyenne par decile)",
        lw=2,
    )
    axe.plot(
        lift_tweedie.index,
        lift_tweedie["Tweedie"],
        "s--",
        color="#2a9d8f",
        label="Prediction Tweedie",
    )
    axe.plot(
        lift_decompose.index,
        lift_decompose["Freq_x_Sev"],
        "v--",
        color="#e76f51",
        label="Prediction Freq x Sev",
    )
    axe.set_title(
        "Double Lift Chart : quel modele suit le mieux la realite ?",
        weight="bold",
    )
    axe.set_xlabel("Deciles de risque du moins risque au plus risque")
    axe.set_ylabel("Prime Pure Moyenne (€)")
    axe.legend()
    axe.grid(alpha=0.3)
    figure.tight_layout()
    return figure, lift_tweedie, lift_decompose


__all__ = [
    "calculer_lift_chart",
    "obtenir_resume_types_variables",
    "tracer_courbe_lorenz",
    "tracer_diagnostics_gamma",
    "tracer_distributions_qualitatives",
    "tracer_distributions_quantitatives",
    "tracer_double_lift_chart",
    "tracer_qq_inverse_gaussienne",
    "tracer_relativites_tweedie",
]
