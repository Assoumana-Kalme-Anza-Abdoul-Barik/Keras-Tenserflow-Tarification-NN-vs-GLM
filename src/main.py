"""Point d'entree unique pour le workflow GLM modulaire.

Commande conseillée depuis la racine du projet :
    python -m src.main
"""

from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluation.evaluation_glm import (
    calculer_gini_decroissant_calibration,
    calculer_metriques_surdispersion,
    comparer_gamma_et_inverse_gaussienne,
    comparer_modeles_frequence,
    comparer_tweedie_vs_frequence_severite,
    construire_recommandation_finale,
    construire_table_comparaison_modeles,
    construire_table_vif,
    construire_validation_segments,
    evaluer_equilibre_financier_tweedie,
    evaluer_predictions_tweedie,
    evaluer_zinb_contre_nb,
    evaluer_zinb_force,
)
from evaluation.visualisation_glm import (
    obtenir_resume_types_variables,
    tracer_courbe_lorenz,
    tracer_diagnostics_gamma,
    tracer_distributions_qualitatives,
    tracer_distributions_quantitatives,
    tracer_double_lift_chart,
    tracer_qq_inverse_gaussienne,
    tracer_relativites_tweedie,
)
from src.models.modelisation_glm import (
    CHEMIN_DONNEES_DEFAUT,
    ResultatsModelisation,
    executer_pipeline_modelisation,
    preparer_dataframe_visualisation,
)

RACINE_PROJET = Path(__file__).resolve().parents[1]
DOSSIER_SORTIE_DEFAUT = RACINE_PROJET / "evaluation" / "artifacts" / "glm"


@dataclass
class ModelesFinauxSelectionnes:
    """Modeles finaux retenus pour affichage et sauvegarde."""

    nom_frequence: str
    modele_frequence: Any
    nom_severite: str
    modele_severite: Any
    nom_production: str
    modele_production: Any


def analyser_arguments() -> argparse.Namespace:
    """Analyse les arguments de la ligne de commande."""

    analyseur = argparse.ArgumentParser(
        description=(
            "Execute le workflow GLM modulaire et sauvegarde les sorties "
            "principales du notebook refactorise."
        )
    )
    analyseur.add_argument(
        "--chemin-donnees",
        "--data-path",
        dest="chemin_donnees",
        type=Path,
        default=CHEMIN_DONNEES_DEFAUT,
        help="Chemin vers le dossier des donnees pretraitees.",
    )
    analyseur.add_argument(
        "--dossier-sortie",
        "--output-dir",
        dest="dossier_sortie",
        type=Path,
        default=DOSSIER_SORTIE_DEFAUT,
        help="Dossier de sauvegarde des tableaux, metriques, graphes et modeles.",
    )
    analyseur.add_argument(
        "--sans-graphiques",
        "--skip-plots",
        dest="sans_graphiques",
        action="store_true",
        help="N'enregistre pas les figures, uniquement les tableaux et modeles.",
    )
    analyseur.add_argument(
        "--avec-eda",
        "--include-eda",
        dest="avec_eda",
        action="store_true",
        help="Sauvegarde aussi les graphiques exploratoires et la table des types.",
    )
    analyseur.add_argument(
        "--avec-zinb",
        dest="avec_zinb",
        action="store_true",
        help=(
            "Active la branche avancée avec ZINB pour la comparaison "
            "supplémentaire. Désactivé par défaut dans le pipeline principal."
        ),
    )
    return analyseur.parse_args()


def afficher_titre(titre: str) -> None:
    """Affiche un titre de section dans le terminal."""

    ligne = "=" * len(titre)
    print(f"\n{ligne}\n{titre}\n{ligne}")


def convertir_vers_builtin(valeur: Any) -> Any:
    """Convertit les objets numpy et Path pour JSON."""

    if isinstance(valeur, dict):
        return {
            cle: convertir_vers_builtin(element)
            for cle, element in valeur.items()
        }
    if isinstance(valeur, list):
        return [convertir_vers_builtin(element) for element in valeur]
    if isinstance(valeur, tuple):
        return [convertir_vers_builtin(element) for element in valeur]
    if isinstance(valeur, Path):
        return str(valeur)
    if isinstance(valeur, (np.floating, np.integer)):
        return valeur.item()
    return valeur


def sauvegarder_dataframe(dataframe: pd.DataFrame, chemin: Path) -> None:
    """Sauvegarde un DataFrame au format CSV."""

    dataframe.to_csv(chemin, encoding="utf-8")


def sauvegarder_json(contenu: dict[str, Any], chemin: Path) -> None:
    """Sauvegarde un dictionnaire au format JSON."""

    chemin.write_text(
        json.dumps(
            convertir_vers_builtin(contenu),
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def sauvegarder_figure(figure: plt.Figure, chemin: Path) -> None:
    """Sauvegarde puis ferme une figure Matplotlib."""

    figure.savefig(chemin, bbox_inches="tight")
    plt.close(figure)


def configurer_warnings(avec_zinb: bool) -> None:
    """Nettoie les warnings bénins du pipeline principal."""

    warnings.filterwarnings(
        "ignore",
        message="The log link alias is deprecated. Use Log instead.",
        category=FutureWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message="divide by zero encountered in scalar divide",
        category=RuntimeWarning,
    )

    if not avec_zinb:
        warnings.filterwarnings(
            "ignore",
            category=RuntimeWarning,
            module=r"statsmodels\..*",
        )


def selectionner_modeles_finaux(
    resultats: ResultatsModelisation,
) -> ModelesFinauxSelectionnes:
    """Selectionne les modeles finaux a afficher et a exporter."""

    if resultats.frequence.zinb_force is not None:
        nom_frequence = "ZINB forcé"
        modele_frequence = resultats.frequence.zinb_force
    elif resultats.frequence.resultat_final is resultats.frequence.zinb_epure:
        nom_frequence = "ZINB épuré"
        modele_frequence = resultats.frequence.resultat_final
    else:
        nom_frequence = "Binomiale négative épurée"
        modele_frequence = resultats.frequence.resultat_final

    return ModelesFinauxSelectionnes(
        nom_frequence=nom_frequence,
        modele_frequence=modele_frequence,
        nom_severite="Inverse-Gaussienne",
        modele_severite=resultats.severite.inverse_gaussienne,
        nom_production="Tweedie",
        modele_production=resultats.tweedie.resultat,
    )


def afficher_sortie_modele(nom_modele: str, modele: Any) -> None:
    """Affiche proprement le `summary()` d'un modele dans le terminal."""

    separateur = "-" * 80
    print(f"\n{separateur}\n{nom_modele}\n{separateur}")
    print(modele.summary())


def afficher_modeles_finaux_terminal(
    modeles_finaux: ModelesFinauxSelectionnes,
) -> None:
    """Affiche les modeles finaux et leurs sorties dans le terminal."""

    afficher_titre("3. SORTIE DES MODÈLES FINAUX")
    print(f"Modèle final de production : {modeles_finaux.nom_production}")
    print(
        "Approche décomposée finale : "
        f"{modeles_finaux.nom_frequence} + {modeles_finaux.nom_severite}"
    )

    afficher_sortie_modele(
        f"Modèle final fréquence : {modeles_finaux.nom_frequence}",
        modeles_finaux.modele_frequence,
    )
    afficher_sortie_modele(
        f"Modèle final sévérité : {modeles_finaux.nom_severite}",
        modeles_finaux.modele_severite,
    )
    afficher_sortie_modele(
        f"Modèle final production : {modeles_finaux.nom_production}",
        modeles_finaux.modele_production,
    )


def sauvegarder_modele_joblib(modele: Any, chemin: Path) -> None:
    """Sauvegarde un modele au format joblib."""

    joblib.dump(modele, chemin)


def sauvegarder_modeles_finaux_joblib(
    resultats: ResultatsModelisation,
    modeles_finaux: ModelesFinauxSelectionnes,
    dossier_sortie: Path,
) -> Path:
    """Sauvegarde les modeles finaux en joblib."""

    dossier_modeles = dossier_sortie / "modeles_finaux_joblib"
    dossier_modeles.mkdir(parents=True, exist_ok=True)

    chemin_modele_frequence = dossier_modeles / "modele_final_frequence.joblib"
    chemin_modele_severite = dossier_modeles / "modele_final_severite.joblib"
    chemin_modele_tweedie = dossier_modeles / "modele_final_tweedie.joblib"
    chemin_preprocesseur = dossier_modeles / "preprocesseur_notebook.joblib"

    sauvegarder_modele_joblib(
        modeles_finaux.modele_frequence,
        chemin_modele_frequence,
    )
    sauvegarder_modele_joblib(
        modeles_finaux.modele_severite,
        chemin_modele_severite,
    )
    sauvegarder_modele_joblib(
        modeles_finaux.modele_production,
        chemin_modele_tweedie,
    )
    sauvegarder_modele_joblib(resultats.contexte.preprocesseur, chemin_preprocesseur)

    metadonnees = {
        "modele_frequence": modeles_finaux.nom_frequence,
        "modele_severite": modeles_finaux.nom_severite,
        "modele_production": modeles_finaux.nom_production,
        "chemins": {
            "modele_frequence": chemin_modele_frequence,
            "modele_severite": chemin_modele_severite,
            "modele_tweedie": chemin_modele_tweedie,
            "preprocesseur": chemin_preprocesseur,
        },
        "colonnes_modele_frequence": getattr(
            modeles_finaux.modele_frequence.model,
            "exog_names",
            [],
        ),
        "colonnes_modele_severite": getattr(
            modeles_finaux.modele_severite.model,
            "exog_names",
            [],
        ),
        "colonnes_modele_tweedie": getattr(
            modeles_finaux.modele_production.model,
            "exog_names",
            [],
        ),
    }
    sauvegarder_json(
        metadonnees,
        dossier_modeles / "metadonnees_modeles_finaux.json",
    )
    return dossier_modeles


def executer_workflow(
    dossier_sortie: Path,
    chemin_donnees: Path,
    sans_graphiques: bool,
    avec_eda: bool,
    avec_zinb: bool,
) -> None:
    """Execute toute la chaine modelisation + evaluation + visualisation."""

    dossier_sortie.mkdir(parents=True, exist_ok=True)
    configurer_warnings(avec_zinb=avec_zinb)

    afficher_titre("1. MODÉLISATION")
    print(f"Chemin des données : {chemin_donnees}")
    print(f"Dossier de sortie  : {dossier_sortie}")
    if avec_zinb:
        print("Mode avancé : branche ZINB activée.")
    else:
        print("Mode principal : ZINB désactivé par défaut.")
    resultats = executer_pipeline_modelisation(
        chemin_donnees=chemin_donnees,
        avec_zinb=avec_zinb,
    )
    print("Pipeline de modélisation exécuté avec succès.")

    modeles_finaux = selectionner_modeles_finaux(resultats)
    dossier_modeles = sauvegarder_modeles_finaux_joblib(
        resultats=resultats,
        modeles_finaux=modeles_finaux,
        dossier_sortie=dossier_sortie,
    )
    print(f"Modèles finaux sauvegardés en joblib dans : {dossier_modeles}")

    afficher_titre("2. ÉVALUATION")
    surdispersion = calculer_metriques_surdispersion(resultats)
    metriques_frequence = comparer_modeles_frequence(resultats)
    metriques_severite = comparer_gamma_et_inverse_gaussienne(resultats)
    bilan_tweedie = evaluer_equilibre_financier_tweedie(resultats)
    metriques_tweedie = evaluer_predictions_tweedie(resultats)
    table_comparaison = construire_table_comparaison_modeles(resultats)
    table_vif = construire_table_vif(resultats)
    validation_segments = construire_validation_segments(resultats)
    gini_decroissant = calculer_gini_decroissant_calibration(resultats)
    recommandation_finale = construire_recommandation_finale(resultats)

    comparaison_nb_zinb = None
    metriques_zinb_force = None
    export_comparaison = None
    metriques_comparaison = None
    if avec_zinb:
        comparaison_nb_zinb = evaluer_zinb_contre_nb(resultats)
        metriques_zinb_force = evaluer_zinb_force(resultats)
        try:
            export_comparaison, metriques_comparaison = (
                comparer_tweedie_vs_frequence_severite(resultats)
            )
        except ValueError as erreur:
            print(
                "Comparaison Tweedie vs Fréquence x Sévérité indisponible : "
                f"{erreur}"
            )

    resume_metriques = {
        "surdispersion": surdispersion,
        "metriques_frequence": metriques_frequence,
        "metriques_severite": metriques_severite,
        "bilan_tweedie": bilan_tweedie,
        "metriques_tweedie": metriques_tweedie,
        "gini_decroissant": {
            "gini_decroissant": gini_decroissant["gini_decroissant"]
        },
        "recommandation_finale": recommandation_finale,
        "chemin_donnees": chemin_donnees,
        "dossier_sortie": dossier_sortie,
        "dossier_modeles_joblib": dossier_modeles,
        "mode_avance_zinb": avec_zinb,
    }
    if comparaison_nb_zinb is not None:
        resume_metriques["comparaison_nb_zinb"] = comparaison_nb_zinb
    if metriques_zinb_force is not None:
        resume_metriques["metriques_zinb_force"] = metriques_zinb_force
    if metriques_comparaison is not None:
        resume_metriques["comparaison_tweedie_frequence_severite"] = (
            metriques_comparaison
        )

    sauvegarder_json(resume_metriques, dossier_sortie / "resume_metriques.json")
    sauvegarder_dataframe(
        table_comparaison,
        dossier_sortie / "comparaison_modeles.csv",
    )
    sauvegarder_dataframe(table_vif, dossier_sortie / "table_vif.csv")
    sauvegarder_dataframe(
        validation_segments,
        dossier_sortie / "validation_segments.csv",
    )
    sauvegarder_dataframe(
        gini_decroissant["calibration"],
        dossier_sortie / "calibration_gini_decroissant.csv",
    )
    if export_comparaison is not None:
        sauvegarder_dataframe(
            export_comparaison,
            dossier_sortie / "comparaison_tweedie_vs_frequence_severite.csv",
        )

    print(
        "AIC principaux : "
        f"Poisson={resultats.frequence.poisson.aic:.2f} | "
        f"NB finale={resultats.frequence.binomiale_negative_finale.aic:.2f} | "
        f"Gamma={resultats.severite.gamma_final.aic:.2f} | "
        f"IG={resultats.severite.inverse_gaussienne.aic:.2f} | "
        f"Tweedie={resultats.tweedie.resultat.aic:.2f}"
    )
    print(
        "Tweedie : "
        f"MAE={metriques_tweedie['mae']:.2f} | "
        f"écart portefeuille={bilan_tweedie['ecart']:.2%}"
    )
    print(
        "Modèle final recommandé : "
        f"{recommandation_finale['modele_recommande_production']}"
    )

    afficher_modeles_finaux_terminal(modeles_finaux)

    afficher_titre("4. VISUALISATION")
    if sans_graphiques:
        print("Génération des figures ignorée (--sans-graphiques).")
        return

    figure, _ = tracer_courbe_lorenz(
        resultats.contexte.y_test_tweedie.values,
        resultats.tweedie.predictions_test.values,
    )
    sauvegarder_figure(figure, dossier_sortie / "courbe_lorenz.png")

    figure, _ = tracer_relativites_tweedie(resultats)
    sauvegarder_figure(figure, dossier_sortie / "relativites_tweedie.png")

    figure, _ = tracer_diagnostics_gamma(resultats)
    sauvegarder_figure(figure, dossier_sortie / "diagnostics_gamma.png")

    figure = tracer_qq_inverse_gaussienne(resultats)
    sauvegarder_figure(figure, dossier_sortie / "qq_inverse_gaussienne.png")

    if avec_zinb:
        try:
            figure, _, _ = tracer_double_lift_chart(resultats)
            sauvegarder_figure(figure, dossier_sortie / "double_lift_chart.png")
        except ValueError as erreur:
            print(f"Double lift chart non généré : {erreur}")
    else:
        print("Double lift chart ignoré : disponible uniquement avec --avec-zinb.")

    if avec_eda:
        resume_types = obtenir_resume_types_variables(
            preparer_dataframe_visualisation(resultats.contexte.df)
        )
        sauvegarder_dataframe(
            resume_types,
            dossier_sortie / "resume_types_variables.csv",
        )

        figure = tracer_distributions_qualitatives(resultats.contexte.df)
        sauvegarder_figure(figure, dossier_sortie / "distributions_qualitatives.png")

        figure = tracer_distributions_quantitatives(resultats.contexte.df)
        sauvegarder_figure(figure, dossier_sortie / "distributions_quantitatives.png")

    print("Figures, tableaux et modèles sauvegardés avec succès.")


def main() -> None:
    """Point d'entree CLI."""

    arguments = analyser_arguments()
    executer_workflow(
        dossier_sortie=arguments.dossier_sortie,
        chemin_donnees=arguments.chemin_donnees,
        sans_graphiques=arguments.sans_graphiques,
        avec_eda=arguments.avec_eda,
        avec_zinb=arguments.avec_zinb,
    )


if __name__ == "__main__":
    main()
