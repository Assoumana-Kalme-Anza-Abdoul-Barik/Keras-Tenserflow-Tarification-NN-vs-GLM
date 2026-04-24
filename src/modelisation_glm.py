"""Refactorisation modulaire du workflow GLM du notebook.

Ce module conserve les memes modeles, les memes selections de variables et la
meme logique de split que le notebook, tout en exposant des fonctions
reutilisables et structurees.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from statsmodels.discrete.count_model import ZeroInflatedNegativeBinomialP

CHEMIN_DONNEES_DEFAUT = Path(__file__).resolve().parents[1] / "data" / "processed"

COLONNES_BINAIRES = ["Payment", "Area", "Second_driver", "has_lapsed"]
COLONNES_QUALITATIVES = [
    "Distribution_channel",
    "Type_risk",
    "Type_fuel",
    "Payment",
    "Area",
    "Second_driver",
    "has_lapsed",
]
COLONNES_QUANTITATIVES = [
    "age_driver",
    "vehicle_age",
    "contract_age",
    "licence_seniority",
    "Power",
    "Value_vehicle",
    "Seniority",
    "N_claims_history",
]
VARIABLES_RETENUES = [
    "Type_risk_grouped",
    "Dist_channel_grouped",
    "Type_fuel",
    "Area",
    "Second_driver",
    "age_driver_band",
    "vehicle_age_band",
    "Power_band",
    "licence_seniority_band",
    "contract_age_band",
    "Value_vehicle_capped",
    "N_claims_past_capped",
]
VARIABLES_CATEGORIELLES = [
    "Type_risk_grouped",
    "Dist_channel_grouped",
    "Type_fuel",
    "Area",
    "Second_driver",
    "age_driver_band",
    "vehicle_age_band",
    "Power_band",
    "licence_seniority_band",
    "contract_age_band",
]
VARIABLES_NUMERIQUES = ["Value_vehicle_capped", "N_claims_past_capped"]
COLONNES_A_SUPPRIMER_FREQUENCE = [
    "cat__Power_band_nan",
    "cat__Power_band_Forte_91-120",
    "cat__Power_band_Moyenne_61-90",
    "cat__Power_band_Très_forte_121+",
    "cat__Area_1",
    "num__Value_vehicle_capped",
    "cat__age_driver_band_26-35",
    "cat__age_driver_band_36-50",
    "cat__age_driver_band_51-65",
]
COLONNES_INFLATION = [
    "const",
    "cat__contract_age_band_Nouveau_0-1",
    "cat__contract_age_band_Tres_fidele_6+",
    "cat__licence_seniority_band_Expert_11+",
    "cat__age_driver_band_65+",
]
VARIABLES_SEVERITE = [
    "cat__vehicle_age_band_13_ans_et_plus",
    "cat__vehicle_age_band_4-7_ans",
    "cat__vehicle_age_band_8-12_ans",
    "cat__Power_band_Forte_91-120",
    "cat__Power_band_Moyenne_61-90",
    "cat__Power_band_Très_forte_121+",
    "num__Value_vehicle_capped",
    "num__N_claims_past_capped",
]
VARIABLES_SEVERITE_FINALES = [
    "cat__vehicle_age_band_13_ans_et_plus",
    "cat__vehicle_age_band_4-7_ans",
    "cat__vehicle_age_band_8-12_ans",
    "cat__Power_band_Forte_91-120",
    "cat__Power_band_Moyenne_61-90",
    "cat__Power_band_Très_forte_121+",
    "num__N_claims_past_capped",
]


@dataclass
class DonneesReferenceNotebook:
    """Donnees chargees depuis `data/processed`."""

    df: pd.DataFrame
    x_train_frequence: pd.DataFrame
    x_test_frequence: pd.DataFrame
    y_train_frequence: pd.Series
    y_test_frequence: pd.Series
    exposition_train_frequence: pd.Series
    exposition_test_frequence: pd.Series
    x_train_severite: pd.DataFrame
    x_test_severite: pd.DataFrame
    y_train_severite: pd.Series
    y_test_severite: pd.Series


@dataclass
class ContexteExperience:
    """Contexte complet reconstruit a partir du notebook."""

    chemin_donnees: Path
    donnees_reference: DonneesReferenceNotebook
    df: pd.DataFrame
    preprocesseur: ColumnTransformer
    variables_retenues: list[str]
    variables_categorielles: list[str]
    variables_numeriques: list[str]
    colonnes_a_supprimer_frequence: list[str]
    variables_severite: list[str]
    variables_severite_finales: list[str]
    colonnes_inflation: list[str]
    x_final_df: pd.DataFrame
    x_train_frequence: pd.DataFrame
    x_test_frequence: pd.DataFrame
    y_train_frequence: pd.Series
    y_test_frequence: pd.Series
    exposition_train_frequence: pd.Series
    exposition_test_frequence: pd.Series
    x_train_severite: pd.DataFrame
    x_test_severite: pd.DataFrame
    y_train_severite: pd.Series
    y_test_severite: pd.Series
    x_global_epure: pd.DataFrame
    x_train_tweedie: pd.DataFrame
    x_test_tweedie: pd.DataFrame
    y_train_tweedie: pd.Series
    y_test_tweedie: pd.Series


@dataclass
class ResultatsModeleFrequence:
    """Resultats complets de la partie frequence."""

    poisson: Any
    binomiale_negative: Any
    binomiale_negative_base: Any
    zinb: Any | None
    binomiale_negative_finale: Any
    zinb_epure: Any | None
    zinb_force: Any | None
    resultat_final: Any
    x_train_sm: pd.DataFrame
    x_train_epure: pd.DataFrame
    x_train_inflation: pd.DataFrame
    offset_train: pd.Series
    mode_zinb_actif: bool


@dataclass
class ResultatsModeleSeverite:
    """Resultats complets de la partie severite."""

    gamma_epure: Any
    gamma_final: Any
    inverse_gaussienne: Any
    x_train_epure: pd.DataFrame
    x_train_final: pd.DataFrame
    variables_selectionnees: list[str]
    variables_finales: list[str]


@dataclass
class ResultatsModeleTweedie:
    """Resultats du modele Tweedie."""

    resultat: Any
    x_train_sm: pd.DataFrame
    x_test_sm: pd.DataFrame
    predictions_test: pd.Series


@dataclass
class ResultatsModelisation:
    """Conteneur global du pipeline de modelisation."""

    contexte: ContexteExperience
    frequence: ResultatsModeleFrequence
    severite: ResultatsModeleSeverite
    tweedie: ResultatsModeleTweedie


def _charger_serie(chemin: Path) -> pd.Series:
    """Charge un parquet et retourne une serie."""

    return pd.read_parquet(chemin).squeeze()


def charger_donnees_reference_notebook(
    chemin_donnees: str | Path = CHEMIN_DONNEES_DEFAUT,
) -> DonneesReferenceNotebook:
    """Charge les fichiers pretraites utilises dans le notebook."""

    base = Path(chemin_donnees)
    return DonneesReferenceNotebook(
        df=pd.read_parquet(base / "df_clean.parquet"),
        x_train_frequence=pd.read_parquet(base / "X_train_frequency.parquet"),
        x_test_frequence=pd.read_parquet(base / "X_test_frequency.parquet"),
        y_train_frequence=_charger_serie(base / "y_train_frequency.parquet"),
        y_test_frequence=_charger_serie(base / "y_test_frequency.parquet"),
        exposition_train_frequence=_charger_serie(
            base / "exposure_train_frequency.parquet"
        ),
        exposition_test_frequence=_charger_serie(
            base / "exposure_test_frequency.parquet"
        ),
        x_train_severite=pd.read_parquet(base / "X_train_severity.parquet"),
        x_test_severite=pd.read_parquet(base / "X_test_severity.parquet"),
        y_train_severite=_charger_serie(base / "y_train_severity.parquet"),
        y_test_severite=_charger_serie(base / "y_test_severity.parquet"),
    )


def preparer_dataframe_visualisation(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare le DataFrame de visualisation comme dans le notebook."""

    df_prepare = df.copy()
    for colonne in COLONNES_BINAIRES:
        df_prepare[colonne] = df_prepare[colonne].astype(str)
    return df_prepare


def appliquer_engineering_variables_notebook(df: pd.DataFrame) -> pd.DataFrame:
    """Applique les transformations de variables du notebook a l'identique."""

    df_prepare = df.copy()

    df_prepare["Type_risk_grouped"] = df_prepare["Type_risk"].replace({"4": "2"})
    mode_dist = df_prepare["Distribution_channel"].mode()[0]
    df_prepare["Dist_channel_grouped"] = df_prepare["Distribution_channel"].replace(
        {"unknown": mode_dist}
    )

    for colonne in ["Power", "Value_vehicle", "contract_age"]:
        valeur_plafond = df_prepare[colonne].quantile(0.99)
        df_prepare[f"{colonne}_capped"] = df_prepare[colonne].clip(
            upper=valeur_plafond
        )

    df_prepare["N_claims_past"] = (
        df_prepare["N_claims_history"] - df_prepare["N_claims_year"]
    ).clip(lower=0)
    plafond_historique = df_prepare["N_claims_past"].quantile(0.99)
    df_prepare["N_claims_past_capped"] = df_prepare["N_claims_past"].clip(
        upper=plafond_historique
    )

    bornes_age = [17, 25, 35, 50, 65, 100]
    libelles_age = ["18-25", "26-35", "36-50", "51-65", "65+"]
    df_prepare["age_driver_band"] = pd.cut(
        df_prepare["age_driver"],
        bins=bornes_age,
        labels=libelles_age,
    )

    bornes_age_vehicule = [-1, 3, 7, 12, 50]
    libelles_age_vehicule = ["0-3_ans", "4-7_ans", "8-12_ans", "13_ans_et_plus"]
    df_prepare["vehicle_age_band"] = pd.cut(
        df_prepare["vehicle_age"],
        bins=bornes_age_vehicule,
        labels=libelles_age_vehicule,
    )

    bornes_puissance = [0, 60, 90, 120, df_prepare["Power_capped"].max()]
    libelles_puissance = [
        "Faible_0-60",
        "Moyenne_61-90",
        "Forte_91-120",
        "Très_forte_121+",
    ]
    df_prepare["Power_band"] = pd.cut(
        df_prepare["Power_capped"],
        bins=bornes_puissance,
        labels=libelles_puissance,
    )

    bornes_permis = [-1, 2, 5, 10, 100]
    libelles_permis = [
        "Jeune_permis_0-2",
        "Intermediaire_3-5",
        "Confirme_6-10",
        "Expert_11+",
    ]
    df_prepare["licence_seniority_band"] = pd.cut(
        df_prepare["licence_seniority"],
        bins=bornes_permis,
        labels=libelles_permis,
    )

    bornes_contrat = [-1, 1, 3, 5, df_prepare["contract_age_capped"].max()]
    libelles_contrat = [
        "Nouveau_0-1",
        "Recent_2-3",
        "Fidele_4-5",
        "Tres_fidele_6+",
    ]
    df_prepare["contract_age_band"] = pd.cut(
        df_prepare["contract_age_capped"],
        bins=bornes_contrat,
        labels=libelles_contrat,
    )
    df_prepare["pure_premium"] = (
        df_prepare["Cost_claims_year"] / df_prepare["exposure"]
    )
    return df_prepare


def construire_matrice_design_notebook(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, ColumnTransformer]:
    """Construit la matrice encodee du notebook."""

    x_final = df[VARIABLES_RETENUES].copy()
    preprocesseur = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(drop="first", sparse_output=False),
                VARIABLES_CATEGORIELLES,
            ),
            ("num", "passthrough", VARIABLES_NUMERIQUES),
        ]
    )
    x_encode = preprocesseur.fit_transform(x_final)
    noms_colonnes = preprocesseur.get_feature_names_out()
    x_final_df = pd.DataFrame(x_encode, columns=noms_colonnes, index=df.index)
    return x_final_df, preprocesseur


def construire_contexte_experience(
    chemin_donnees: str | Path = CHEMIN_DONNEES_DEFAUT,
) -> ContexteExperience:
    """Reconstruit le contexte complet de travail du notebook."""

    donnees_reference = charger_donnees_reference_notebook(chemin_donnees)
    df = appliquer_engineering_variables_notebook(donnees_reference.df)
    x_final_df, preprocesseur = construire_matrice_design_notebook(df)

    x_train_frequence, x_test_frequence, y_train_frequence, y_test_frequence = (
        train_test_split(
            x_final_df,
            df["N_claims_year"],
            test_size=0.2,
            random_state=42,
        )
    )
    exposition_train_frequence = df.loc[x_train_frequence.index, "exposure"]
    exposition_test_frequence = df.loc[x_test_frequence.index, "exposure"]

    masque_sinistres = df["N_claims_year"] > 0
    x_final_sinistres = x_final_df.loc[masque_sinistres]
    y_severite = (
        df.loc[masque_sinistres, "Cost_claims_year"]
        / df.loc[masque_sinistres, "N_claims_year"]
    )
    x_train_severite, x_test_severite, y_train_severite, y_test_severite = (
        train_test_split(
            x_final_sinistres,
            y_severite,
            test_size=0.2,
            random_state=42,
        )
    )

    x_global_epure = x_final_df.drop(
        columns=COLONNES_A_SUPPRIMER_FREQUENCE,
        errors="ignore",
    )
    x_train_tweedie, x_test_tweedie, y_train_tweedie, y_test_tweedie = (
        train_test_split(
            x_global_epure,
            df["pure_premium"],
            test_size=0.2,
            random_state=42,
        )
    )

    return ContexteExperience(
        chemin_donnees=Path(chemin_donnees),
        donnees_reference=donnees_reference,
        df=df,
        preprocesseur=preprocesseur,
        variables_retenues=VARIABLES_RETENUES.copy(),
        variables_categorielles=VARIABLES_CATEGORIELLES.copy(),
        variables_numeriques=VARIABLES_NUMERIQUES.copy(),
        colonnes_a_supprimer_frequence=COLONNES_A_SUPPRIMER_FREQUENCE.copy(),
        variables_severite=VARIABLES_SEVERITE.copy(),
        variables_severite_finales=VARIABLES_SEVERITE_FINALES.copy(),
        colonnes_inflation=COLONNES_INFLATION.copy(),
        x_final_df=x_final_df,
        x_train_frequence=x_train_frequence,
        x_test_frequence=x_test_frequence,
        y_train_frequence=y_train_frequence,
        y_test_frequence=y_test_frequence,
        exposition_train_frequence=exposition_train_frequence,
        exposition_test_frequence=exposition_test_frequence,
        x_train_severite=x_train_severite,
        x_test_severite=x_test_severite,
        y_train_severite=y_train_severite,
        y_test_severite=y_test_severite,
        x_global_epure=x_global_epure,
        x_train_tweedie=x_train_tweedie,
        x_test_tweedie=x_test_tweedie,
        y_train_tweedie=y_train_tweedie,
        y_test_tweedie=y_test_tweedie,
    )


def entrainer_modeles_frequence(
    contexte: ContexteExperience,
    avec_zinb: bool = False,
) -> ResultatsModeleFrequence:
    """Entraine les modeles de frequence du notebook."""

    x_train_sm = sm.add_constant(contexte.x_train_frequence)
    offset_train = np.log(contexte.exposition_train_frequence)

    poisson = sm.GLM(
        endog=contexte.y_train_frequence,
        exog=x_train_sm,
        family=sm.families.Poisson(),
        offset=offset_train,
    ).fit()

    binomiale_negative = sm.GLM(
        endog=contexte.y_train_frequence,
        exog=x_train_sm,
        family=sm.families.NegativeBinomial(alpha=1.0),
        offset=offset_train,
    ).fit()

    x_train_epure = x_train_sm.drop(
        columns=contexte.colonnes_a_supprimer_frequence,
        errors="ignore",
    )

    binomiale_negative_finale = sm.GLM(
        endog=contexte.y_train_frequence,
        exog=x_train_epure,
        family=sm.families.NegativeBinomial(alpha=1.0),
        offset=offset_train,
    ).fit()

    resultat_final = binomiale_negative_finale
    zinb = None
    zinb_epure = None
    colonnes_inflation = [
        colonne
        for colonne in contexte.colonnes_inflation
        if colonne in x_train_epure.columns
    ]
    x_train_inflation = x_train_epure[colonnes_inflation]

    zinb_force = None
    if avec_zinb:
        zinb = ZeroInflatedNegativeBinomialP(
            endog=contexte.y_train_frequence,
            exog=x_train_sm,
            exog_infl=x_train_sm,
            exposure=contexte.exposition_train_frequence,
            inflation="logit",
        ).fit(method="nm", maxiter=500)

        try:
            zinb_epure = ZeroInflatedNegativeBinomialP(
                contexte.y_train_frequence,
                x_train_epure,
                exog_infl=x_train_epure,
                exposure=contexte.exposition_train_frequence,
                inflation="logit",
            ).fit(method="nm", maxiter=500)
            if zinb_epure.aic < binomiale_negative_finale.aic:
                resultat_final = zinb_epure
        except Exception:
            zinb_epure = None

        try:
            zinb_force = ZeroInflatedNegativeBinomialP(
                contexte.y_train_frequence,
                x_train_epure,
                exog_infl=x_train_inflation,
                exposure=contexte.exposition_train_frequence,
                inflation="logit",
            ).fit(method="bfgs", maxiter=2000, disp=False)
        except Exception:
            zinb_force = None

    binomiale_negative_base = sm.GLM(
        endog=contexte.y_train_frequence,
        exog=x_train_sm,
        family=sm.families.NegativeBinomial(alpha=1.0),
        offset=offset_train,
    ).fit()

    return ResultatsModeleFrequence(
        poisson=poisson,
        binomiale_negative=binomiale_negative,
        binomiale_negative_base=binomiale_negative_base,
        zinb=zinb,
        binomiale_negative_finale=binomiale_negative_finale,
        zinb_epure=zinb_epure,
        zinb_force=zinb_force,
        resultat_final=resultat_final,
        x_train_sm=x_train_sm,
        x_train_epure=x_train_epure,
        x_train_inflation=x_train_inflation,
        offset_train=offset_train,
        mode_zinb_actif=avec_zinb,
    )


def entrainer_modeles_severite(
    contexte: ContexteExperience,
) -> ResultatsModeleSeverite:
    """Entraine les modeles de severite du notebook."""

    variables_selectionnees = [
        colonne
        for colonne in contexte.variables_severite
        if colonne in contexte.x_train_severite.columns
    ]
    x_train_epure = sm.add_constant(
        contexte.x_train_severite[variables_selectionnees].copy()
    )
    gamma_epure = sm.GLM(
        endog=contexte.y_train_severite,
        exog=x_train_epure,
        family=sm.families.Gamma(link=sm.families.links.log()),
    ).fit()

    variables_finales = [
        colonne
        for colonne in contexte.variables_severite_finales
        if colonne in contexte.x_train_severite.columns
    ]
    x_train_final = sm.add_constant(contexte.x_train_severite[variables_finales])
    gamma_final = sm.GLM(
        endog=contexte.y_train_severite,
        exog=x_train_final,
        family=sm.families.Gamma(link=sm.families.links.Log()),
    ).fit()

    inverse_gaussienne = sm.GLM(
        endog=contexte.y_train_severite,
        exog=x_train_final,
        family=sm.families.InverseGaussian(link=sm.families.links.Log()),
    ).fit()

    return ResultatsModeleSeverite(
        gamma_epure=gamma_epure,
        gamma_final=gamma_final,
        inverse_gaussienne=inverse_gaussienne,
        x_train_epure=x_train_epure,
        x_train_final=x_train_final,
        variables_selectionnees=variables_selectionnees,
        variables_finales=variables_finales,
    )


def entrainer_modele_tweedie(
    contexte: ContexteExperience,
) -> ResultatsModeleTweedie:
    """Entraine le modele Tweedie du notebook."""

    x_train_sm = sm.add_constant(contexte.x_train_tweedie)
    resultat = sm.GLM(
        endog=contexte.y_train_tweedie,
        exog=x_train_sm,
        family=sm.families.Tweedie(
            var_power=1.5,
            link=sm.families.links.log(),
        ),
    ).fit()

    x_test_sm = sm.add_constant(contexte.x_test_tweedie)
    predictions_test = pd.Series(
        resultat.predict(x_test_sm),
        index=contexte.x_test_tweedie.index,
        name="prime_pure_predite",
    )

    return ResultatsModeleTweedie(
        resultat=resultat,
        x_train_sm=x_train_sm,
        x_test_sm=x_test_sm,
        predictions_test=predictions_test,
    )


def executer_pipeline_modelisation(
    chemin_donnees: str | Path = CHEMIN_DONNEES_DEFAUT,
    avec_zinb: bool = False,
) -> ResultatsModelisation:
    """Execute le pipeline complet de modelisation."""

    contexte = construire_contexte_experience(chemin_donnees=chemin_donnees)
    frequence = entrainer_modeles_frequence(
        contexte,
        avec_zinb=avec_zinb,
    )
    severite = entrainer_modeles_severite(contexte)
    tweedie = entrainer_modele_tweedie(contexte)
    return ResultatsModelisation(
        contexte=contexte,
        frequence=frequence,
        severite=severite,
        tweedie=tweedie,
    )


__all__ = [
    "CHEMIN_DONNEES_DEFAUT",
    "COLONNES_A_SUPPRIMER_FREQUENCE",
    "COLONNES_BINAIRES",
    "COLONNES_INFLATION",
    "COLONNES_QUALITATIVES",
    "COLONNES_QUANTITATIVES",
    "ContexteExperience",
    "DonneesReferenceNotebook",
    "ResultatsModelisation",
    "ResultatsModeleFrequence",
    "ResultatsModeleSeverite",
    "ResultatsModeleTweedie",
    "VARIABLES_CATEGORIELLES",
    "VARIABLES_NUMERIQUES",
    "VARIABLES_RETENUES",
    "VARIABLES_SEVERITE",
    "VARIABLES_SEVERITE_FINALES",
    "appliquer_engineering_variables_notebook",
    "charger_donnees_reference_notebook",
    "construire_contexte_experience",
    "construire_matrice_design_notebook",
    "entrainer_modele_tweedie",
    "entrainer_modeles_frequence",
    "entrainer_modeles_severite",
    "executer_pipeline_modelisation",
    "preparer_dataframe_visualisation",
]
