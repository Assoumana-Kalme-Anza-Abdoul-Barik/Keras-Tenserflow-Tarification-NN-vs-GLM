"""
main_glm.py — Pipeline GLM Tweedie
====================================

Appelé par src/main.py via : python src/main.py glm

Reproduit exactement la logique de l'ancien main.py GLM
(branche final/glm-tweedie), sans modification.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.models.model_glm import (
    CHEMIN_DONNEES_DEFAUT,
    ContexteExperience,
    ResultatsModeleTweedie,
    entrainer_modele_tweedie,
)
from src.preprocessing.preprocess_glm import construire_contexte

RACINE_PROJET         = Path(__file__).resolve().parents[1]
DOSSIER_SORTIE_DEFAUT = RACINE_PROJET / "evaluation" / "artifacts" / "glm"


# ── Warnings ─────────────────────────────────────────────────────────────────

def _configurer_warnings() -> None:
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
    warnings.filterwarnings(
        "ignore",
        category=RuntimeWarning,
        module=r"statsmodels\..*",
    )


# ── Sérialisation ─────────────────────────────────────────────────────────────

def _convertir_vers_builtin(valeur: Any) -> Any:
    if isinstance(valeur, dict):
        return {k: _convertir_vers_builtin(v) for k, v in valeur.items()}
    if isinstance(valeur, (list, tuple)):
        return [_convertir_vers_builtin(v) for v in valeur]
    if isinstance(valeur, Path):
        return str(valeur)
    if isinstance(valeur, (np.floating, np.integer)):
        return valeur.item()
    return valeur


def _sauvegarder_json(contenu: dict[str, Any], chemin: Path) -> None:
    chemin.write_text(
        json.dumps(_convertir_vers_builtin(contenu), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


# ── Sauvegarde modèle ─────────────────────────────────────────────────────────

def _sauvegarder_modele(
    contexte      : ContexteExperience,
    tweedie       : ResultatsModeleTweedie,
    dossier_sortie: Path,
) -> Path:
    """Sauvegarde le modèle Tweedie + preprocesseur en joblib."""
    dossier_modeles = dossier_sortie / "modeles_finaux_joblib"
    dossier_modeles.mkdir(parents=True, exist_ok=True)

    chemin_tweedie      = dossier_modeles / "modele_final_tweedie.joblib"
    chemin_preprocesseur = dossier_modeles / "preprocesseur.joblib"

    joblib.dump(tweedie.resultat,      chemin_tweedie)
    joblib.dump(contexte.preprocesseur, chemin_preprocesseur)

    metadonnees = {
        "modele_production": "Tweedie",
        "chemins": {
            "modele_tweedie": chemin_tweedie.relative_to(RACINE_PROJET).as_posix(),
            "preprocesseur":  chemin_preprocesseur.relative_to(RACINE_PROJET).as_posix(),
        },
        "colonnes_modele_tweedie": getattr(
            tweedie.resultat.model, "exog_names", []
        ),
    }
    _sauvegarder_json(metadonnees, dossier_modeles / "metadonnees_modele_tweedie.json")
    return dossier_modeles


# ── Pipeline principal ────────────────────────────────────────────────────────

def main() -> None:
    print("\n" + "="*50)
    print("  [GLM] PIPELINE TWEEDIE")
    print("="*50)
    _configurer_warnings()

    contexte = construire_contexte(chemin_donnees=CHEMIN_DONNEES_DEFAUT)
    tweedie  = entrainer_modele_tweedie(contexte)
    dossier  = _sauvegarder_modele(contexte, tweedie, DOSSIER_SORTIE_DEFAUT)

    print(f"\n✓ Pipeline GLM terminé. Fichiers dans : {dossier}")
