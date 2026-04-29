"""Point d'entrée unique pour le pipeline GLM Tweedie.

Commande depuis la racine du projet :
    python -m src.main
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.models.modelisation_glm import (
    CHEMIN_DONNEES_DEFAUT,
    ContexteExperience,
    ResultatsModeleTweedie,
    entrainer_modele_tweedie,
)
from src.preprocessing.preprocess_glm import construire_contexte

RACINE_PROJET = Path(__file__).resolve().parents[1]
DOSSIER_SORTIE_DEFAUT = RACINE_PROJET / "evaluation" / "artifacts" / "glm"


# ============================================================
# Configuration des warnings
# ============================================================

def configurer_warnings() -> None:
    """Filtre les warnings bénins de statsmodels."""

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


# ============================================================
# Sérialisation
# ============================================================

def convertir_vers_builtin(valeur: Any) -> Any:
    """Convertit les objets numpy et Path en types natifs Python pour JSON."""

    if isinstance(valeur, dict):
        return {cle: convertir_vers_builtin(v) for cle, v in valeur.items()}
    if isinstance(valeur, (list, tuple)):
        return [convertir_vers_builtin(v) for v in valeur]
    if isinstance(valeur, Path):
        return str(valeur)
    if isinstance(valeur, (np.floating, np.integer)):
        return valeur.item()
    return valeur


def sauvegarder_json(contenu: dict[str, Any], chemin: Path) -> None:
    """Sauvegarde un dictionnaire au format JSON.

    Parameters
    ----------
    contenu:
        Dictionnaire à sérialiser.
    chemin:
        Chemin de destination du fichier JSON.
    """
    chemin.write_text(
        json.dumps(convertir_vers_builtin(contenu), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


# ============================================================
# Sauvegarde du modèle
# ============================================================

def sauvegarder_modele_tweedie(
    contexte: ContexteExperience,
    tweedie: ResultatsModeleTweedie,
    dossier_sortie: Path,
) -> Path:
    """Sauvegarde le modèle Tweedie et le préprocesseur en joblib.

    Fichiers générés :
    - modele_final_tweedie.joblib
    - preprocesseur.joblib
    - metadonnees_modele_tweedie.json

    Parameters
    ----------
    contexte:
        Contexte d'expérience contenant le préprocesseur fitté.
    tweedie:
        Résultats du modèle Tweedie entraîné.
    dossier_sortie:
        Dossier racine de sortie.

    Returns
    -------
    Path
        Chemin du dossier contenant les fichiers joblib.
    """
    dossier_modeles = dossier_sortie / "modeles_finaux_joblib"
    dossier_modeles.mkdir(parents=True, exist_ok=True)

    chemin_tweedie = dossier_modeles / "modele_final_tweedie.joblib"
    chemin_preprocesseur = dossier_modeles / "preprocesseur.joblib"

    joblib.dump(tweedie.resultat, chemin_tweedie)
    joblib.dump(contexte.preprocesseur, chemin_preprocesseur)

    # --- Chemins relatifs à la racine du projet (portables sur tout serveur) ---
    metadonnees = {
        "modele_production": "Tweedie",
        "chemins": {
            "modele_tweedie": chemin_tweedie.relative_to(RACINE_PROJET).as_posix(),
            "preprocesseur": chemin_preprocesseur.relative_to(RACINE_PROJET).as_posix(),
        },
        "colonnes_modele_tweedie": getattr(
            tweedie.resultat.model, "exog_names", []
        ),
    }
    sauvegarder_json(metadonnees, dossier_modeles / "metadonnees_modele_tweedie.json")
    return dossier_modeles


# ============================================================
# Pipeline principal
# ============================================================

def main() -> None:
    """Exécute le pipeline GLM Tweedie et sauvegarde les joblib."""

    print("Pipeline GLM Tweedie démarré...")
    configurer_warnings()

    contexte = construire_contexte(chemin_donnees=CHEMIN_DONNEES_DEFAUT)
    tweedie = entrainer_modele_tweedie(contexte)
    sauvegarder_modele_tweedie(contexte, tweedie, DOSSIER_SORTIE_DEFAUT)

    print(f"✓ Pipeline terminé. Fichiers dans : {DOSSIER_SORTIE_DEFAUT}")


if __name__ == "__main__":
    main()