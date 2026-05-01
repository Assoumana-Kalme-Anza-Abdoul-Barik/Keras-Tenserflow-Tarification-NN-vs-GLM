"""
helpers.py — Utilitaires partagés (version épurée)
===================================================

Corrections vs version précédente
----------------------------------
- Suppression de MODELS_DIR calculé par __file__ (fragile selon l'arborescence).
  Le dossier est maintenant passé explicitement à chaque appel.
- load_model / save_model : format .keras uniquement (dépréciation de .h5 en TF 2.12+).
- plot_training_history : gestion robuste des métriques absentes.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras


# ── Prédiction à l'échelle originale ─────────────────────────────────────────

def predict_real_scale(
    model      : keras.Model,
    X_processed: np.ndarray,
    inverse_fn         = np.expm1,
) -> np.ndarray:
    """
    Prédit et repasse à l'échelle originale via inverse_fn.

    Parameters
    ----------
    model       : modèle Keras entraîné
    X_processed : features prétraitées (array dense)
    inverse_fn  : inverse de la transformation cible.
                  np.expm1 si log1p a été appliqué,
                  lambda x: x  pour une prédiction directe.

    Returns
    -------
    np.ndarray — prédictions clippées à 0 (pas de prime négative).
    """
    y_pred = model.predict(X_processed, verbose=0).ravel()
    return np.clip(inverse_fn(y_pred), a_min=0, a_max=None)


# ── Sauvegarde & chargement ───────────────────────────────────────────────────

def save_model(model: keras.Model, name: str, out_dir: str) -> str:
    """Sauvegarde un modèle Keras au format .keras dans out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.keras")
    model.save(path)
    print(f"Modèle sauvegardé : {path}")
    return path


def load_model(name: str, out_dir: str) -> keras.Model:
    """Charge un modèle Keras depuis out_dir/{name}.keras."""
    path = os.path.join(out_dir, f"{name}.keras")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Modèle introuvable : {path}\n"
            "Vérifie que l'étape d'entraînement (train) a bien été lancée."
        )
    model = keras.models.load_model(path)
    print(f"Modèle chargé : {path}")
    return model


# ── Visualisation des courbes d'entraînement ─────────────────────────────────

def plot_training_history(
    history,
    model_name: str,
    out_dir   : str | None = None,
) -> None:
    """
    Trace Loss et MAE (train vs validation) sur le même graphique.
    Sauvegarde le PNG dans out_dir si fourni.
    """
    h      = history.history
    epochs = range(1, len(h["loss"]) + 1)
    has_mae = "mae" in h

    n_plots = 2 if has_mae else 1
    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 4))
    if n_plots == 1:
        axes = [axes]

    # Loss
    ax = axes[0]
    ax.plot(epochs, h["loss"],     label="Train",      linewidth=1.8)
    ax.plot(epochs, h["val_loss"], label="Validation", linewidth=1.8, linestyle="--")
    ax.set_title(f"{model_name} — Loss (MSE)")
    ax.set_xlabel("Epoch"); ax.set_ylabel("MSE")
    ax.legend(); ax.grid(True, alpha=0.3)

    # MAE
    if has_mae:
        ax = axes[1]
        ax.plot(epochs, h["mae"],     label="Train",      linewidth=1.8)
        ax.plot(epochs, h["val_mae"], label="Validation", linewidth=1.8, linestyle="--")
        ax.set_title(f"{model_name} — MAE")
        ax.set_xlabel("Epoch"); ax.set_ylabel("MAE")
        ax.legend(); ax.grid(True, alpha=0.3)

    fig.suptitle(model_name, fontsize=13, fontweight="bold")
    plt.tight_layout()

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        safe = model_name.lower().replace(" ", "_").replace("(","").replace(")","")
        path = os.path.join(out_dir, f"training_curves_{safe}.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Courbes sauvegardées : {path}")

    # plt.close(fig)
    # 🔥 IMPORTANT : afficher dans notebook
    plt.show()
