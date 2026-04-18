import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras


# ============================================================
# Conversion sparse → dense
# ============================================================

def to_dense(X) -> np.ndarray:
    """Convertit une matrice sparse en dense si nécessaire."""
    return X.toarray() if hasattr(X, "toarray") else X


# ============================================================
# Prédiction à l'échelle originale
# ============================================================

def predict_real_scale(model, X_processed, inverse_fn=np.expm1) -> np.ndarray:
    """
    Prédit avec le modèle et repasse à l'échelle originale.

    Parameters
    ----------
    model       : modèle Keras (chargé ou entraîné)
    X_processed : features prétraitées (dense)
    inverse_fn  : inverse de la transformation de la cible
                  (np.expm1 pour log1p, identité sinon)

    Returns
    -------
    np.ndarray — prédictions à l'échelle originale, clippées à 0
    """
    y_log = model.predict(X_processed).ravel()
    return np.clip(inverse_fn(y_log), a_min=0, a_max=None)


# ============================================================
# Sauvegarde & chargement des modèles Keras (.h5)
# ============================================================

MODELS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "models"
)


def save_model(model: keras.Model, name: str, out_dir: str = MODELS_DIR) -> str:
    """
    Sauvegarde un modèle Keras au format .h5.

    Parameters
    ----------
    model   : modèle Keras entraîné
    name    : nom du fichier sans extension (ex. "model_premium")
    out_dir : dossier de destination (défaut : models/)

    Returns
    -------
    Chemin absolu du fichier sauvegardé.
    """
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.keras")
    model.save(path)
    print(f"Modèle sauvegardé : {path}")
    return path


# ============================================================
# Visualisation des courbes d'entraînement
# ============================================================

def plot_training_history(
    history,
    model_name: str,
    out_dir: str = None,
) -> None:
    """
    Trace la loss et la MAE (train vs validation) au fil des epochs
    et sauvegarde le graphique dans out_dir.

    Parameters
    ----------
    history    : objet History retourné par model.fit()
    model_name : nom affiché dans le titre et utilisé pour le nom de fichier
    out_dir    : dossier de sauvegarde du PNG (None = pas de sauvegarde)
    """
    h = history.history
    epochs = range(1, len(h["loss"]) + 1)

    has_mae = "mae" in h

    n_plots = 2 if has_mae else 1
    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 4))
    if n_plots == 1:
        axes = [axes]

    # --- Loss ---
    ax = axes[0]
    ax.plot(epochs, h["loss"],     label="Train",      linewidth=1.8)
    ax.plot(epochs, h["val_loss"], label="Validation", linewidth=1.8, linestyle="--")
    ax.set_title(f"{model_name} — Loss (MSE)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # --- MAE ---
    if has_mae:
        ax = axes[1]
        ax.plot(epochs, h["mae"],     label="Train",      linewidth=1.8)
        ax.plot(epochs, h["val_mae"], label="Validation", linewidth=1.8, linestyle="--")
        ax.set_title(f"{model_name} — MAE")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MAE")
        ax.legend()
        ax.grid(True, alpha=0.3)

    fig.suptitle(model_name, fontsize=13, fontweight="bold")
    plt.tight_layout()

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        safe_name = model_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        path = os.path.join(out_dir, f"training_curves_{safe_name}.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Courbes sauvegardées : {path}")

    plt.close(fig)


def load_model(name: str, out_dir: str = MODELS_DIR) -> keras.Model:
    """
    Charge un modèle Keras depuis un fichier .h5.

    Parameters
    ----------
    name    : nom du fichier sans extension (ex. "model_premium")
    out_dir : dossier source (défaut : models/)

    Returns
    -------
    Modèle Keras chargé, prêt à prédire (pas besoin de ré-entraîner).
    """
    path = os.path.join(out_dir, f"{name}.keras")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Modèle introuvable : {path}\n"
            "Lance d'abord l'étape d'entraînement (step2_train)."
        )
    model = keras.models.load_model(path)
    print(f"Modèle chargé : {path}")
    return model
