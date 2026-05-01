"""
helpers.py — Utilitaires partagés
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras


def predict(model: keras.Model, X: np.ndarray) -> np.ndarray:
    """Prédit et clippe à 0 (pas de prime négative)."""
    return np.clip(model.predict(X, verbose=0).ravel(), a_min=0, a_max=None)


def save_model(model: keras.Model, name: str, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.keras")
    model.save(path)
    print(f"Modèle sauvegardé : {path}")
    return path


def load_model(name: str, out_dir: str) -> keras.Model:
    path = os.path.join(out_dir, f"{name}.keras")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Modèle introuvable : {path}\n"
            "Lance d'abord : python src/main.py train"
        )
    model = keras.models.load_model(path)
    print(f"Modèle chargé : {path}")
    return model


def plot_training_history(history, out_dir: str) -> None:
    h      = history.history
    epochs = range(1, len(h["loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, h["loss"],     label="Train",      linewidth=1.8)
    axes[0].plot(epochs, h["val_loss"], label="Validation", linewidth=1.8, linestyle="--")
    axes[0].set_title("Loss (MSE)"); axes[0].set_xlabel("Epoch")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, h["mae"],     label="Train",      linewidth=1.8)
    axes[1].plot(epochs, h["val_mae"], label="Validation", linewidth=1.8, linestyle="--")
    axes[1].set_title("MAE (€)"); axes[1].set_xlabel("Epoch")
    axes[1].legend(); axes[1].grid(True, alpha=0.3)

    fig.suptitle("Courbes d'entraînement — M2 direct", fontsize=12, fontweight="bold")
    plt.tight_layout()

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "training_curves.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Courbes sauvegardées : {path}")
