"""
model.py — Réseau de neurones pour la tarification directe
===============================================================
Prédit Premium (€) directement — sortie softplus (garantit > 0).
"""

from tensorflow import keras
from tensorflow.keras import layers, regularizers


# ── Callbacks ────────────────────────────────────────────────────────────────

def get_callbacks(es_patience: int = 15, lr_patience: int = 7) -> list:
    """
    EarlyStopping  : arrête l'entraînement si val_loss ne progresse pas
                     pendant es_patience epochs ; restaure les meilleurs poids.
                     Patience 15 = tolérance raisonnable face aux plateaux,
                     sans laisser l'overfitting s'installer trop longtemps.

    ReduceLROnPlateau : divise le LR par 2 après lr_patience epochs sans
                        amélioration. Permet un affinement fin en fin d'entraînement.
                        lr_patience < es_patience pour déclencher plusieurs
                        réductions avant le stop.
    """
    return [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=es_patience,
            restore_best_weights=True,
            min_delta=1e-5,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=lr_patience,
            min_lr=1e-6,
            verbose=1,
        ),
    ]


# ── Bloc dense partagé ────────────────────────────────────────────────────────

def _dense_block(units: int, dropout: float = 0.25, l2: float = 1e-4) -> list:
    """
    Ordre correct : Dense(linear) → BatchNorm → ReLU → Dropout.

    Justification
    -------------
    BatchNorm avant l'activation normalise les pré-activations,
    ce qui stabilise le gradient et accélère la convergence.
    He Normal : variance d'initialisation = 2/fan_in, optimal pour ReLU.
    L2 sur le kernel : régularisation par pénalisation des grands poids.
    """
    return [
        layers.Dense(
            units,
            activation="linear",                 
            kernel_initializer="he_normal",
            kernel_regularizer=regularizers.l2(l2),
        ),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.Dropout(dropout),
    ]


def build_model(
    input_dim : int,
    units     : list[int] = [128, 64, 32],
    dropout   : float     = 0.25,
    l2        : float     = 1e-4,
    lr        : float     = 5e-4,
) -> keras.Sequential:
    """
    Réseau pour prédire Premium (€) directement.

    Sortie softplus : log(1 + e^x) — lisse, strictement positive.
    MSE sur l'échelle brute → pénalise les erreurs absolues en euros.
    """
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        *[layer for u in units for layer in _dense_block(u, dropout, l2)],
        layers.Dense(1, activation="softplus"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr, amsgrad=True),
        loss="mse",
        metrics=["mae"],
    )
    return model
