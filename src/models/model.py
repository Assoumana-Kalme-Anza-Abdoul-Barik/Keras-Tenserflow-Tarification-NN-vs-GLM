"""
model.py — Architectures de réseaux de neurones (version épurée)
=================================================================

Corrections vs version précédente
----------------------------------
- Ordre correct des couches : Dense(linear) → BatchNorm → ReLU → Dropout.
  (L'ancienne version appliquait ReLU AVANT BatchNorm dans _dense_block.)
- Toutes les couches cachées passent par _dense_block → architecture cohérente.
- Kernel initializer He Normal explicite (optimal pour ReLU).
- Régularisation L2 ajoutée sur les Dense (absente avant).
- get_callbacks() : patience EarlyStopping / ReduceLR documentées et justifiées.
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
            activation="linear",                    # activation reportée après BN
            kernel_initializer="he_normal",
            kernel_regularizer=regularizers.l2(l2),
        ),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.Dropout(dropout),
    ]


# ── Modèle 1 — Prime avec log1p ───────────────────────────────────────────────

def build_premium_model(
    input_dim : int,
    units     : list[int] = [128, 64, 32],
    dropout   : float     = 0.25,
    l2        : float     = 1e-4,
    lr        : float     = 5e-4,
) -> keras.Sequential:
    """
    Prédit log1p(Premium) → sortie linéaire (pas de contrainte de positivité).
    Les prédictions négatives sont gérées par np.clip dans predict_real_scale().

    Toutes les couches cachées passent par _dense_block pour uniformité.
    """
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        *[layer for u in units for layer in _dense_block(u, dropout, l2)],
        layers.Dense(1, activation="linear"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr, amsgrad=True),
        loss="mse",
        metrics=["mae"],
    )
    return model


# ── Modèle 2 — Prime directe (sans log) ──────────────────────────────────────

def build_premium_direct_model(
    input_dim : int,
    units     : list[int] = [128, 64, 32],
    dropout   : float     = 0.25,
    l2        : float     = 1e-4,
    lr        : float     = 5e-4,
) -> keras.Sequential:
    """
    Prédit Premium brut → sortie softplus pour garantir des valeurs > 0.
    softplus(x) = log(1 + e^x) : smooth, strictement positive, dérivable partout.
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
