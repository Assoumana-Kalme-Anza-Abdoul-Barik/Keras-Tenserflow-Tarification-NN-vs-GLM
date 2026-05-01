"""
model.py — Réseau de neurones pour la tarification directe (M2)
===============================================================
Prédit Premium (€) directement — sortie softplus (garantit > 0).

HYPERPARAMS est exposé pour que main.py puisse les logger dans MLflow
sans dupliquer les valeurs.
"""

from tensorflow import keras
from tensorflow.keras import layers, regularizers

# ── Hyperparamètres centralisés ───────────────────────────────────────────────
# Source unique de vérité — importé par main_nn.py pour MLflow logging.

HYPERPARAMS = {
    "units":   [128, 64, 32],
    "dropout": 0.25,
    "l2":      1e-4,
    "lr":      5e-4,
}


# ── Callbacks ────────────────────────────────────────────────────────────────

def get_callbacks(es_patience: int = 15, lr_patience: int = 7) -> list:
    """
    EarlyStopping  : arrête si val_loss ne progresse plus (patience=15).
    ReduceLROnPlateau : divise le LR par 2 après lr_patience epochs.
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


# ── Bloc dense ────────────────────────────────────────────────────────────────

def _dense_block(units: int, dropout: float, l2: float) -> list:
    """Dense(linear) → BatchNorm → ReLU → Dropout."""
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


# ── Modèle ────────────────────────────────────────────────────────────────────

def build_model(
    input_dim : int,
    units     : list[int] = None,
    dropout   : float     = None,
    l2        : float     = None,
    lr        : float     = None,
) -> keras.Sequential:
    """
    Construit le réseau de tarification directe.

    Les valeurs par défaut sont lues depuis HYPERPARAMS — ce qui garantit
    la cohérence avec ce qui est loggé dans MLflow.

    Sortie softplus : log(1 + e^x) — lisse, strictement positive.
    """
    units   = units   or HYPERPARAMS["units"]
    dropout = dropout or HYPERPARAMS["dropout"]
    l2      = l2      or HYPERPARAMS["l2"]
    lr      = lr      or HYPERPARAMS["lr"]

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
