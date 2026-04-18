from tensorflow import keras
from tensorflow.keras import layers


# ============================================================
# Callbacks partagés
# ============================================================

def get_callbacks() -> list:
    """
    Retourne EarlyStopping + ReduceLROnPlateau.
    # todo : attention au choix de la patience qui peut basculer
    #         entre underfitting et overfitting
    """
    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=15,          # todo : à ajuster
        restore_best_weights=True,
    )

    reduce_lr = keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=5,
        min_lr=1e-6,
    )

    return [early_stopping, reduce_lr]


# ============================================================
# Bloc dense partagé
# ============================================================

def _dense_block(units: int, dropout: float = 0.2):
    """Retourne la liste de couches : Dense → BatchNorm → Dropout."""
    return [
        layers.Dense(units, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(dropout),
    ]

# ============================================================
# Modèle 1 — Prime directe (prédit log(Premium))
# ============================================================

def build_premium_model(input_dim: int) -> keras.Sequential:
    """
    Réseau pour prédire log(Premium) en régression directe.

    Architecture : 128 → 64 → 32 → 16 → 1 (linear)
    # todo : vérifier si des valeurs négatives apparaissent à la sortie
    """
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        *_dense_block(128),
        *_dense_block(64),   # todo : à voir si on change la fonction d'activation
        layers.Dense(32, activation="relu"),
        layers.Dense(16, activation="relu"),
        layers.Dense(1, activation="linear"),
    ])

    model.compile(
        # optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        optimizer=keras.optimizers.Adam(learning_rate=5e-4),
        loss="mse",
        metrics=[
            keras.metrics.MeanAbsoluteError(name="mae"),
            keras.metrics.RootMeanSquaredError(name="rmse"),
        ],
    )

    return model


# ============================================================
# Modèle 2 — Prime directe sans log (prédit Premium brut)
# ============================================================

def build_premium_direct_model(input_dim: int) -> keras.Sequential:
    """
    Réseau pour prédire Premium directement, sans transformation log.

    Sortie softplus pour garantir des prédictions strictement positives.
    Architecture : 128 → 64 → 32 → 16 → 1 (softplus)
    """
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        *_dense_block(128),
        *_dense_block(64),
        layers.Dense(32, activation="relu"),
        layers.Dense(16, activation="relu"),
        layers.Dense(1, activation="softplus"),
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=5e-4),
        loss="mse",
        metrics=[
            keras.metrics.MeanAbsoluteError(name="mae"),
            keras.metrics.RootMeanSquaredError(name="rmse"),
        ],
    )

    return model
