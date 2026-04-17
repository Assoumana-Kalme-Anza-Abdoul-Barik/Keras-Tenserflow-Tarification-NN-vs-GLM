import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import tensorflow
from tensorflow import keras
from tensorflow.keras import layers

# ============================================================
# 1. Charger les données
# ============================================================
df = pd.read_csv("insurance.csv", sep=";", na_values=["", "NA"], low_memory=False)

# ============================================================
# 2. Nettoyage de base
# ============================================================
# certaines valeurs bizarres apparaissent dans Distribution_channel
df["Distribution_channel"] = df["Distribution_channel"].astype(str).replace({
    "00/01/1900": "unknown"
})

# ============================================================
# 3. Conversion des dates
# ============================================================
date_cols = [
    "Date_start_contract",
    "Date_last_renewal",
    "Date_next_renewal",
    "Date_birth",
    "Date_driving_licence",
    "Date_lapse"
]

for col in date_cols:
    df[col] = pd.to_datetime(df[col], format="%d/%m/%Y", errors="coerce")

# ============================================================
# 4. Création de variables métier
# ============================================================
# référence temporelle : date du dernier renouvellement
ref_date = df["Date_last_renewal"]

df["age_driver"] = (ref_date - df["Date_birth"]).dt.days / 365.25
df["licence_seniority"] = (ref_date - df["Date_driving_licence"]).dt.days / 365.25
df["contract_age"] = (ref_date - df["Date_start_contract"]).dt.days / 365.25
df["vehicle_age"] = ref_date.dt.year - df["Year_matriculation"]

# variable indiquant si le contrat a déjà connu une résiliation
df["has_lapsed"] = df["Date_lapse"].notna().astype(int)

# ============================================================
# 5. Choix de la cible et des variables explicatives
# ============================================================
target = "Premium"

# Variables à exclure :
# - target
# - ID = identifiant
# - dates brutes
# - variables potentiellement fuyantes pour une tarification ex ante
drop_cols = [
    "Premium",
    "ID",
    "Date_start_contract",
    "Date_last_renewal",
    "Date_next_renewal",
    "Date_birth",
    "Date_driving_licence",
    "Date_lapse",
    "Cost_claims_year",   # fuite potentielle
    "N_claims_year"
]

X = df.drop(columns=drop_cols)
y = df[target].copy()

# option souvent utile : modéliser le log de la prime
y_log = np.log1p(y)

# ============================================================
# 6. Séparer variables numériques / catégorielles
# ============================================================
categorical_features = X.select_dtypes(include=["object"]).columns.tolist()
numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

print("Variables catégorielles :", categorical_features)
print("Variables numériques :", numeric_features)

# ============================================================
# 7. Train / test split
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y_log, test_size=0.2, random_state=42
)

# ============================================================
# 8. Préprocess
# ============================================================
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# Apprentissage du preprocess
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# conversion en dense pour Keras
X_train_processed = X_train_processed.toarray() if hasattr(X_train_processed, "toarray") else X_train_processed
X_test_processed = X_test_processed.toarray() if hasattr(X_test_processed, "toarray") else X_test_processed

print("Shape train :", X_train_processed.shape)
print("Shape test  :", X_test_processed.shape)

# ============================================================
# 9. Construire le réseau de neurones Keras
# ============================================================
input_dim = X_train_processed.shape[1]

model = keras.Sequential([
    layers.Input(shape=(input_dim,)),
    layers.Dense(128, activation="relu"),
    layers.BatchNormalization(),
    layers.Dropout(0.20),

    layers.Dense(64, activation="relu"), # todo : a voir si on change la fonction
    layers.BatchNormalization(),
    layers.Dropout(0.20),

    layers.Dense(32, activation="relu"),
    layers.Dense(1, activation="linear")  # todo : verifier si on a des valeurs négatives
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="mse",
    metrics=[
        keras.metrics.MeanAbsoluteError(name="mae"),
        keras.metrics.RootMeanSquaredError(name="rmse")
    ]
)

model.summary()

# ============================================================
# 10. Callbacks
# ============================================================
# todo : attention au choix de la patience qui peut basculer entre underfitting et overfitting
early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=10,  # todo : a voir si on change la patience
    restore_best_weights=True
)

reduce_lr = keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=5,
    min_lr=1e-6
)

# ============================================================
# 11. Entraînement
# ============================================================
history = model.fit(
    X_train_processed,
    y_train,
    validation_split=0.2,
    epochs=100,
    batch_size=512,
    callbacks=[early_stopping, reduce_lr],
    verbose=1
)
# todo : faire la visualisation

# ============================================================
# 12. Prédictions
# ============================================================
y_pred_log = model.predict(X_test_processed).ravel()

# retour à l'échelle initiale
y_test_real = np.expm1(y_test)
y_pred_real = np.expm1(y_pred_log)

# sécuriser contre valeurs négatives très faibles
y_pred_real = np.clip(y_pred_real, a_min=0, a_max=None)

# ============================================================
# 13. Évaluation
# ============================================================
mae = mean_absolute_error(y_test_real, y_pred_real)
rmse = np.sqrt(mean_squared_error(y_test_real, y_pred_real))
r2 = r2_score(y_test_real, y_pred_real)
mape = np.mean(np.abs((y_test_real - y_pred_real) / np.maximum(y_test_real, 1e-6))) * 100

print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R²   : {r2:.4f}")
print(f"MAPE : {mape:.2f}%")


# ===========================================================
# 14. Affichage des prédictions vs réalité
# ===========================================================

# Afficher les primes prédites vs réelles
results_df = pd.DataFrame({
    "Prime_reelle": y_test_real.values,
    "Prime_predite": y_pred_real,
    "Erreur_absolue": np.abs(y_test_real.values - y_pred_real),
    "Erreur_pourcentage": np.abs((y_test_real.values - y_pred_real) / np.maximum(y_test_real.values, 1e-6)) * 100
})

print("\n" + "="*80)
print("PRIMES PRÉDITES VS RÉELLES (Premiers 20 résultats)")
print("="*80)
print(results_df.head(20).to_string())

# sauvegarder dans un CSV
results_df.to_csv("predictions.csv", index=False)
print("\n✓ Résultats sauvegardés dans 'predictions.csv'")
