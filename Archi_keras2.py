import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ============================================================
# 1. Charger les données
# ============================================================
df = pd.read_csv("insurance.csv", sep=";", na_values=["", "NA"], low_memory=False)

# ============================================================
# 2. Nettoyage
# ============================================================
df["Distribution_channel"] = df["Distribution_channel"].astype(str).replace({
    "00/01/1900": "unknown"
})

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
# 3. Variables métier
# ============================================================
ref_date = df["Date_last_renewal"]

df["age_driver"] = (ref_date - df["Date_birth"]).dt.days / 365.25
df["licence_seniority"] = (ref_date - df["Date_driving_licence"]).dt.days / 365.25
df["contract_age"] = (ref_date - df["Date_start_contract"]).dt.days / 365.25
df["vehicle_age"] = ref_date.dt.year - df["Year_matriculation"]
df["has_lapsed"] = df["Date_lapse"].notna().astype(int)

# ============================================================
# 4. Variables explicatives
# ============================================================
drop_cols = [
    "ID",
    "Premium",
    "N_claims_year",
    "Cost_claims_year",
    "Date_start_contract",
    "Date_last_renewal",
    "Date_next_renewal",
    "Date_birth",
    "Date_driving_licence",
    "Date_lapse"
]

X = df.drop(columns=drop_cols)

categorical_features = X.select_dtypes(include=["object"]).columns.tolist()
numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

# ============================================================
# 5. Targets
# ============================================================
y_freq = df["N_claims_year"].fillna(0).astype(float)

df_sev = df[df["N_claims_year"] > 0].copy()
df_sev["severity"] = df_sev["Cost_claims_year"] / df_sev["N_claims_year"] # essay avce premium aussi
y_sev = np.log1p(df_sev["severity"])

X_sev = df_sev.drop(columns=drop_cols + ["severity"])

# ============================================================
# 6. Préprocessing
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

# ============================================================
# 7. Split fréquence
# ============================================================
X_train_f, X_test_f, y_train_f, y_test_f = train_test_split(
    X, y_freq, test_size=0.2, random_state=42
)

X_train_f_proc = preprocessor.fit_transform(X_train_f)
X_test_f_proc = preprocessor.transform(X_test_f)

X_train_f_proc = X_train_f_proc.toarray() if hasattr(X_train_f_proc, "toarray") else X_train_f_proc
X_test_f_proc = X_test_f_proc.toarray() if hasattr(X_test_f_proc, "toarray") else X_test_f_proc

# ============================================================
# 8. Modèle fréquence
# ============================================================
model_freq = keras.Sequential([
    layers.Input(shape=(X_train_f_proc.shape[1],)),
    layers.Dense(128, activation="relu"),
    layers.BatchNormalization(),
    layers.Dropout(0.2),
    layers.Dense(64, activation="relu"),
    layers.BatchNormalization(),
    layers.Dropout(0.2),
    layers.Dense(32, activation="relu"),
    layers.Dense(1, activation="softplus") # todo: choix d'une autre fonction
])

model_freq.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="mse",
    metrics=[
        keras.metrics.MeanAbsoluteError(name="mae"),
        keras.metrics.RootMeanSquaredError(name="rmse")
    ]
)

callbacks = [
    keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=10, restore_best_weights=True
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6
    )
]

history_freq = model_freq.fit(
    X_train_f_proc,
    y_train_f,
    validation_split=0.2,
    epochs=100,
    batch_size=512,
    callbacks=callbacks,
    verbose=1
)

# ============================================================
# 9. Split sévérité
# ============================================================
categorical_features_sev = X_sev.select_dtypes(include=["object"]).columns.tolist()
numeric_features_sev = X_sev.select_dtypes(include=["int64", "float64"]).columns.tolist()

preprocessor_sev = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features_sev),
        ("cat", categorical_transformer, categorical_features_sev)
    ]
)

X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(
    X_sev, y_sev, test_size=0.2, random_state=42
)

X_train_s_proc = preprocessor_sev.fit_transform(X_train_s)
X_test_s_proc = preprocessor_sev.transform(X_test_s)

X_train_s_proc = X_train_s_proc.toarray() if hasattr(X_train_s_proc, "toarray") else X_train_s_proc
X_test_s_proc = X_test_s_proc.toarray() if hasattr(X_test_s_proc, "toarray") else X_test_s_proc

# ============================================================
# 10. Modèle sévérité
# ============================================================
model_sev = keras.Sequential([
    layers.Input(shape=(X_train_s_proc.shape[1],)),
    layers.Dense(128, activation="relu"),
    layers.BatchNormalization(),
    layers.Dropout(0.2),
    layers.Dense(64, activation="relu"),
    layers.BatchNormalization(),
    layers.Dropout(0.2),
    layers.Dense(32, activation="relu"),
    layers.Dense(1, activation="linear")
])

model_sev.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="mse",
    metrics=[
        keras.metrics.MeanAbsoluteError(name="mae"),
        keras.metrics.RootMeanSquaredError(name="rmse")
    ]
)

history_sev = model_sev.fit(
    X_train_s_proc,
    y_train_s,
    validation_split=0.2,
    epochs=100,
    batch_size=512,
    callbacks=callbacks,
    verbose=1
)

# ============================================================
# 11. Prédiction fréquence sur tout le test fréquence
# ============================================================
freq_pred = model_freq.predict(X_test_f_proc).ravel()
freq_pred = np.clip(freq_pred, 0, None)

# ============================================================
# 12. Prédiction sévérité sur les mêmes individus du test fréquence
# ============================================================
X_test_f_for_sev = X_test_f.copy()
X_test_f_for_sev_proc = preprocessor_sev.transform(X_test_f_for_sev)
X_test_f_for_sev_proc = (
    X_test_f_for_sev_proc.toarray()
    if hasattr(X_test_f_for_sev_proc, "toarray")
    else X_test_f_for_sev_proc
)

sev_pred_log = model_sev.predict(X_test_f_for_sev_proc).ravel()
sev_pred = np.expm1(sev_pred_log)
sev_pred = np.clip(sev_pred, 0, None)

# ============================================================
# 13. Prime pure prédite
# ============================================================
pure_premium_pred = freq_pred * sev_pred

# Prime pure observée sur le test fréquence
y_test_f_cost = df.loc[X_test_f.index, "Cost_claims_year"].fillna(0).values

# ============================================================
# 14. Évaluation
# ============================================================
mae_pp = mean_absolute_error(y_test_f_cost, pure_premium_pred)
rmse_pp = np.sqrt(mean_squared_error(y_test_f_cost, pure_premium_pred))
r2_pp = r2_score(y_test_f_cost, pure_premium_pred)

print(f"Pure premium - MAE  : {mae_pp:.2f}")
print(f"Pure premium - RMSE : {rmse_pp:.2f}")
print(f"Pure premium - R²   : {r2_pp:.4f}")


# =============================================================
# 15. AFFICHAGE DES PRÉDICTIONS VS RÉALITÉ
# =============================================================
# afiicher les primes prédites
results_df = pd.DataFrame({
    "Prime_reelle": y_test_f_cost,
    "Prime_predite": pure_premium_pred,
    "Erreur_absolue": np.abs(y_test_f_cost - pure_premium_pred),
    "Erreur_pourcentage": np.abs((y_test_f_cost - pure_premium_pred) / np.maximum(y_test_f_cost, 1e-6)) * 100
})

# sauvegarder les résultats dans un fichier CSV
results_df.to_csv("predictions_vs_reality.csv", index=False)

print("\n" + "="*80)
print("PRIMES PRÉDITES VS RÉELLES (Premiers 20 résultats)")
print("="*80)
print(results_df.head(20).to_string())