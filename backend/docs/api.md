# DMA 2026 — Documentation API

> **Base URL** `http://localhost:8000`  
> **Docs interactives** `http://localhost:8000/docs` (Swagger UI)  
> **Redoc** `http://localhost:8000/redoc`

---

## Démarrage

```bash
# depuis backend/
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

Les modèles sont chargés **une seule fois** au démarrage via le `ModelStore` singleton. Le premier démarrage prend ~5–10 s (chargement Keras + joblib).

---

## Vue d'ensemble des endpoints

| Méthode | Endpoint | Description |
|---------|----------|-------------|
| `GET` | `/` | Statut + liste des routes |
| `GET` | `/health` | Health check |
| `GET` | `/nn/info` | Architecture + infos modèle NN |
| `GET` | `/nn/metrics` | Métriques test NN |
| `GET` | `/nn/history` | Historique d'entraînement NN |
| `GET` | `/glm/info` | Architecture + infos modèle GLM |
| `GET` | `/glm/metrics` | Métriques test GLM |
| `GET` | `/glm/coefficients` | Coefficients GLM bruts |
| `GET` | `/glm/calibration` | Calibration par décile |
| `GET` | `/glm/financial_balance` | Équilibre financier |
| `GET` | `/glm/segment_validation` | Validation par tranche d'âge |
| `GET` | `/glm/gini` | Coefficient de Gini décroissant |
| `GET` | `/comparison` | Comparaison NN vs GLM |
| `GET` | `/batch/predict` | Batch prédiction (query params) |
| `POST` | `/batch/predict` | Batch prédiction (JSON body) |
| `GET` | `/interpretability/glm/coefficients` | Coefs triés par impact |
| `GET` | `/interpretability/glm/odds_ratios` | Multiplicateurs exp(coef) |
| `GET` | `/interpretability/nn/shap` | Valeurs SHAP NN (query params) |
| `POST` | `/interpretability/nn/shap` | Valeurs SHAP NN (JSON body) |

---

## Health

### `GET /`

Statut général et liste des routes disponibles.

**Réponse**
```json
{
  "status": "ok",
  "models_loaded": true,
  "endpoints": ["/nn/info", "/nn/metrics", "..."]
}
```

---

### `GET /health`

**Réponse**
```json
{ "status": "ok", "models_loaded": true }
```

---

## Neural Network

> Modèle : réseau de neurones Dense (128 → 64 → 32 → softplus)  
> Cible : **Prime brute (€)**

---

### `GET /nn/info`

Architecture complète et métriques train + test du modèle NN.

**Réponse**
```json
{
  "model_type": "NeuralNetwork",
  "target": "Premium (€)",
  "description": "Prédiction directe de la prime brute (softplus output)",
  "input_dim": 28,
  "output_dim": 1,
  "output_activation": "softplus",
  "hidden_layers": [
    { "units": 128, "activation": "relu", "batch_norm": true, "dropout": 0.25, "l2": 0.0001 },
    { "units": 64,  "activation": "relu", "batch_norm": true, "dropout": 0.25, "l2": 0.0001 },
    { "units": 32,  "activation": "relu", "batch_norm": true, "dropout": 0.25, "l2": 0.0001 }
  ],
  "optimizer": "Adam",
  "learning_rate": 0.0005,
  "amsgrad": true,
  "loss_function": "MSE",
  "total_params": 14977,
  "trainable_params": 14529,
  "n_train": 84444,
  "n_test": 21111,
  "epochs_run": 100,
  "best_epoch": 93,
  "train_metrics": {
    "loss_mse": 11424.79,
    "mae": 72.31,
    "val_loss_mse": 10388.91,
    "val_mae": 64.45
  },
  "test_metrics": {
    "mae": 63.47,
    "rmse": 98.45,
    "r2": 0.4928,
    "mape": 21.16,
    "gini": 0.1609
  }
}
```

---

### `GET /nn/metrics`

Métriques calculées sur le jeu de test.

**Réponse**
```json
{
  "mae":  63.47,
  "rmse": 98.45,
  "r2":   0.4928,
  "mape": 21.16,
  "gini": 0.1609
}
```

| Champ | Description |
|-------|-------------|
| `mae` | Erreur absolue moyenne (€) |
| `rmse` | Racine de l'erreur quadratique moyenne (€) |
| `r2` | Coefficient de détermination |
| `mape` | Erreur absolue moyenne en % |
| `gini` | Coefficient de Gini (courbe de Lorenz) |

---

### `GET /nn/history`

Historique epoch par epoch de l'entraînement.

**Réponse**
```json
{
  "loss":          [15234.5, 13102.3, "..."],
  "mae":           [89.2, 81.4, "..."],
  "val_loss":      [14201.1, 12300.8, "..."],
  "val_mae":       [82.1, 75.3, "..."],
  "learning_rate": [0.0005, 0.0005, "..."]
}
```

Chaque liste contient 100 valeurs (une par epoch). Utiliser `best_epoch` de `/nn/info` pour repérer le meilleur checkpoint.

---

## GLM Tweedie

> Modèle : GLM Tweedie (var_power=1.5, lien log) via statsmodels  
> Cible : **Prime pure (€/exposition)** = `Cost_claims_year / exposure`  
> ⚠️ 81.6 % des contrats ont zéro sinistre — MAPE calculée uniquement sur sinistres > 0

---

### `GET /glm/info`

Architecture et métriques train + test du modèle GLM.

**Réponse**
```json
{
  "model_type": "GLM_Tweedie",
  "target": "pure_premium (€/exposure)",
  "description": "GLM Tweedie (var_power=1.5) — prime pure = coût/exposition",
  "family": "Tweedie",
  "var_power": 1.5,
  "link": "log",
  "n_features": 18,
  "feature_names": ["const", "cat__Type_risk_grouped_2", "..."],
  "n_train": 84444,
  "n_test": 21111,
  "train_metrics": {
    "deviance": 12345.6,
    "null_deviance": 15000.0,
    "pseudo_r2_cs": 0.00657,
    "aic": 98765.4,
    "bic_llf": 98900.1,
    "log_likelihood": -49300.2,
    "df_model": 18,
    "df_resid": 84425,
    "n_iterations": 12
  },
  "test_metrics": {
    "mae": 248.87,
    "rmse": 1228.04,
    "r2": 0.0015,
    "mape_sinistres": 100.97,
    "gini": 0.2645,
    "prime_pure_moyenne_reelle": 150.09,
    "prime_pure_moyenne_predite": 153.61,
    "pct_zero_claims": 81.64
  }
}
```

---

### `GET /glm/metrics`

Métriques calculées sur le jeu de test.

**Réponse**
```json
{
  "mae": 248.87,
  "rmse": 1228.04,
  "r2": 0.0015,
  "mape_sinistres": 100.97,
  "gini": 0.2645,
  "prime_pure_moyenne_reelle": 150.09,
  "prime_pure_moyenne_predite": 153.61,
  "pct_zero_claims": 81.64
}
```

| Champ | Description |
|-------|-------------|
| `mae` | Erreur absolue moyenne (€/exposition) |
| `rmse` | Racine de l'erreur quadratique moyenne |
| `r2` | Coefficient de détermination |
| `mape_sinistres` | MAPE calculée **uniquement sur contrats avec sinistres** (`pure_premium > 0`) |
| `gini` | Coefficient de Gini |
| `prime_pure_moyenne_reelle` | Moyenne observée (€/exposition) |
| `prime_pure_moyenne_predite` | Moyenne prédite (€/exposition) |
| `pct_zero_claims` | % de contrats sans sinistre (cible = 0) |

---

### `GET /glm/coefficients`

Liste brute des 19 coefficients du modèle.

**Réponse** — tableau de 19 objets
```json
[
  {
    "variable": "const",
    "coefficient": 2.9946,
    "std_err": 0.2317,
    "z_value": 12.926,
    "p_value": 3.22e-38,
    "ci_lower": 2.5405,
    "ci_upper": 3.4487
  },
  {
    "variable": "cat__Type_risk_grouped_2",
    "coefficient": 1.7161,
    "...": "..."
  }
]
```

| Champ | Description |
|-------|-------------|
| `variable` | Nom de la feature (après OHE) |
| `coefficient` | Coefficient log-link |
| `std_err` | Écart-type du coefficient |
| `z_value` | Statistique de Wald |
| `p_value` | p-value du test de Wald |
| `ci_lower` / `ci_upper` | Intervalle de confiance à 95 % |

---

### `GET /glm/calibration`

Calibration du modèle par décile de prime prédite.

**Réponse** — tableau de 10 objets (décile 1 = primes les plus élevées)
```json
[
  { "decile": 1, "y_true": 274.71, "y_pred": 382.24 },
  { "decile": 2, "y_true": 198.43, "y_pred": 220.11 },
  "..."
]
```

---

### `GET /glm/financial_balance`

Équilibre financier : prime totale prédite vs coût total réel (pondéré par l'exposition).

**Réponse**
```json
{
  "cout_total_reel":      3167529.57,
  "prime_totale_predite": 3241435.48,
  "ecart":                0.02333
}
```

`ecart` = `(prime_predite − coût_réel) / coût_réel`. Positif → le modèle sur-tarife.

---

### `GET /glm/segment_validation`

Validation par tranche d'âge du conducteur.

**Réponse** — tableau trié par prime réelle décroissante
```json
[
  { "Tranche_Age": "26-35", "Reel": 198.09, "Pred_Tweedie": 201.43, "Difference_%": 1.69 },
  { "Tranche_Age": "18-25", "Reel": 312.44, "Pred_Tweedie": 298.12, "Difference_%": -4.58 },
  "..."
]
```

---

### `GET /glm/gini`

Coefficient de Gini décroissant (les assurés les plus risqués triés en premier).

**Réponse**
```json
{ "gini_decroissant": 0.2644 }
```

---

## Comparaison NN vs GLM

### `GET /comparison`

Vue côte à côte des deux modèles avec leurs métriques complètes.

> ⚠️ Les cibles sont différentes : NN prédit la prime brute (€), GLM prédit la prime pure (€/exposition).  
> MAE et RMSE ne sont **pas directement comparables**. R², MAPE et Gini le sont.

**Réponse** — structure abrégée
```json
{
  "note": "Cibles différentes : NN prédit Premium (€) brut, GLM prédit pure_premium (€/exposition)...",
  "nn": {
    "model_type": "NeuralNetwork",
    "target": "Premium (€)",
    "architecture": { "...": "..." },
    "data": { "n_train": 84444, "n_test": 21111 },
    "train_metrics": { "best_epoch": 93, "val_mae": 64.45, "...": "..." },
    "test_metrics":  { "r2": 0.4928, "gini": 0.1609, "...": "..." }
  },
  "glm": {
    "model_type": "GLM_Tweedie",
    "target": "pure_premium (€/exposure)",
    "architecture": { "family": "Tweedie", "var_power": 1.5, "link": "log", "...": "..." },
    "data": { "n_train": 84444, "n_test": 21111 },
    "train_metrics": { "deviance": 12345.6, "pseudo_r2_cs": 0.00657, "...": "..." },
    "test_metrics":  { "r2": 0.0015, "gini": 0.2645, "...": "..." }
  }
}
```

---

## Batch Prédiction

Tire aléatoirement `n` contrats du jeu de test, les fait passer dans les deux pipelines (NN et GLM) et retourne les prédictions + métriques.

### `GET /batch/predict`

**Query params**

| Paramètre | Type | Défaut | Contraintes | Description |
|-----------|------|--------|-------------|-------------|
| `n` | int | `100` | 1 ≤ n ≤ 5000 | Nombre de contrats à tirer |
| `seed` | int | `42` | — | Graine aléatoire (reproductibilité) |

**Exemple**
```
GET /batch/predict?n=50&seed=7
```

---

### `POST /batch/predict`

**Corps JSON**
```json
{ "n": 50, "seed": 7 }
```

---

**Réponse (GET et POST)**
```json
{
  "n_requested": 50,
  "seed": 7,
  "nn": {
    "n_samples": 50,
    "predictions": [293.92, 343.73, "..."],
    "metrics": {
      "mae": 83.87,
      "rmse": 102.25,
      "r2": 0.1416,
      "mape": 24.36,
      "gini": -0.047
    }
  },
  "glm": {
    "n_samples": 50,
    "predictions": [59.98, 17.45, "..."],
    "y_true": [0.0, 0.0, 312.5, "..."],
    "metrics": {
      "mae": 210.34,
      "rmse": 980.12,
      "mape_sinistres": 95.4
    }
  }
}
```

> Les métriques sur un petit batch sont indicatives — variance élevée sur n < 500.

---

## Interprétabilité

### `GET /interpretability/glm/coefficients`

Coefficients GLM **triés par valeur absolue décroissante** (impact le plus fort en premier).

**Réponse**
```json
{
  "note": "Triés par |coefficient| décroissant",
  "coefficients": [
    { "variable": "const", "coefficient": 2.9946, "std_err": 0.2317, "...": "..." },
    { "variable": "cat__Type_risk_grouped_2", "coefficient": 1.7161, "...": "..." },
    "..."
  ]
}
```

---

### `GET /interpretability/glm/odds_ratios`

`exp(coefficient)` = **multiplicateur de prime pure** pour chaque feature.  
Trié par `|exp(coef) − 1|` décroissant (variables les plus discriminantes en premier).

**Réponse**
```json
[
  {
    "variable": "cat__Type_risk_grouped_2",
    "coefficient": 1.7161,
    "exp_coefficient": 5.5625,
    "...": "..."
  },
  "..."
]
```

Interprétation : `exp_coefficient = 5.56` signifie que cette modalité **multiplie la prime pure par 5.56** par rapport à la modalité de référence.

---

### `GET /interpretability/nn/shap`

Calcul des valeurs SHAP (KernelExplainer, background = kmeans 100 clusters) sur un échantillon du jeu de test.

> ⚠️ **Coût en temps** : proportionnel à `n × nsamples`. Avec les valeurs par défaut (n=20, nsamples=100) compter ~30–60 s.

**Query params**

| Paramètre | Type | Défaut | Contraintes | Description |
|-----------|------|--------|-------------|-------------|
| `n` | int | `20` | 1 ≤ n ≤ 200 | Nombre de contrats à expliquer |
| `seed` | int | `42` | — | Graine aléatoire |
| `nsamples` | int | `100` | 10 ≤ nsamples ≤ 500 | Permutations par observation |

**Exemple**
```
GET /interpretability/nn/shap?n=5&seed=0&nsamples=50
```

---

### `POST /interpretability/nn/shap`

**Corps JSON**
```json
{ "n": 5, "seed": 0, "nsamples": 50 }
```

---

**Réponse (GET et POST)**
```json
{
  "shap_values": [
    [0.42, -1.23, 0.07, "..."],
    "..."
  ],
  "feature_names": [
    "num__Age", "num__vehicle_age", "cat__fuel_type_Diesel", "..."
  ],
  "base_value": 287.34,
  "predictions": [312.5, 198.7, "..."],
  "y_true": [280.0, 210.0, "..."]
}
```

| Champ | Description |
|-------|-------------|
| `shap_values` | Matrice `(n, 28)` — contribution de chaque feature à la prédiction |
| `feature_names` | Liste des 28 features dans le même ordre |
| `base_value` | Valeur de base (prédiction moyenne sur le background) |
| `predictions` | Prédictions NN pour les n contrats |
| `y_true` | Prime réelle observée (si disponible dans le dataset) |

Interprétation : `prediction[i] ≈ base_value + sum(shap_values[i])`.

---

## Modèles de données

### `BatchRequest` (POST /batch/predict)

```json
{ "n": 100, "seed": 42 }
```

### `ShapRequest` (POST /interpretability/nn/shap)

```json
{ "n": 20, "seed": 42, "nsamples": 100 }
```

---

## Notes techniques

### Deux cibles différentes

| Modèle | Cible | Unité |
|--------|-------|-------|
| NN | Prime brute | € |
| GLM Tweedie | Prime pure | €/exposition |

Les métriques MAE et RMSE **ne sont pas directement comparables** entre les deux modèles. R², MAPE et Gini le sont.

### Zero-inflated — GLM

81.6 % des contrats ont `pure_premium = 0` (aucun sinistre). La MAPE (`mape_sinistres`) est calculée **uniquement sur les contrats avec sinistres** pour éviter les divisions par zéro.

### SHAP et performance

Le `KernelExplainer` est agnostique au modèle mais lent. Le background est pré-calculé une fois au premier appel (`kmeans` sur 100 clusters de `X_train`). Les appels suivants réutilisent l'explainer en mémoire.

### Reproductibilité

Tous les endpoints acceptant `seed` produisent des résultats **déterministes** pour un même `(n, seed)`.
