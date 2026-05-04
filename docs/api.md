# Référence API — DMA 2026

> **Base URL** `http://localhost:8000`
> **Swagger UI** `http://localhost:8000/docs`
> **ReDoc** `http://localhost:8000/redoc`

---

## Health

| Méthode | Endpoint  | Description                          |
|---------|-----------|--------------------------------------|
| `GET`   | `/`       | Statut API + liste des endpoints     |
| `GET`   | `/health` | `{ status, models_loaded }`          |

---

## Neural Network — `/nn`

| Méthode | Endpoint       | Description                                        |
|---------|----------------|----------------------------------------------------|
| `GET`   | `/nn/info`     | Architecture, paramètres, métadonnées du modèle    |
| `GET`   | `/nn/metrics`  | Métriques test : MAE, RMSE, R², MAPE, Gini         |
| `GET`   | `/nn/history`  | Historique entraînement : loss, val_loss, MAE, val_MAE par époque |

### Exemple `/nn/metrics`
```json
{
  "mae": 63.7016,
  "rmse": 97.9974,
  "r2": 0.4975,
  "mape": 21.2885,
  "gini": 0.1602
}
```

---

## GLM Tweedie — `/glm`

| Méthode | Endpoint                 | Description                                         |
|---------|--------------------------|-----------------------------------------------------|
| `GET`   | `/glm/info`              | Architecture GLM, famille, puissance Tweedie        |
| `GET`   | `/glm/metrics`           | MAE, RMSE, R², Gini décroissant, % zéros sinistres  |
| `GET`   | `/glm/coefficients`      | Coefficients, std_err, p-value, IC 95%              |
| `GET`   | `/glm/calibration`       | Calibration par décile : `decile`, `y_true`, `y_pred` |
| `GET`   | `/glm/financial_balance` | Équilibre financier (total observé vs prédit)       |
| `GET`   | `/glm/segment_validation`| Validation par tranche d'âge conducteur             |
| `GET`   | `/glm/gini`              | `{ gini_decroissant: float }`                       |

### Exemple `/glm/metrics`
```json
{
  "mae": 248.8652,
  "rmse": 1228.0377,
  "r2": 0.0015,
  "mape_sinistres": 100.9726,
  "gini": 0.2645,
  "prime_pure_moyenne_reelle": 150.09,
  "prime_pure_moyenne_predite": 153.61,
  "pct_zero_claims": 81.64
}
```

> **Note** : MAE et RMSE GLM ne sont **pas comparables** au NN — le GLM cible la prime pure (€/exposition), le NN cible la prime brute (€). Seuls R² et Gini sont directement comparables.

### Exemple `/glm/calibration` (extrait)
```json
[
  { "decile": 1, "y_true": 274.71, "y_pred": 382.24 },
  { "decile": 2, "y_true": 230.05, "y_pred": 245.48 },
  ...
]
```

---

## Comparaison — `/comparison`

| Méthode | Endpoint      | Description                                       |
|---------|---------------|---------------------------------------------------|
| `GET`   | `/comparison` | Snapshot côte à côte NN vs GLM + note explicative |

### Structure de la réponse
```json
{
  "note": "Cibles différentes : NN prédit Premium (€) brut…",
  "nn": {
    "model_type": "NeuralNetwork",
    "target": "Premium (€)",
    "test_metrics": { "mae": 63.70, "rmse": 97.99, "r2": 0.4975, "gini": 0.1602 }
  },
  "glm": {
    "model_type": "GLM_Tweedie",
    "target": "pure_premium (€/exposure)",
    "test_metrics": { "mae": 248.87, "rmse": 1228.04, "r2": 0.0015, "gini": 0.2645 }
  }
}
```

---

## Batch Prédiction — `/batch`

| Méthode  | Endpoint         | Paramètres                            |
|----------|------------------|---------------------------------------|
| `GET`    | `/batch/predict` | `n` (int, 1–5000), `seed` (int)       |
| `POST`   | `/batch/predict` | `{ "n": 100, "seed": 42 }` (JSON body)|

### Exemple de réponse
```json
{
  "n_requested": 100,
  "seed": 42,
  "nn": {
    "n_samples": 100,
    "predictions": [145.23, 89.10, ...],
    "metrics": { "mae": 61.2, "rmse": 95.1, "r2": 0.51 }
  },
  "glm": {
    "n_samples": 100,
    "predictions": [312.4, 0.0, ...],
    "y_true": [0.0, 0.0, 450.2, ...],
    "metrics": { "mae": 245.3, "rmse": 1200.5 }
  }
}
```

> **Note** : ~82% des polices ont `y_true = 0` (aucun sinistre). C'est attendu pour une prime pure dans un portefeuille automobile.

---

## Interprétabilité — `/interpretability`

### GLM

| Méthode | Endpoint                          | Description                                   |
|---------|-----------------------------------|-----------------------------------------------|
| `GET`   | `/interpretability/glm/coefficients` | Coefficients triés par `|coeff|` décroissant |
| `GET`   | `/interpretability/glm/odds_ratios`  | `exp(coeff)` = multiplicateur de prime pure  |

### Exemple `/interpretability/glm/odds_ratios` (extrait)
```json
[
  {
    "variable": "const",
    "coefficient": 2.9946,
    "exp_coefficient": 19.9832,
    "p_value": 3.22e-38
  },
  {
    "variable": "cat__Type_risk_grouped_2",
    "coefficient": 1.7161,
    "exp_coefficient": 5.5639,
    "p_value": 1.15e-18
  }
]
```

### NN — SHAP

| Méthode | Endpoint                  | Paramètres                                           |
|---------|---------------------------|------------------------------------------------------|
| `GET`   | `/interpretability/nn/shap` | `n`, `seed`, `nsamples` (query params)             |
| `POST`  | `/interpretability/nn/shap` | `{ "n": 20, "seed": 42, "nsamples": 100 }` (body) |

> **Performance** : le calcul SHAP prend 10–60 s selon `nsamples`. Réduire `n` et `nsamples` pour des calculs plus rapides lors des démos.

### Exemple de réponse
```json
{
  "shap_values": [[0.0, -6.01, 11.76, 38.96, ...]],
  "feature_names": ["age", "type_risk", "N_claims_past", ...],
  "base_value": 127.43,
  "predictions": [156.2],
  "y_true": [0.0]
}
```
