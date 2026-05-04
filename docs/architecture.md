# Architecture technique — DMA 2026

## Vue d'ensemble

```
┌─────────────────────────────────────────────────────────┐
│                    FRONTEND                              │
│  Next.js 14 (App Router) — http://localhost:3000        │
│  Tailwind CSS · Recharts · Lucide React                 │
└────────────────────┬────────────────────────────────────┘
                     │ HTTP/JSON (fetch, no-store)
                     ▼
┌─────────────────────────────────────────────────────────┐
│                  BACKEND API                             │
│  FastAPI — http://localhost:8000                         │
│  Swagger UI → /docs  ·  ReDoc → /redoc                  │
└──────┬───────────────────────┬──────────────────────────┘
       │                       │
       ▼                       ▼
┌──────────────┐   ┌───────────────────────────────────────┐
│  Modèle NN   │   │  Modèle GLM Tweedie                   │
│  Keras 3.x   │   │  Statsmodels · var_power=1.5          │
│  28 features │   │  18 features · link=log               │
│  softplus    │   │  cible : prime pure (€/exposition)    │
└──────┬───────┘   └───────────────────────────────────────┘
       │
       ▼
┌──────────────┐
│  MLflow      │
│  SQLite DB   │
│  :5000       │
└──────────────┘
```

## Stack technologique

| Couche   | Technologie          | Version   | Rôle                      |
|----------|----------------------|-----------|---------------------------|
| Frontend | Next.js              | 14.2.35   | UI React (App Router)     |
| Frontend | Tailwind CSS         | 3.x       | Styles                    |
| Frontend | Recharts             | 2.x       | Graphiques                |
| Backend  | FastAPI              | 0.111.0   | API REST                  |
| Backend  | Uvicorn              | 0.30.1    | Serveur ASGI              |
| ML       | TensorFlow/Keras     | 2.16 / 3  | Modèle réseau de neurones |
| ML       | Statsmodels          | 0.14.6    | GLM Tweedie               |
| ML       | SHAP                 | 0.51.0    | Interprétabilité NN       |
| ML       | Scikit-learn         | 1.8.0     | Préprocessing             |
| Tracking | MLflow               | 3.11.1    | Suivi expériences         |
| Data     | Pandas / PyArrow     | 2.3 / 23  | Manipulation données      |

## Structure des répertoires

```
dma-study-2026/
├── .env                          # Config backend (ports, chemins)
├── .gitignore
├── README.md
├── docs/
│   ├── architecture.md           ← ce fichier
│   ├── api.md                    # Référence endpoints
│   └── mlflow.md                 # Guide MLflow
│
├── backend/
│   ├── requirements.txt
│   ├── api/
│   │   ├── main.py               # Point d'entrée FastAPI + CORS
│   │   ├── routers/
│   │   │   ├── nn.py             # /nn/*
│   │   │   ├── glm.py            # /glm/*
│   │   │   ├── comparison.py     # /comparison
│   │   │   ├── batch.py          # /batch/predict
│   │   │   └── interpretability.py  # /interpretability/*
│   │   └── services/
│   │       ├── model_loader.py   # Singleton ModelStore (chargement unique)
│   │       ├── nn_service.py     # Prédictions NN
│   │       ├── glm_service.py    # Prédictions GLM
│   │       └── shap_service.py   # Calcul SHAP (KernelExplainer)
│   ├── src/
│   │   ├── models/               # Scripts d'entraînement
│   │   ├── preprocessing/        # Pipelines features
│   │   ├── evaluation/           # Métriques
│   │   └── utils/                # Helpers
│   ├── data/
│   │   ├── raw/                  # Données brutes (git-ignorées)
│   │   └── processed/            # Données préparées (git-ignorées)
│   └── outputs/
│       ├── models/               # .keras / .joblib (git-ignorés)
│       ├── metrics/              # JSON / CSV métriques (git-ignorés)
│       └── plots/                # PNG (git-ignorés)
│
└── frontend/
    ├── .env.local                # NEXT_PUBLIC_API_URL=http://localhost:8000
    ├── package.json
    ├── next.config.mjs
    ├── tailwind.config.ts
    ├── app/                      # Next.js App Router
    │   ├── layout.tsx            # Layout racine + Sidebar
    │   ├── page.tsx              # Dashboard
    │   ├── nn/page.tsx           # Info + métriques + courbes training
    │   ├── glm/page.tsx          # Info + coefficients + calibration + gini
    │   ├── comparison/page.tsx   # NN vs GLM côte à côte
    │   ├── batch/                # Batch prédiction interactive
    │   └── interpretability/     # SHAP (NN) + Odds Ratios (GLM)
    ├── components/               # Composants réutilisables
    └── lib/
        ├── api.ts                # Client HTTP typé (fetch)
        ├── types.ts              # Types TypeScript
        └── utils.ts              # Helpers (fmt, cn, badgeColor…)
```

## Flux de données

### Chargement au démarrage de l'API
```
uvicorn start → lifespan() → ModelStore.load()
  ├── keras.load_model(model_premium_direct.keras)
  ├── joblib.load(nn/preprocesseur.joblib)
  ├── joblib.load(glm/modele_tweedie.joblib)
  ├── pd.read_parquet(df_clean.parquet)
  └── json.load(metrics/*.json) + pd.read_csv(*.csv)
```

### Requête de prédiction batch
```
Frontend (BatchClient)
  → GET /batch/predict?n=100&seed=42
  → nn_service.sample_and_predict(n, seed)
  → glm_service.sample_and_predict(n, seed)
  → { nn: { predictions, metrics }, glm: { predictions, y_true, metrics } }
```

### Calcul SHAP (interprétabilité NN)
```
Frontend (ShapSection)
  → POST /interpretability/nn/shap { n, seed, nsamples }
  → KernelExplainer(background=kmeans(X_train, k=100))
  → explainer.shap_values(X_sample, nsamples=nsamples)
  → { shap_values: [[…]], feature_names: […], base_value: float }
  Frontend: mean(|SHAP|) par feature → bar chart d'importance
```
