# DMA 2026 — Tarification Automobile (Groupe A2 · Keras)

![Python](https://img.shields.io/badge/Python-3.12+-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16%2FKeras-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green)
![Next.js](https://img.shields.io/badge/Next.js-14-black)

Projet de Data Mining — comparaison d'un **réseau de neurones (Keras)** et d'un **GLM Tweedie (Statsmodels)** pour la tarification d'assurance automobile, avec une API FastAPI et une interface de démo Next.js.

---

## Équipe

| Nom               |
|-------------------|
| Cheick Bakayoko   |
| Maty Gueye        |
| Abdoul Barik      |
| M'mahawa Diallo   |
| Diabou Ka         |
| Koami Zante       |
| Massile Badaro    |
| Brech Nganga      |
| Siderlin Moupolo  |

---

## Objectif

Prédire la prime d'assurance automobile selon deux approches :

| Modèle          | Cible                     | Approche                               |
|-----------------|---------------------------|----------------------------------------|
| **NN (Keras)**  | Prime brute (€)           | Apprentissage profond, sortie softplus |
| **GLM Tweedie** | Prime pure (€/exposition) | Modèle linéaire généralisé, lien log   |

Les deux modèles sont exposés via une API REST et visualisés dans un dashboard interactif.

---

## Prérequis

| Outil   | Version min. | Notes                              |
|---------|--------------|------------------------------------|
| Python  | 3.12+        | Conda ou venv recommandé           |
| Node.js | 18+          | Pour le frontend Next.js           |
| npm     | 9+           | Inclus avec Node.js                |

> Les modèles entraînés (`.keras`, `.joblib`) et les données (`.parquet`, `.csv`) doivent être présents dans `backend/outputs/` et `backend/data/` avant de lancer l'API.

---

## Installation

### 1. Cloner le dépôt

```bash
git clone https://gitlab.com/cs-bakayoko/isfa/dma-study-2026.git
cd dma-study-2026
```

### 2. Backend Python

```bash
# Créer et activer l'environnement virtuel
python -m venv .venv
source .venv/bin/activate      # macOS / Linux
# .venv\Scripts\activate       # Windows

# Installer les dépendances
pip install -r backend/requirements.txt
```

> **macOS Apple Silicon** : `tensorflow-macos` et `tensorflow-metal` sont inclus dans `requirements.txt`.
> Sur **Linux/Windows**, remplacer `tensorflow-macos==2.16.2` et `tensorflow-metal==1.2.0` par `tensorflow==2.16.2`.

### 3. Frontend Next.js

```bash
cd frontend
npm install
```

---

## Lancement

### Terminal 1 — Backend (API FastAPI)

```bash
cd backend
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

L'API est accessible sur :

| URL                              | Description         |
|----------------------------------|---------------------|
| `http://localhost:8000`          | API REST            |
| `http://localhost:8000/docs`     | Swagger UI          |
| `http://localhost:8000/redoc`    | ReDoc               |
| `http://localhost:8000/health`   | Statut des modèles  |

> Au démarrage, les modèles sont chargés en mémoire (~5 secondes). Attendre `"models_loaded": true` sur `/health` avant d'utiliser le frontend.

### Terminal 2 — Frontend (Next.js)

```bash
cd frontend
npm run dev
```

Le dashboard est accessible sur **`http://localhost:3000`**.

### Terminal 3 — MLflow UI (optionnel)

```bash
cd backend
mlflow ui --backend-store-uri sqlite:///./mlflow.db --port 5000
```

Interface MLflow → `http://localhost:5000`

---

## Variables d'environnement

Les fichiers `.env` ne contiennent pas de secrets (ports et chemins locaux uniquement) — ils sont versionnés.

### Backend — `.env` (racine du projet)

```env
API_HOST=0.0.0.0
API_PORT=8000

NEXT_PUBLIC_API_URL=http://localhost:8000

DATA_DIR=./data
MODELS_DIR=./outputs/models
METRICS_DIR=./outputs/metrics

NN_MODEL_PATH=./outputs/models/nn/model_premium_direct.keras
NN_PREPROCESSOR_PATH=./outputs/models/nn/preprocesseur.joblib

GLM_MODEL_PATH=./outputs/models/glm/modele_tweedie.joblib
GLM_PREPROCESSOR_PATH=./outputs/models/glm/preprocesseur.joblib

MLFLOW_TRACKING_URI=sqlite:///./mlflow.db
MLFLOW_EXPERIMENT_NAME=dma-2026-insurance-pricing
```

### Frontend — `frontend/.env.local`

```env
NEXT_PUBLIC_API_URL=http://localhost:8000
```

Pour pointer sur un backend distant, modifier uniquement `NEXT_PUBLIC_API_URL`.

---

## Structure du projet

```
dma-study-2026/
├── .env                           # Config backend (ports, chemins)
├── README.md
├── docs/
│   ├── architecture.md            # Architecture technique complète
│   ├── api.md                     # Référence de tous les endpoints
│   └── mlflow.md                  # Guide suivi expériences MLflow
│
├── backend/
│   ├── requirements.txt           # Dépendances Python avec versions
│   ├── api/
│   │   ├── main.py                # Point d'entrée FastAPI + CORS
│   │   ├── routers/               # nn · glm · batch · comparison · interpretability
│   │   └── services/              # model_loader · nn_service · glm_service · shap_service
│   ├── src/
│   │   ├── models/                # Entraînement NN et GLM
│   │   ├── preprocessing/         # Pipelines de features
│   │   └── evaluation/            # Calcul des métriques
│   ├── data/                      # Données brutes et traitées (git-ignorées)
│   └── outputs/                   # Modèles et métriques (git-ignorés)
│
└── frontend/
    ├── .env.local                  # NEXT_PUBLIC_API_URL
    ├── package.json
    └── app/
        ├── page.tsx                # Dashboard
        ├── nn/                     # Info + métriques + courbes training NN
        ├── glm/                    # Info + coefficients + calibration + Gini GLM
        ├── comparison/             # NN vs GLM côte à côte
        ├── batch/                  # Prédiction batch interactive
        └── interpretability/       # Odds Ratios GLM + SHAP NN
```

---

## Endpoints API principaux

| Endpoint                              | Description                              |
|---------------------------------------|------------------------------------------|
| `GET /health`                         | Statut de l'API et des modèles           |
| `GET /nn/metrics`                     | MAE, RMSE, R², MAPE, Gini               |
| `GET /nn/history`                     | Courbes loss / MAE par époque            |
| `GET /glm/coefficients`               | Coefficients + IC + p-values             |
| `GET /glm/calibration`                | Calibration décile par décile            |
| `GET /glm/gini`                       | Gini décroissant                         |
| `GET /comparison`                     | NN vs GLM côte à côte                    |
| `GET /batch/predict?n=100&seed=42`    | Prédictions batch NN + GLM               |
| `POST /interpretability/nn/shap`      | Valeurs SHAP pour le NN                  |
| `GET /interpretability/glm/odds_ratios` | Multiplicateurs de prime GLM           |

Documentation complète → [`docs/api.md`](docs/api.md)

---

## Pages du dashboard

| URL                  | Contenu                                               |
|----------------------|-------------------------------------------------------|
| `/`                  | Dashboard — statuts, métriques clés, liens rapides    |
| `/nn`                | NN — architecture, métriques, courbes d'entraînement  |
| `/glm`               | GLM — coefficients, calibration, Gini, segments       |
| `/comparison`        | Comparaison NN vs GLM (R², Gini, données brutes)      |
| `/batch`             | Batch prédiction — sliders n/seed, table, scatter     |
| `/interpretability`  | Odds Ratios GLM + SHAP NN interactif                  |

---

## Technologies

**Backend** : Python 3.12 · FastAPI · TensorFlow 2.16 / Keras 3 · Statsmodels · SHAP · MLflow · Pandas

**Frontend** : Next.js 14 · TypeScript · Tailwind CSS · Recharts · Lucide React

---

## Documentation

| Document                                        | Contenu                               |
|-------------------------------------------------|---------------------------------------|
| [`docs/architecture.md`](docs/architecture.md) | Architecture, stack, flux de données  |
| [`docs/api.md`](docs/api.md)                   | Référence complète des endpoints API  |
| [`docs/mlflow.md`](docs/mlflow.md)             | Guide suivi d'expériences MLflow      |
| `http://localhost:8000/docs`                   | Swagger UI (API interactive en live)  |
