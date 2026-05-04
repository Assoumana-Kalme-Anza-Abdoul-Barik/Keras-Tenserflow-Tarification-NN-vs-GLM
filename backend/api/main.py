"""
main.py — Point d'entrée FastAPI pour la démo DMA 2026.

Lancement (depuis backend/) :
  uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

Docs interactives :
  http://localhost:8000/docs
  http://localhost:8000/redoc
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.services.model_loader import store
from api.routers import nn, glm, comparison, batch, interpretability


@asynccontextmanager
async def lifespan(app: FastAPI):
    store.load()
    yield


app = FastAPI(
    title="DMA 2026 — Auto Insurance Pricing API",
    description=(
        "API de démonstration — Tarification automobile\n\n"
        "Deux modèles disponibles :\n"
        "- **NN** : réseau de neurones, prédiction directe de la prime brute (€)\n"
        "- **GLM Tweedie** : prime pure (€/exposition)\n\n"
        "Fonctionnalités : présentation des modèles, comparaison, batch prédiction, interprétabilité (SHAP + GLM coefs)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(nn.router)
app.include_router(glm.router)
app.include_router(comparison.router)
app.include_router(batch.router)
app.include_router(interpretability.router)


@app.get("/", tags=["Health"])
def root():
    return {
        "status": "ok",
        "models_loaded": store.is_ready(),
        "endpoints": [
            "/nn/info", "/nn/metrics", "/nn/history",
            "/glm/info", "/glm/metrics", "/glm/coefficients",
            "/glm/calibration", "/glm/financial_balance",
            "/glm/segment_validation", "/glm/gini",
            "/comparison",
            "/batch/predict",
            "/interpretability/glm/coefficients",
            "/interpretability/glm/odds_ratios",
            "/interpretability/nn/shap",
            "/docs",
        ],
    }


@app.get("/health", tags=["Health"])
def health():
    return {"status": "ok", "models_loaded": store.is_ready()}
