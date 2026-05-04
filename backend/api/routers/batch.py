"""
Batch prediction :
  POST /batch/predict  — tire n lignes du dataset, prédit NN + GLM, retourne métriques
  GET  /batch/predict  — même chose avec paramètres query string
"""

from fastapi import APIRouter, Query
from pydantic import BaseModel

router = APIRouter(prefix="/batch", tags=["Batch Prédiction"])


class BatchRequest(BaseModel):
    n: int = 100
    seed: int = 42


@router.post("/predict")
def batch_predict_post(req: BatchRequest):
    return _run(req.n, req.seed)


@router.get("/predict")
def batch_predict_get(
    n: int = Query(default=100, ge=1, le=5000, description="Nombre de lignes à tirer"),
    seed: int = Query(default=42, description="Graine aléatoire"),
):
    return _run(n, seed)


def _run(n: int, seed: int) -> dict:
    from api.services import nn_service, glm_service

    nn_result  = nn_service.sample_and_predict(n=n, seed=seed)
    glm_result = glm_service.sample_and_predict(n=n, seed=seed)

    return {
        "n_requested": n,
        "seed":        seed,
        "nn":  {
            "n_samples":   len(nn_result["predictions"]),
            "predictions": nn_result["predictions"],
            "metrics":     nn_result.get("metrics"),
        },
        "glm": {
            "n_samples":   len(glm_result["predictions"]),
            "predictions": glm_result["predictions"],
            "y_true":      glm_result.get("y_true"),
            "metrics":     glm_result.get("metrics"),
        },
    }
