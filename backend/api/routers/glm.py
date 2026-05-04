"""
Endpoints GLM :
  GET  /glm/info               — architecture + infos modèle
  GET  /glm/metrics            — métriques test
  GET  /glm/coefficients       — coefficients, std_err, p-value, IC
  GET  /glm/calibration        — calibration par décile
  GET  /glm/financial_balance  — équilibre financier
  GET  /glm/segment_validation — validation par tranche d'âge
  GET  /glm/gini               — Gini décroissant
"""

from fastapi import APIRouter
from api.services.model_loader import store

router = APIRouter(prefix="/glm", tags=["GLM Tweedie"])


@router.get("/info")
def glm_info():
    return store.glm_model_info


@router.get("/metrics")
def glm_metrics():
    return store.glm_metrics


@router.get("/coefficients")
def glm_coefficients():
    return store.glm_coefs


@router.get("/calibration")
def glm_calibration():
    return store.glm_calibration


@router.get("/financial_balance")
def glm_financial_balance():
    return store.glm_financial


@router.get("/segment_validation")
def glm_segment_validation():
    return store.glm_segments


@router.get("/gini")
def glm_gini():
    return store.glm_gini
