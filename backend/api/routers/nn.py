"""
Endpoints NN :
  GET  /nn/info       — architecture + infos modèle
  GET  /nn/metrics    — métriques test
  GET  /nn/history    — historique d'entraînement (loss / val_loss / mae / val_mae)
"""

from fastapi import APIRouter
from api.services.model_loader import store

router = APIRouter(prefix="/nn", tags=["Neural Network"])


@router.get("/info")
def nn_info():
    return store.nn_model_info


@router.get("/metrics")
def nn_metrics():
    return store.nn_metrics


@router.get("/history")
def nn_history():
    return store.nn_history
