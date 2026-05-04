"""
Endpoint comparaison :
  GET  /comparison — NN vs GLM côte à côte
"""

from fastapi import APIRouter
from api.services.model_loader import store

router = APIRouter(prefix="/comparison", tags=["Comparaison"])


@router.get("")
def comparison():
    return store.comparison
