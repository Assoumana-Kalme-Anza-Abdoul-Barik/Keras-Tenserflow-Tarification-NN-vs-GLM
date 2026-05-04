"""
Interprétabilité :
  GET  /interpretability/glm/coefficients  — alias lisible des coefficients GLM
  POST /interpretability/nn/shap           — valeurs SHAP pour un batch tiré du test
  GET  /interpretability/nn/shap           — idem via query params
"""

from fastapi import APIRouter, Query
from pydantic import BaseModel

router = APIRouter(prefix="/interpretability", tags=["Interprétabilité"])


# ── GLM ───────────────────────────────────────────────────────────────────────

@router.get("/glm/coefficients")
def glm_coef_interpretability():
    """Coefficients triés par valeur absolue décroissante (impact relatif)."""
    from api.services.model_loader import store
    coefs = sorted(
        store.glm_coefs,
        key=lambda c: abs(c.get("coefficient", 0)),
        reverse=True,
    )
    return {"note": "Triés par |coefficient| décroissant", "coefficients": coefs}


@router.get("/glm/odds_ratios")
def glm_odds_ratios():
    """Exp(coefficient) = multiplicateur de prime pure pour chaque variable."""
    import math
    from api.services.model_loader import store
    result = []
    for c in store.glm_coefs:
        coef = c.get("coefficient", 0)
        try:
            exp_coef = math.exp(coef)
        except OverflowError:
            exp_coef = float("inf")
        result.append({**c, "exp_coefficient": round(exp_coef, 6)})
    return sorted(result, key=lambda r: abs(r["exp_coefficient"] - 1), reverse=True)


# ── NN — SHAP ────────────────────────────────────────────────────────────────

class ShapRequest(BaseModel):
    n: int = 20
    seed: int = 42
    nsamples: int = 100


@router.post("/nn/shap")
def nn_shap_post(req: ShapRequest):
    return _run_shap(req.n, req.seed, req.nsamples)


@router.get("/nn/shap")
def nn_shap_get(
    n: int = Query(default=20, ge=1, le=200),
    seed: int = Query(default=42),
    nsamples: int = Query(default=100, ge=10, le=500,
                          description="Nombre de permutations SHAP (temps ∝ nsamples)"),
):
    return _run_shap(n, seed, nsamples)


def _run_shap(n: int, seed: int, nsamples: int) -> dict:
    from api.services.shap_service import compute_shap_for_sample
    return compute_shap_for_sample(n=n, seed=seed, nsamples=nsamples)
