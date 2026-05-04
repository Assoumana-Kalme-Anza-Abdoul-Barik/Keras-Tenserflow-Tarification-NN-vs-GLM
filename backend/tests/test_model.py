"""
Tests unitaires — modèles NN et GLM
"""

import sys
from pathlib import Path
import numpy as np
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))


# ── Tests NN ──────────────────────────────────────────────────────────────────

class TestModelNN:
    def test_build_model_output_shape(self):
        from src.models.model_nn import build_model
        model = build_model(input_dim=28)
        assert model.output_shape == (None, 1)

    def test_build_model_positive_output(self):
        from src.models.model_nn import build_model
        model = build_model(input_dim=10)
        X = np.random.randn(5, 10).astype("float32")
        preds = model.predict(X, verbose=0).ravel()
        assert (preds >= 0).all(), "softplus doit garantir des sorties >= 0"

    def test_get_callbacks_returns_list(self):
        from src.models.model_nn import get_callbacks
        cbs = get_callbacks()
        assert isinstance(cbs, list)
        assert len(cbs) == 2

    def test_build_model_custom_units(self):
        from src.models.model_nn import build_model
        model = build_model(input_dim=15, units=[64, 32])
        assert model is not None


# ── Tests GLM ─────────────────────────────────────────────────────────────────

class TestModelGLM:
    def test_train_frequency_runs(self):
        import pandas as pd
        from src.models.model_glm import train_frequency

        rng = np.random.default_rng(42)
        n = 200
        X = pd.DataFrame(rng.standard_normal((n, 5)),
                         columns=[f"x{i}" for i in range(5)])
        y = pd.Series(rng.poisson(lam=0.2, size=n).astype(float))
        exp = pd.Series(rng.uniform(0.5, 1.0, size=n))

        model = train_frequency(X, y, exp)
        assert model is not None
        assert hasattr(model, "params")

    def test_train_severity_runs(self):
        import pandas as pd
        from src.models.model_glm import train_severity

        rng = np.random.default_rng(42)
        n = 100
        X = pd.DataFrame(rng.standard_normal((n, 5)),
                         columns=[f"x{i}" for i in range(5)])
        y = pd.Series(rng.gamma(shape=2, scale=500, size=n))

        model = train_severity(X, y)
        assert model is not None
        assert hasattr(model, "params")


# ── Tests métriques ───────────────────────────────────────────────────────────

class TestMetrics:
    def test_compute_metrics_keys(self):
        from src.evaluation.metrics import compute_metrics
        y_true = np.array([100., 200., 300.])
        y_pred = np.array([110., 190., 310.])
        m = compute_metrics(y_true, y_pred)
        assert {"mae", "rmse", "r2", "mape", "gini"} == set(m.keys())

    def test_perfect_prediction(self):
        from src.evaluation.metrics import compute_metrics
        y = np.array([100., 200., 300.])
        m = compute_metrics(y, y)
        assert m["mae"] == pytest.approx(0.0)
        assert m["r2"]  == pytest.approx(1.0)
