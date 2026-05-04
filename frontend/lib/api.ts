import type {
  HealthResponse,
  NNModelInfo, NNMetrics, NNHistory,
  GLMModelInfo, GLMMetrics, GLMCoefficient,
  GLMCalibrationPoint, GLMFinancialBalance, GLMSegment, GLMGini,
  ComparisonResponse,
  BatchResponse,
  OddsRatioItem, ShapResponse,
} from "./types";

const BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

async function get<T>(path: string): Promise<T> {
  const res = await fetch(`${BASE}${path}`, { cache: "no-store" });
  if (!res.ok) throw new Error(`API ${path} → ${res.status} ${res.statusText}`);
  return res.json() as Promise<T>;
}

async function post<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    cache: "no-store",
  });
  if (!res.ok) throw new Error(`API ${path} → ${res.status} ${res.statusText}`);
  return res.json() as Promise<T>;
}

// ── Health ────────────────────────────────────────────────────────────────────
export const fetchHealth    = () => get<HealthResponse>("/health");
export const fetchRoot      = () => get<HealthResponse>("/");

// ── NN ────────────────────────────────────────────────────────────────────────
export const fetchNNInfo    = () => get<NNModelInfo>("/nn/info");
export const fetchNNMetrics = () => get<NNMetrics>("/nn/metrics");
export const fetchNNHistory = () => get<NNHistory>("/nn/history");

// ── GLM ───────────────────────────────────────────────────────────────────────
export const fetchGLMInfo         = () => get<GLMModelInfo>("/glm/info");
export const fetchGLMMetrics      = () => get<GLMMetrics>("/glm/metrics");
export const fetchGLMCoefficients = () => get<GLMCoefficient[]>("/glm/coefficients");
export const fetchGLMCalibration  = () => get<GLMCalibrationPoint[]>("/glm/calibration");
export const fetchGLMFinancial    = () => get<GLMFinancialBalance>("/glm/financial_balance");
export const fetchGLMSegments     = () => get<GLMSegment[]>("/glm/segment_validation");
export const fetchGLMGini         = () => get<GLMGini>("/glm/gini");

// ── Comparison ────────────────────────────────────────────────────────────────
export const fetchComparison = () => get<ComparisonResponse>("/comparison");

// ── Batch ─────────────────────────────────────────────────────────────────────
export const fetchBatch = (n: number, seed: number) =>
  get<BatchResponse>(`/batch/predict?n=${n}&seed=${seed}`);

// ── Interpretability ─────────────────────────────────────────────────────────
export const fetchGLMOddsRatios = () =>
  get<OddsRatioItem[]>("/interpretability/glm/odds_ratios");

export const fetchSHAP = (n: number, seed: number, nsamples: number) =>
  post<ShapResponse>("/interpretability/nn/shap", { n, seed, nsamples });
