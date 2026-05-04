// ── Health ────────────────────────────────────────────────────────────────────
export interface HealthResponse {
  status: string;
  models_loaded: boolean;
  endpoints?: string[];
}

// ── NN ────────────────────────────────────────────────────────────────────────
export interface NNModelInfo {
  name: string;
  task: string;
  input_features: number;
  output: string;
  architecture?: { layers: LayerInfo[] };
  total_params?: number;
  trainable_params?: number;
  [key: string]: unknown;
}

export interface LayerInfo {
  name: string;
  type: string;
  units?: number;
  activation?: string;
  params?: number;
}

export interface NNMetrics {
  mae?: number;
  rmse?: number;
  r2?: number;
  mape?: number;
  [key: string]: unknown;
}

export interface NNHistoryPoint {
  epoch: number;
  loss: number;
  val_loss?: number;
  mae?: number;
  val_mae?: number;
  [key: string]: unknown;
}

export type NNHistory = NNHistoryPoint[] | Record<string, number[]>;

// ── GLM ───────────────────────────────────────────────────────────────────────
export interface GLMModelInfo {
  name: string;
  family: string;
  link: string;
  [key: string]: unknown;
}

export interface GLMMetrics {
  deviance?: number;
  gini?: number;
  gini_decroissant?: number;
  mae?: number;
  rmse?: number;
  r2?: number;
  mape_sinistres?: number;
  prime_pure_moyenne_reelle?: number;
  prime_pure_moyenne_predite?: number;
  pct_zero_claims?: number;
  [key: string]: unknown;
}

export interface GLMCoefficient {
  feature: string;
  coefficient: number;
  std_err?: number;
  p_value?: number;
  ci_lower?: number;
  ci_upper?: number;
  exp_coefficient?: number;
  [key: string]: unknown;
}

export interface GLMCalibrationPoint {
  decile?: number;
  observed?: number;
  predicted?: number;
  y_true?: number;   // actual CSV column name
  y_pred?: number;   // actual CSV column name
  [key: string]: unknown;
}

export interface GLMFinancialBalance {
  total_observed?: number;
  total_predicted?: number;
  balance_ratio?: number;
  [key: string]: unknown;
}

export interface GLMSegment {
  segment?: string;
  age_group?: string;
  observed?: number;
  predicted?: number;
  n?: number;
  [key: string]: unknown;
}

export interface GLMGini {
  gini?: number;
  gini_decroissant?: number;  // actual key returned by /glm/gini
  lorenz_curve?: Array<{ x: number; y: number }>;
  [key: string]: unknown;
}

// ── Comparison ────────────────────────────────────────────────────────────────
export interface ComparisonResponse {
  nn?: Record<string, unknown>;
  glm?: Record<string, unknown>;
  [key: string]: unknown;
}

// ── Batch ─────────────────────────────────────────────────────────────────────
export interface BatchPrediction {
  y_true?: number;
  nn_pred?: number;
  glm_pred?: number;
  [key: string]: unknown;
}

export interface BatchMetrics {
  mae?: number;
  rmse?: number;
  r2?: number;
  [key: string]: unknown;
}

export interface BatchResponse {
  n_requested: number;
  seed: number;
  nn: {
    n_samples: number;
    predictions: number[];
    metrics?: BatchMetrics;
  };
  glm: {
    n_samples: number;
    predictions: number[];
    y_true?: number[];
    metrics?: BatchMetrics;
  };
}

// ── Interpretability ─────────────────────────────────────────────────────────
export interface OddsRatioItem extends GLMCoefficient {
  exp_coefficient: number;
}

export interface ShapResponse {
  features?: string[];
  mean_abs_shap?: Record<string, number>;
  shap_values?: number[][];
  [key: string]: unknown;
}
