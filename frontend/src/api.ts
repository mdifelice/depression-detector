import axios from "axios";

const api = axios.create({
  baseURL: import.meta.env.VITE_API_URL || "",
  withCredentials: true,
});

export interface User {
  id: number;
  email: string;
  name: string;
  picture: string;
  role: string | null;
  /** "resource:action", e.g. "models:predict"; "*:*" = everything (admin) */
  permissions: string[];
}

export interface AuthConfig {
  dev_login: boolean;
  dev_users: { email: string; role: string }[];
}

export interface DatasetInfo {
  id: string;
  filename: string;
  uploaded_at: string;
  uploaded_by: string;
  configured: boolean;
  trained: boolean;
}

export interface CategoricalColumnConfig {
  order: string[];
  ordinal: boolean;
}

export interface DatasetMetadata {
  id: string;
  filename: string;
  ignore_columns: string[];
  nullable_columns: string[];
  target_column: string | null;
  positive_values: string[];
  categorical_columns: Record<string, CategoricalColumnConfig>;
  multi_value_columns: string[];
  uploaded_at: string;
  uploaded_by: string;
}

export interface DatasetMetadataUpdate {
  ignore_columns?: string[];
  nullable_columns?: string[];
  target_column?: string | null;
  positive_values?: string[];
  categorical_columns?: Record<string, CategoricalColumnConfig>;
  multi_value_columns?: string[];
}

export interface DatasetColumnsResponse {
  columns: string[];
  sample: string[][];
  unique_value_counts: number[];
  null_counts: number[];
  row_count: number;
}

export interface ModelConfig {
  constructor_params: Record<string, unknown>;
  param_grid: Record<string, unknown> | unknown[];
}

export interface TrainingSettings {
  tune: boolean;
  cross_validation_folds: number;
  cross_validation_tune_folds: number;
  scaling_type: string;
  use_sampling: boolean;
  oversampling_threshold: number | null;
  test_ratio: number;
  turbo: boolean;
  random_seed: number;
  tune_iterations: number;
  timeout: number;
  row_acceptance_threshold: number;
  column_acceptance_threshold: number;
  max_ohe_unique_values: number;
  max_sortable_values: number;
  correlation_acceptance_threshold: number;
  use_shap: boolean;
  use_lime: boolean;
  use_anchor: boolean;
  selected_models: string[];
  models: Record<string, ModelConfig>;
}

export interface TrainingSettingsUpdate {
  tune?: boolean;
  cross_validation_folds?: number;
  cross_validation_tune_folds?: number;
  scaling_type?: string;
  use_sampling?: boolean;
  oversampling_threshold?: number | null;
  test_ratio?: number;
  turbo?: boolean;
  random_seed?: number;
  tune_iterations?: number;
  timeout?: number;
  row_acceptance_threshold?: number;
  column_acceptance_threshold?: number;
  max_ohe_unique_values?: number;
  max_sortable_values?: number;
  correlation_acceptance_threshold?: number;
  use_shap?: boolean;
  use_lime?: boolean;
  use_anchor?: boolean;
  selected_models?: string[];
  models?: Record<string, ModelConfig>;
}

export interface JobStatus {
  dataset_id: string;
  status: string;
  progress: number;
  current_step: string;
  started_at: string;
  completed_at: string | null;
  error: string | null;
}

export interface ModelResult {
  model_name: string;
  model_path?: string;
  f1?: number | null;
  accuracy?: number | null;
  precision?: number | null;
  recall?: number | null;
  specificity?: number | null;
  auc?: number | null;
  ks?: number | null;
  lift_at_10?: number | null;
  train_time?: number | null;
  is_best: boolean;
  roc_chart?: string | null;
  confusion_matrix_chart?: string | null;
  error?: string | null;
}

export interface SavedModelInfo {
  dataset_id: string;
  filename: string;
  model_name: string;
  metrics: {
    f1: number;
    accuracy: number;
    precision: number;
    recall: number;
    auc: number;
    specificity?: number;
    ks?: number;
    lift_at_10?: number;
    train_time?: number;
  };
  has_explanation: boolean;
}

export interface ModelSchemaField {
  name: string;
  type: string;
  options: string[];
  required: boolean;
  min?: number | null;
  max?: number | null;
}

export interface PredictionResponse {
  prediction: number;
  probability: number | null;
  label: string;
  explain_methods: string[];
}

export interface GlobalImportance {
  feature: string;
  mean_abs_shap: number;
  mean_shap: number;
}

export interface ExplanationData {
  model_name?: string | null;
  explainer?: string;
  generated_at?: string;
  n_explained?: number;
  feature_names: string[];
  base_value: number;
  global_importance?: GlobalImportance[];
  top_feature?: string;
  shap_values: number[][];
  feature_values: number[][];
  sample_indices: (number | string)[];
  predicted_labels: number[];
  proba_positive: (number | null)[];
  charts: string[];
  error?: string;
}

export interface LimeFeature {
  rule: string;
  feature: string;
  value: number;
  weight: number;
}

export interface LimeExplanation {
  mode?: "classification" | "regression";
  features?: LimeFeature[];
  intercept?: number;
  local_pred?: number;
  score?: number;
  predict_proba?: number[];
  seconds?: number;
  error?: string;
}

export interface AnchorExplanation {
  prediction?: number;
  anchor?: string[];
  precision?: number;
  coverage?: number;
  threshold?: number;
  seconds?: number;
  error?: string;
}

export interface PredictionExplanation {
  methods: string[];
  instance: { feature: string; value: number }[];
  legend: Record<string, Record<string, string>>;
  /** one-hot column -> original column and value (absent on older backends) */
  one_hot?: Record<string, { column: string; value: string }>;
  lime?: LimeExplanation;
  anchor?: AnchorExplanation;
}

export interface ColumnValuesResponse {
  column: string;
  unique_values: string[];
}

export interface SampleRowsResponse {
  columns: string[];
  rows: Record<string, string | number>[];
}

export interface ManagedUser {
  id: number;
  email: string;
  name: string;
  picture: string;
  role: string | null;
  is_active: boolean;
  created_at: string | null;
  last_login_at: string | null;
}

export const authApi = {
  loginWithToken: (token: string) =>
    api.post<User>("/auth/login-token", { token }),

  logout: () => api.post("/auth/logout"),

  me: () => api.get<User>("/auth/me"),

  config: () => api.get<AuthConfig>("/auth/config"),

  /** Dev only (backend DEV_LOGIN=true): log in as a sample user without Google. */
  devLogin: (email: string) => api.post<User>("/auth/dev-login", { email }),
};

export const datasetsApi = {
  list: () => api.get<DatasetInfo[]>("/datasets"),

  get: (id: string) => api.get<DatasetMetadata>(`/datasets/${id}`),

  getColumns: (id: string) =>
    api.get<DatasetColumnsResponse>(`/datasets/${id}/columns`),

  getColumnValues: (id: string, column: string) =>
    api.get<ColumnValuesResponse>(`/datasets/${id}/columns/${encodeURIComponent(column)}/values`),

  upload: (file: File) => {
    const formData = new FormData();
    formData.append("file", file);
    return api.post<DatasetInfo>("/datasets", formData, {
      headers: { "Content-Type": "multipart/form-data" },
    });
  },

  update: (id: string, data: DatasetMetadataUpdate) =>
    api.patch<DatasetMetadata>(`/datasets/${id}`, data),

  delete: (id: string) => api.delete(`/datasets/${id}`),

  getTraining: (id: string) =>
    api.get<TrainingSettings>(`/datasets/${id}/training`),

  getAvailableModels: (id: string) =>
    api.get<string[]>(`/datasets/${id}/training/models`),

  updateTraining: (id: string, data: TrainingSettingsUpdate) =>
    api.patch<TrainingSettings>(`/datasets/${id}/training`, data),

  startTraining: (id: string) =>
    api.post<JobStatus>(`/datasets/${id}/train`),

  getTrainingStatus: (id: string) =>
    api.get<JobStatus>(`/datasets/${id}/train/status`),

  getTrainingLogs: (id: string) =>
    api.get<{ logs: string[] }>(`/datasets/${id}/train/logs`),

  getTrainingResults: (id: string) =>
    api.get<{ results: ModelResult[] }>(`/datasets/${id}/train/results`),

  getTrainingCharts: (id: string) =>
    api.get<{ charts: string[] }>(`/datasets/${id}/train/charts`),
};

export const modelsApi = {
  list: () => api.get<SavedModelInfo[]>("/models"),

  get: (id: string) => api.get<SavedModelInfo>(`/models/${id}`),

  getSchema: (id: string) => api.get<{ fields: ModelSchemaField[]; target_column: string | null }>(`/models/${id}/schema`),

  predict: (id: string, values: Record<string, string>) =>
    api.post<PredictionResponse>(`/models/${id}/predict`, { values }),

  getExplanation: (id: string) =>
    api.get<ExplanationData>(`/models/${id}/explanation`),

  explainPrediction: (id: string, values: Record<string, string>) =>
    api.post<PredictionExplanation>(`/models/${id}/explain-prediction`, { values }),

  getPredictionLogs: (id: string) =>
    api.get<{ logs: Record<string, unknown>[] }>(`/models/${id}/prediction-logs`),

  getSampleRows: (
    id: string,
    params: { n?: number; random?: boolean } = {}
  ) =>
    api.get<SampleRowsResponse>(`/models/${id}/sample-rows`, {
      params: { n: params.n ?? 50, random: params.random ?? false },
    }),

  delete: (id: string) => api.delete(`/models/${id}`),
};

/** Admin only. */
export const usersApi = {
  list: () => api.get<ManagedUser[]>("/users"),

  /** role -> its permissions, e.g. { doctor: ["models:predict", ...] } */
  roles: () => api.get<Record<string, string[]>>("/users/roles"),

  create: (data: { email: string; role: string; name?: string }) =>
    api.post<ManagedUser>("/users", data),

  update: (id: number, data: { role?: string; is_active?: boolean }) =>
    api.patch<ManagedUser>(`/users/${id}`, data),

  delete: (id: number) => api.delete(`/users/${id}`),
};

/** The backend's error message ({detail}) or a fallback. */
export function apiError(err: unknown, fallback: string): string {
  const detail = (err as { response?: { data?: { detail?: unknown } } }).response?.data?.detail;
  return typeof detail === "string" ? detail : fallback;
}

export default api;