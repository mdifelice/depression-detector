import { useState, useEffect, useRef } from "react";
import axios from "axios";
import { useParams } from "react-router-dom";
import { useTranslation } from "react-i18next";
import {
  modelsApi,
  type ModelSchemaField,
  type PredictionExplanation,
  type PredictionResponse,
} from "../api";
import InstanceExplanation from "../components/InstanceExplanation";
import Tooltip from "../components/Tooltip";
import PageHeader from "../components/PageHeader";

function errorDetail(err: unknown, fallback: string): string {
  if (axios.isAxiosError(err)) {
    const detail = err.response?.data?.detail;
    return typeof detail === "string" ? detail : err.message;
  }
  return err instanceof Error ? err.message : fallback;
}

export default function Predict() {
  const { id } = useParams<{ id: string }>();
  const { t, i18n } = useTranslation();

  const [fields, setFields] = useState<ModelSchemaField[]>([]);
  const [values, setValues] = useState<Record<string, string>>({});
  const [loading, setLoading] = useState(true);
  const [predicting, setPredicting] = useState(false);
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [explanation, setExplanation] = useState<PredictionExplanation | null>(null);
  const [explaining, setExplaining] = useState(false);
  const [explainError, setExplainError] = useState("");
  const explainRequest = useRef(0);
  const [error, setError] = useState("");
  const [browseOpen, setBrowseOpen] = useState(false);
  const [browseRows, setBrowseRows] = useState<Record<string, string | number>[]>([]);
  const [browseLoading, setBrowseLoading] = useState(false);
  const [browseColumns, setBrowseColumns] = useState<string[]>([]);
  const [prefillingRandom, setPrefillingRandom] = useState(false);
  const [modelInfo, setModelInfo] = useState<{ filename: string; model_name: string } | null>(null);

  useEffect(() => {
    if (!id) return;
    modelsApi.get(id).then((res) => setModelInfo(res.data)).catch(() => {});
  }, [id]);

  useEffect(() => {
    if (!id) return;
    modelsApi
      .getSchema(id)
      .then((res) => {
        setFields(res.data.fields);
        const initial: Record<string, string> = {};
        res.data.fields.forEach((f) => {
          initial[f.name] = "";
        });
        setValues(initial);
      })
      .finally(() => setLoading(false));
  }, [id]);

  // Inputs changed: drop the previous result and ignore any explanation still loading.
  const resetResult = () => {
    explainRequest.current++;
    setPrediction(null);
    setExplanation(null);
    setExplaining(false);
    setExplainError("");
  };

  const applyRow = (record: Record<string, string | number>) => {
    setValues((prev) => {
      const next = { ...prev };
      for (const key of Object.keys(record)) {
        if (key in next) next[key] = String(record[key]);
      }
      return next;
    });
    resetResult();
  };

  const handleRandom = async () => {
    if (!id) return;
    setPrefillingRandom(true);
    try {
      const res = await modelsApi.getSampleRows(id, { n: 1, random: true });
      if (res.data.rows.length > 0) applyRow(res.data.rows[0]);
    } catch {
      setError(t("predict.randomFail"));
    } finally {
      setPrefillingRandom(false);
    }
  };

  const openBrowse = async () => {
    if (!id) return;
    setBrowseOpen(true);
    setBrowseLoading(true);
    try {
      const res = await modelsApi.getSampleRows(id, { n: 100 });
      setBrowseColumns(res.data.columns);
      setBrowseRows(res.data.rows);
    } catch {
      setBrowseRows([]);
    } finally {
      setBrowseLoading(false);
    }
  };

  const handleChange = (name: string, value: string) => {
    setValues((prev) => ({ ...prev, [name]: value }));
    resetResult();
  };

  // LIME and Anchor take a few seconds, so they load after the prediction is shown.
  const loadExplanation = async (submitted: Record<string, string>) => {
    if (!id) return;
    const request = ++explainRequest.current;
    setExplaining(true);
    setExplanation(null);
    setExplainError("");
    try {
      const res = await modelsApi.explainPrediction(id, submitted);
      if (request === explainRequest.current) setExplanation(res.data);
    } catch (err: unknown) {
      if (request === explainRequest.current) {
        setExplainError(errorDetail(err, t("predict.explainFail")));
      }
    } finally {
      if (request === explainRequest.current) setExplaining(false);
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!id) return;
    setPredicting(true);
    setError("");
    resetResult();
    try {
      const res = await modelsApi.predict(id, values);
      setPrediction(res.data);
      if (res.data.explain_methods?.length) loadExplanation(values);
    } catch (err: unknown) {
      setError(errorDetail(err, t("predict.fail")));
    } finally {
      setPredicting(false);
    }
  };

  if (loading) return <p>{t("common.loading")}</p>;

  const pct = (p: number) =>
    (p * 100).toLocaleString(i18n.language, { maximumFractionDigits: 1 });
  // probability is always P(positive); the badge shows the confidence in the predicted class.
  // Badge built here (not from the backend's English `label`) so it follows the UI language:
  // the predicted class and the model's confidence in it.
  const isPositive = prediction?.prediction === 1;
  let badgeText = "";
  if (prediction) {
    const cls = isPositive ? t("predict.positive") : t("predict.negative");
    const p = prediction.probability;
    badgeText = p == null ? cls : `${cls} (${pct(isPositive ? p : 1 - p)}%)`;
  }
  let badgeTip = "";
  if (prediction) {
    if (prediction.probability == null) {
      badgeTip = t("predict.tipBadgeNoProba");
    } else if (prediction.prediction === 1) {
      badgeTip = t("predict.tipBadgePositive", { value: pct(prediction.probability) });
    } else {
      badgeTip = t("predict.tipBadgeNegative", {
        value: pct(1 - prediction.probability),
        positive: pct(prediction.probability),
      });
    }
  }

  return (
    <div className="predict-page">
      <PageHeader
        title={t("predict.title")}
        subtitle={modelInfo ? `${modelInfo.filename} · ${modelInfo.model_name}` : undefined}
        crumbs={[
          { label: t("hub.models"), to: "/trained-models" },
          { label: modelInfo?.filename ?? "…" },
          { label: t("models.predict") },
        ]}
        back="/trained-models"
      />

      <main>
        <form onSubmit={handleSubmit}>
          <div className="prefill-actions">
            <span className="prefill-label">{t("predict.prefill")}</span>
            <button
              type="button"
              onClick={handleRandom}
              disabled={prefillingRandom}
            >
              {prefillingRandom ? t("common.loading") : t("predict.randomRecord")}
            </button>
            <button type="button" onClick={openBrowse}>
              {t("predict.browseRecords")}
            </button>
          </div>

          <div className="form-grid">
            {fields.map((field) => (
              <label key={field.name}>
                <span title={field.name}>
                  {field.name} {field.required ? "*" : ""}
                </span>
                {field.type === "select" ? (
                  <select
                    value={values[field.name] || ""}
                    onChange={(e) => handleChange(field.name, e.target.value)}
                  >
                    <option value="">{t("predict.select")}</option>
                    {field.options.map((opt) => (
                      <option key={opt} value={opt}>
                        {opt}
                      </option>
                    ))}
                  </select>
                ) : field.type === "number" ? (
                  <>
                    <input
                      type="number"
                      step="any"
                      value={values[field.name] || ""}
                      onChange={(e) => handleChange(field.name, e.target.value)}
                    />
                    {field.min != null && field.max != null && (
                      <span className="field-guide">
                        {t("predict.range", { min: field.min, max: field.max })}
                      </span>
                    )}
                  </>
                ) : field.type === "date" ? (
                  <input
                    type="date"
                    value={values[field.name] || ""}
                    onChange={(e) => handleChange(field.name, e.target.value)}
                  />
                ) : field.type === "multi" ? (
                  <>
                    <input
                      type="text"
                      value={values[field.name] || ""}
                      placeholder={t("predict.commaSeparated")}
                      onChange={(e) => handleChange(field.name, e.target.value)}
                    />
                    {field.options.length > 0 && (
                      <span className="field-guide">
                        {t("predict.possibleValues", { values: field.options.join(", ") })}
                      </span>
                    )}
                  </>
                ) : (
                  <>
                    <input
                      type="text"
                      value={values[field.name] || ""}
                      placeholder={t("predict.enterValue")}
                      onChange={(e) => handleChange(field.name, e.target.value)}
                    />
                    {field.options.length > 0 && (
                      <span className="field-guide">
                        {t("predict.possibleValues", { values: field.options.join(", ") })}
                      </span>
                    )}
                  </>
                )}
              </label>
            ))}
          </div>

          <section className="actions">
            <button type="submit" disabled={predicting}>
              {predicting ? t("predict.predicting") : t("predict.predict")}
            </button>
          </section>
        </form>

        {error && <p className="error-text">{error}</p>}

        {prediction && (
          <section className="prediction-result">
            <h2>{t("predict.result")}</h2>
            <div className="prediction-card">
              <Tooltip content={badgeTip}>
                <span className={`prediction-badge ${isPositive ? "badge-positive" : "badge-negative"}`}>
                  {badgeText.toUpperCase()}
                </span>
              </Tooltip>
              <p>
                <Tooltip content={t("predict.tipPredictionValue")}>
                  {t("predict.predictionValue", {
                    value: prediction.prediction === 1 ? t("predict.positive") : t("predict.negative"),
                  })}
                </Tooltip>
              </p>
              {prediction.probability != null && (
                <p>
                  <Tooltip
                    content={t("predict.tipProbability", {
                      value: pct(prediction.probability),
                    })}
                  >
                    {t("predict.probability", { value: prediction.probability.toFixed(4) })}
                  </Tooltip>
                </p>
              )}
              <div className="prediction-meaning">
                <h3>{t("predict.whatItMeans")}</h3>
                <p>{badgeTip}</p>
              </div>
            </div>
          </section>
        )}

        {prediction && (explaining || explanation || explainError) && (
          <InstanceExplanation
            explanation={explanation}
            loading={explaining}
            error={explainError}
          />
        )}
      </main>

      {browseOpen && (
        <div className="modal-overlay" onClick={() => setBrowseOpen(false)}>
          <div className="modal" onClick={(e) => e.stopPropagation()}>
            <h2>{t("predict.browseTitle")}</h2>
            {browseLoading ? (
              <p>{t("predict.loadingRecords")}</p>
            ) : browseRows.length === 0 ? (
              <p>{t("predict.noRecords")}</p>
            ) : (
              <div className="browse-table-scroll">
                <table className="browse-table">
                  <thead>
                    <tr>
                      {browseColumns.map((c) => (
                        <th key={c} title={c}>{c}</th>
                      ))}
                      <th />
                    </tr>
                  </thead>
                  <tbody>
                    {browseRows.map((row, i) => (
                      <tr key={i}>
                        {browseColumns.map((c) => (
                          <td key={c} title={String(row[c] ?? "")}>
                            {String(row[c] ?? "")}
                          </td>
                        ))}
                        <td>
                          <button
                            type="button"
                            onClick={() => {
                              applyRow(row);
                              setBrowseOpen(false);
                            }}
                          >
                            {t("predict.use")}
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            <div className="modal-actions">
              <button type="button" onClick={() => setBrowseOpen(false)}>
                {t("common.close")}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}