import { useState, useEffect, useRef } from "react";
import { useParams, useNavigate } from "react-router-dom";
import { useTranslation } from "react-i18next";
import { modelsApi, assetUrl, type ModelSchemaField, type PredictionResponse, type RecordExplanation } from "../api";
import Layout from "../components/Layout";

const RANDOM_WORDS = ["alpha", "beta", "gamma", "delta", "sample", "value", "test", "demo"];

function randomInt(min: number, max: number): number {
  return Math.floor(Math.random() * (max - min + 1)) + min;
}

function randomValueFor(field: ModelSchemaField): string {
  if (field.type === "select") {
    if (field.options.length === 0) return "";
    return field.options[randomInt(0, field.options.length - 1)];
  }
  if (field.type === "number") {
    const min = field.min ?? 0;
    const max = field.max ?? 100;
    return (min + Math.random() * (max - min)).toFixed(2);
  }
  if (field.type === "date") {
    const start = new Date(1950, 0, 1).getTime();
    const end = new Date().getTime();
    const d = new Date(start + Math.random() * (end - start));
    return d.toISOString().slice(0, 10);
  }
  if (field.type === "multi") {
    if (field.options.length === 0) return "";
    const shuffled = [...field.options].sort(() => Math.random() - 0.5);
    const count = randomInt(1, shuffled.length);
    return shuffled.slice(0, count).join(", ");
  }
  if (field.options.length > 0) {
    return field.options[randomInt(0, field.options.length - 1)];
  }
  return RANDOM_WORDS[randomInt(0, RANDOM_WORDS.length - 1)];
}

function formatBase(v: number): string {
  return v >= 0 && v <= 1 ? `${(v * 100).toFixed(1)}%` : v.toFixed(3);
}

export default function Predict() {
  const { id } = useParams<{ id: string }>();
  const { t } = useTranslation();
  const navigate = useNavigate();

  const [fields, setFields] = useState<ModelSchemaField[]>([]);
  const [values, setValues] = useState<Record<string, string>>({});
  const [loading, setLoading] = useState(true);
  const [predicting, setPredicting] = useState(false);
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [error, setError] = useState("");
  const [browseOpen, setBrowseOpen] = useState(false);
  const [browseRows, setBrowseRows] = useState<Record<string, string | number>[]>([]);
  const [browseLoading, setBrowseLoading] = useState(false);
  const [browseColumns, setBrowseColumns] = useState<string[]>([]);
  const [prefillingRandom, setPrefillingRandom] = useState(false);
  const [missing, setMissing] = useState<string[]>([]);
  const resultRef = useRef<HTMLDivElement>(null);
  const explanationRef = useRef<HTMLDivElement>(null);
  const [explanation, setExplanation] = useState<RecordExplanation | null>(null);
  const [explaining, setExplaining] = useState(false);
  const [explainError, setExplainError] = useState<string | null>(null);

  useEffect(() => {
    if (!prediction || !resultRef.current) return;
    const rect = resultRef.current.getBoundingClientRect();
    const viewport = window.innerHeight;
    if (rect.top < 0 || rect.bottom > viewport) {
      resultRef.current.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }, [prediction]);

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

  const applyRow = (record: Record<string, string | number>) => {
    setValues((prev) => {
      const next = { ...prev };
      for (const key of Object.keys(record)) {
        if (key in next) next[key] = String(record[key]);
      }
      return next;
    });
    setPrediction(null);
    setExplanation(null);
    setExplainError(null);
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

  const handleRandomValues = async () => {
    if (!id) return;
    setPrefillingRandom(true);
    try {
      const res = await modelsApi.getSampleRows(id, { n: 200 });
      const rows = res.data.rows;
      const next: Record<string, string> = {};
      fields.forEach((f) => {
        const seen = new Set<string>();
        const vals: string[] = [];
        for (const r of rows) {
          const raw = r[f.name];
          const v = raw != null ? String(raw).trim() : "";
          if (v !== "" && !seen.has(v)) {
            seen.add(v);
            vals.push(v);
            if (vals.length >= 20) break;
          }
        }
        next[f.name] =
          vals.length > 0 ? vals[randomInt(0, vals.length - 1)] : randomValueFor(f);
      });
      setValues(next);
      setPrediction(null);
      setExplanation(null);
      setExplainError(null);
      setMissing([]);
    } catch {
      const next: Record<string, string> = {};
      fields.forEach((f) => {
        next[f.name] = randomValueFor(f);
      });
      setValues(next);
      setPrediction(null);
      setExplanation(null);
      setExplainError(null);
      setMissing([]);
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
    setPrediction(null);
    setExplanation(null);
    setExplainError(null);
    setMissing((prev) => prev.filter((f) => f !== name));
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!id) return;
    const missingFields = fields.filter(
      (f) => !String(values[f.name] ?? "").trim()
    );
    if (missingFields.length > 0) {
      setMissing(missingFields.map((f) => f.name));
      setError(t("predict.fillAll"));
      return;
    }
    setMissing([]);
    setPredicting(true);
    setError("");
    setExplanation(null);
    setExplainError(null);
    try {
      const res = await modelsApi.predict(id, values);
      setPrediction(res.data);
      setExplaining(true);
      try {
        const explRes = await modelsApi.explainRecord(id, values);
        setExplanation(explRes.data);
      } catch {
        setExplainError(t("predict.explainFail"));
      } finally {
        setExplaining(false);
      }
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : t("predict.fail"));
    } finally {
      setPredicting(false);
    }
  };

  if (loading)
    return (
      <Layout>
        <p>{t("common.loading")}</p>
      </Layout>
    );

  const recordRow = explanation?.shap_values[0];
  const recordContribs = (recordRow ?? [])
    .map((shap, j) => ({
      name: explanation?.feature_names[j] ?? `col-${j}`,
      shap,
      value: explanation?.feature_values[0]?.[j] ?? 0,
    }))
    .sort((a, b) => Math.abs(b.shap) - Math.abs(a.shap));
  const recordTotalAbs = recordContribs.reduce((s, c) => s + Math.abs(c.shap), 0);
  const recordPush = recordContribs.filter((c) => c.shap > 0).length;
  const recordPull = recordContribs.filter((c) => c.shap < 0).length;
  const recordTop = recordContribs.slice(0, 5);
  const recordMaxAbs = Math.max(...recordTop.map((c) => Math.abs(c.shap)), 1e-9);
  const recordTopShare =
    recordTotalAbs > 0
      ? (Math.abs(recordTop[0]?.shap ?? 0) / recordTotalAbs) * 100
      : 0;

  return (
    <Layout
      subtitle={t("predict.title")}
      actions={
        <button onClick={() => navigate(`/explain/${id}`)}>
          {t("predict.explainModel")}
        </button>
      }
    >
      <div className="predict-page">
        <div>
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
            <button type="button" onClick={handleRandomValues} disabled={prefillingRandom}>
              {t("predict.randomValues")}
            </button>
            <button type="button" onClick={openBrowse}>
              {t("predict.browseRecords")}
            </button>
          </div>

          <div className="form-grid">
            {fields.map((field) => (
              <label key={field.name} className={missing.includes(field.name) ? "field-invalid" : ""}>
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
          <section className="prediction-result" ref={resultRef}>
            <h2>{t("predict.result")}</h2>
            <div className="prediction-card">
              <span className={`prediction-badge ${prediction.label.includes("positive") ? "badge-positive" : "badge-negative"}`}>
                {prediction.label.toUpperCase()}
              </span>
              <p>
                {t("predict.predictionValue", {
                  value: prediction.prediction === 1 ? t("predict.positive") : t("predict.negative"),
                })}
              </p>
              {prediction.probability != null && (
                <p>{t("predict.probability", { value: prediction.probability.toFixed(4) })}</p>
              )}
              <p className="plain-explanation">
                {prediction.probability != null
                  ? t("predict.resultExplain", {
                      prob: (prediction.probability * 100).toFixed(1),
                      label:
                        prediction.prediction === 1
                          ? t("predict.positive")
                          : t("predict.negative"),
                    })
                  : t("predict.resultExplainNoProb", {
                      label:
                        prediction.prediction === 1
                          ? t("predict.positive")
                          : t("predict.negative"),
                    })}
              </p>
              <p className="plain-explanation">{t("predict.disclaimer")}</p>
            </div>
          </section>
        )}

        {explaining && (
          <section className="record-explanation">
            <h2>{t("predict.recordExplanation")}</h2>
            <p>{t("predict.explaining")}</p>
          </section>
        )}

        {explainError && !explaining && (
          <p className="error-text">{explainError}</p>
        )}

        {explanation && explanation.charts.length > 0 && (
          <section className="record-explanation" ref={explanationRef}>
            <h2>{t("predict.recordExplanation")}</h2>
            <div className="chart-row">
              {explanation.charts.map((chart) => (
                <div key={chart} className="chart-card waterfall-chart">
                  <img
                    src={assetUrl(`/static/${id}/charts/${chart}`)}
                    alt={chart}
                    loading="lazy"
                  />
                </div>
              ))}
            </div>
            <p className="plain-explanation">
              {t("predict.shapChartsExplain", { base: formatBase(explanation.base_value) })}
            </p>
            {recordTop.length > 0 && (
              <>
                <p className="plain-explanation">
                  {t("predict.shapInfluence", {
                    push: recordPush,
                    pull: recordPull,
                    total: recordContribs.length,
                    top: recordTop[0].name,
                    share: recordTopShare.toFixed(0),
                  })}
                </p>
                <div className="record-top-influences">
                  <h3>{t("predict.shapTopInfluences")}</h3>
                  <table className="shap-table">
                    <thead>
                      <tr>
                        <th>{t("explain.feature")}</th>
                        <th>{t("explain.value")}</th>
                        <th>{t("predict.direction")}</th>
                        <th>{t("predict.influence")}</th>
                      </tr>
                    </thead>
                    <tbody>
                      {recordTop.map((c) => {
                        const share =
                          recordTotalAbs > 0
                            ? (Math.abs(c.shap) / recordTotalAbs) * 100
                            : 0;
                        return (
                          <tr key={c.name}>
                            <td className="feature-name" title={c.name}>{c.name}</td>
                            <td>{c.value.toFixed(4)}</td>
                            <td>
                              {c.shap > 0
                                ? t("predict.directionPush")
                                : t("predict.directionPull")}
                            </td>
                            <td className="bar-cell">
                              <span
                                className={`bar ${c.shap > 0 ? "positive" : "negative"}`}
                                style={{
                                  width: `${(Math.abs(c.shap) / recordMaxAbs) * 65}%`,
                                }}
                              />
                              <span className="share-pct">{share.toFixed(1)}%</span>
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </>
            )}
          </section>
        )}
      </div>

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
    </Layout>
  );
}