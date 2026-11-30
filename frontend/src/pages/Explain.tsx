import { useState, useEffect } from "react";
import { useParams } from "react-router-dom";
import { useTranslation } from "react-i18next";
import { modelsApi, assetUrl, type ExplanationData, type SavedModelInfo } from "../api";
import Layout from "../components/Layout";

function pct(v: number): string {
  return `${(v * 100).toFixed(1)}%`;
}

const METRIC_DEFS = [
  { key: "f1", hi: 0.8, lo: 0.6 },
  { key: "recall", hi: 0.8, lo: 0.6 },
  { key: "precision", hi: 0.8, lo: 0.6 },
  { key: "accuracy", hi: 0.85, lo: 0.7 },
  { key: "auc", hi: 0.85, lo: 0.7 },
] as const;

function MetricsSection({ metrics }: { metrics?: SavedModelInfo["metrics"] }) {
  const { t } = useTranslation();
  return (
    <section className="explain-metrics">
      <div className="metrics-grid">
        {METRIC_DEFS.map(({ key, hi, lo }) => {
          const value = metrics?.[key];
          if (value == null || Number.isNaN(value)) return null;
          const count = Math.min(10, Math.max(0, Math.round(value * 10)));
          const level = value >= hi ? "high" : value >= lo ? "medium" : "low";
          return (
            <div className="metric-card" key={key}>
              <span className="metric-label">{t(`metrics.${key}`)}</span>
              <span className="metric-value">{pct(value)}</span>
              <p className="metric-explain">
                {t(`explain.metric.${key}.${level}`, {
                  value: pct(value),
                  count,
                  remaining: 10 - count,
                })}
              </p>
            </div>
          );
        })}
      </div>
    </section>
  );
}

export default function Explain() {
  const { id } = useParams<{ id: string }>();
  const { t } = useTranslation();
  const [data, setData] = useState<ExplanationData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState(0);
  const [modelInfo, setModelInfo] = useState<SavedModelInfo | null>(null);

  useEffect(() => {
    if (!id) return;
    Promise.allSettled([modelsApi.getExplanation(id), modelsApi.get(id)])
      .then(([explRes, infoRes]) => {
        if (explRes.status === "fulfilled") {
          setData(explRes.value.data);
          if (explRes.value.data.error) setError(explRes.value.data.error);
        } else {
          const err = explRes.reason as {
            response?: { data?: { detail?: string } };
          };
          setError(err?.response?.data?.detail || t("explain.fail"));
        }
        if (infoRes.status === "fulfilled") setModelInfo(infoRes.value.data);
      })
      .finally(() => setLoading(false));
  }, [id]);

  if (loading)
    return (
      <Layout subtitle={t("explain.title")}>
        <div className="explanation">
          <p>{t("explain.loading")}</p>
        </div>
      </Layout>
    );
  if (error && !data)
    return (
      <Layout subtitle={t("explain.title")}>
        <div className="explanation">
          <p className="error-text">{error}</p>
          {modelInfo && <MetricsSection metrics={modelInfo.metrics} />}
        </div>
      </Layout>
    );

  if (!data || !data.feature_names.length)
    return (
      <Layout subtitle={t("explain.title")}>
        <div className="explanation">
          <p>{t("explain.noData")}</p>
          {modelInfo && <MetricsSection metrics={modelInfo.metrics} />}
        </div>
      </Layout>
    );

  const {
    feature_names,
    shap_values,
    feature_values,
    sample_indices,
    predicted_labels,
    proba_positive,
    charts,
  } = data;

  const nSamples = sample_indices.length;
  if (selected >= nSamples && nSamples > 0) setSelected(0);

  const importanceChart = charts.find((c) => c === "shap_importance.png");
  const beeswarmChart  = charts.find((c) => c === "shap_beeswarm.png");
  const waterfallCharts = charts
    .filter((c) => c.startsWith("shap_waterfall_"))
    .sort((a, b) => {
      const na = parseInt(a.split("_").pop()!.replace(".png", ""), 10);
      const nb = parseInt(b.split("_").pop()!.replace(".png", ""), 10);
      return na - nb;
    });

  const rowContributions = feature_names
    .map((name, j) => ({
      name,
      shap: shap_values[selected]?.[j] ?? 0,
      value: feature_values[selected]?.[j] ?? 0,
    }))
    .sort((a, b) => Math.abs(b.shap) - Math.abs(a.shap));

  const maxAbs = Math.max(...rowContributions.map((c) => Math.abs(c.shap)), 1e-9);

  const topFeatures = feature_names
    .map((name, j) => ({
      name,
      mean:
        shap_values.reduce((sum, row) => sum + Math.abs(row[j] ?? 0), 0) /
        Math.max(1, shap_values.length),
    }))
    .sort((a, b) => b.mean - a.mean);

  const auc = modelInfo?.metrics?.auc;
  const aucText =
    auc != null && !Number.isNaN(auc)
      ? t("explain.globalAuc", { value: pct(auc) })
      : null;
  const globalChartsText =
    topFeatures.length > 1
      ? t("explain.globalCharts", {
          top: topFeatures[0].name,
          second: topFeatures[1].name,
        })
      : topFeatures.length === 1
        ? t("explain.globalChartsOne", { top: topFeatures[0].name })
        : null;

  const selLabel =
    predicted_labels[selected] === 1 ? t("predict.positive") : t("predict.negative");
  const selProb = proba_positive[selected];
  const outcomeText =
    selProb != null
      ? t("explain.localOutcome", {
          label: selLabel,
          prob: (selProb * 100).toFixed(1),
        })
      : t("explain.localOutcomeNoProb", { label: selLabel });

  const topPush = rowContributions.find((c) => c.shap > 0);
  const topPull = rowContributions.find((c) => c.shap < 0);
  const driversText =
    topPush && topPull
      ? t("explain.localDrivers", { topPush: topPush.name, topPull: topPull.name })
      : null;

  return (
    <Layout subtitle={t("explain.title")}>
      <div className="explanation">
      {error && <p className="error-text">{error}</p>}

      {modelInfo && <MetricsSection metrics={modelInfo.metrics} />}

      {/* GLOBAL */}
      <section className="explanation-global">
        <h2>{t("explain.global")}</h2>
        <div className="chart-row">
          {importanceChart && (
            <div className="chart-card">
              <img
                src={assetUrl(`/static/${id}/charts/${importanceChart}`)}
                alt={t("explain.importanceAlt")}
              />
            </div>
          )}
          {beeswarmChart && (
            <div className="chart-card">
              <img
                src={assetUrl(`/static/${id}/charts/${beeswarmChart}`)}
                alt={t("explain.beeswarmAlt")}
              />
            </div>
          )}
        </div>
        {(aucText || globalChartsText) && (
          <div className="plain-explanation">
            {aucText && <p>{aucText}</p>}
            {globalChartsText && <p>{globalChartsText}</p>}
          </div>
        )}
      </section>

      {/* LOCAL */}
      {nSamples > 0 && (
        <section className="explanation-local">
          <h2>{t("explain.local")}</h2>

          <div className="local-controls">
            <label>
              {t("explain.sampleRow")}
              <select
                value={selected}
                onChange={(e) => setSelected(Number(e.target.value))}
              >
                {sample_indices.map((idx, i) => {
                  const prob = proba_positive[i];
                  const probStr = prob != null ? ` (${(prob * 100).toFixed(1)}%)` : "";
                  return (
                    <option key={i} value={i}>
                      {t("explain.rowLabel", {
                        idx,
                        label: predicted_labels[i] === 1 ? t("predict.positive") : t("predict.negative"),
                        prob: probStr,
                      })}
                    </option>
                  );
                })}
              </select>
            </label>
          </div>

          <p className="plain-explanation">{outcomeText}</p>

          <div className="local-charts">
            {waterfallCharts[selected] && (
              <div className="chart-card waterfall-chart">
                <img
                  src={assetUrl(`/static/${id}/charts/${waterfallCharts[selected]}`)}
                  alt={t("explain.waterfallAlt", { index: sample_indices[selected] })}
                />
              </div>
            )}
          </div>

          {driversText && <p className="plain-explanation">{driversText}</p>}

          <h3>{t("explain.perFeature")}</h3>
          <table className="shap-table">
            <thead>
              <tr>
                <th>{t("explain.feature")}</th>
                <th>{t("explain.value")}</th>
                <th>{t("explain.shap")}</th>
                <th>{t("explain.effect")}</th>
              </tr>
            </thead>
            <tbody>
              {rowContributions.map((c) => {
                const barPct = (Math.abs(c.shap) / maxAbs) * 100;
                const cls = c.shap > 0 ? "positive" : "negative";
                return (
                  <tr key={c.name}>
                    <td className="feature-name" title={c.name}>{c.name}</td>
                    <td>{c.value.toFixed(4)}</td>
                    <td>{c.shap > 0 ? "+" : ""}{c.shap.toFixed(4)}</td>
                    <td className="bar-cell">
                      <span className={`bar ${cls}`} style={{ width: `${barPct}%` }} />
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </section>
      )}
      </div>
    </Layout>
  );
}