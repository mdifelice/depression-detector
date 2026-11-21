import { useTranslation } from "react-i18next";
import type { PredictionExplanation } from "../api";
import Tooltip from "./Tooltip";

type Legend = Record<string, Record<string, string>>;
type OneHot = Record<string, { column: string; value: string }>;

const NUM = "(-?\\d+(?:\\.\\d+)?)";

/**
 * Rules from LIME/Anchor are written on the encoded values, e.g.
 * "Health_condition <= 1.00" where 1 is a category code. If the feature is an
 * ordinal-encoded column, translate the interval back to the original categories.
 */
function decodeRule(rule: string, legend: Legend, oneHot: OneHot): string | null {
  return decodeCondition(rule, legend, oneHot)?.text ?? null;
}

/**
 * One-hot columns (e.g. "Relationship_status_Single") only hold 0 or 1, so a range such
 * as "0.00 < Relationship_status_Single <= 1.00" can only mean 1: "Relationship_status = Single".
 * "<= 0.00" means 0: "Relationship_status ≠ Single".
 */
function decodeCondition(
  rule: string,
  legend: Legend,
  oneHot: OneHot,
): { name: string; labels: string; text: string } | null {
  let lower = -Infinity;
  let upper = Infinity;
  let name: string;

  let m = rule.match(new RegExp(`^${NUM} < (.+) <= ${NUM}$`));
  if (m) {
    lower = Number(m[1]);
    name = m[2];
    upper = Number(m[3]);
  } else if ((m = rule.match(new RegExp(`^(.+) <= ${NUM}$`)))) {
    name = m[1];
    upper = Number(m[2]);
  } else if ((m = rule.match(new RegExp(`^(.+) > ${NUM}$`)))) {
    name = m[1];
    lower = Number(m[2]);
  } else {
    return null;
  }

  const hot = oneHot[name];
  if (hot) {
    const allowed = [0, 1].filter((v) => v > lower && v <= upper);
    if (allowed.length !== 1) return null;
    const sign = allowed[0] === 1 ? "=" : "≠";
    return { name: hot.column, labels: hot.value, text: `${hot.column} ${sign} ${hot.value}` };
  }

  const entries = legend[name];
  if (!entries) return null;
  const labels = Object.entries(entries)
    .filter(([code]) => Number(code) > lower && Number(code) <= upper)
    .map(([, label]) => label);
  if (!labels.length) return null;
  const joined = labels.join(", ");
  return { name, labels: joined, text: `${name} = ${joined}` };
}

/** The patient's own value, in original terms: category label, or "column = value" for one-hot. */
function describeValue(feature: string, value: number, legend: Legend, oneHot: OneHot): string {
  const hot = oneHot[feature];
  if (hot) return `${hot.column} ${value >= 0.5 ? "=" : "≠"} ${hot.value}`;
  return legend[feature]?.[String(Math.round(value))] ?? String(value);
}

/** Anchor conditions don't carry the patient's value, so find the feature named in the rule. */
function patientValue(
  condition: string,
  instance: { feature: string; value: number }[],
  legend: Legend,
  oneHot: OneHot,
): string | null {
  const match = instance
    .filter((i) => condition.includes(i.feature))
    .sort((a, b) => b.feature.length - a.feature.length)[0];
  return match ? describeValue(match.feature, match.value, legend, oneHot) : null;
}

function strengthKey(abs: number): string {
  if (abs < 0.05) return "veryWeak";
  if (abs < 0.15) return "weak";
  if (abs < 0.3) return "moderate";
  return "strong";
}

function fitKey(score: number): string {
  if (score >= 0.7) return "good";
  if (score >= 0.4) return "fair";
  return "low";
}

interface Props {
  explanation: PredictionExplanation | null;
  loading: boolean;
  error: string;
}

export default function InstanceExplanation({ explanation, loading, error }: Props) {
  const { t } = useTranslation();

  if (loading) {
    return (
      <section className="instance-explanation">
        <h2>{t("predict.explainTitle")}</h2>
        <p className="explanation-hint">{t("predict.explaining")}</p>
      </section>
    );
  }
  if (error) {
    return (
      <section className="instance-explanation">
        <h2>{t("predict.explainTitle")}</h2>
        <p className="error-text">{error}</p>
      </section>
    );
  }
  if (!explanation) return null;

  const { lime, anchor, legend, instance } = explanation;
  const oneHot: OneHot = explanation.one_hot ?? {};
  const limeFeatures = lime?.features ?? [];
  const isClassification = lime?.mode === "classification";
  const maxWeight = Math.max(...limeFeatures.map((f) => Math.abs(f.weight)), 1e-9);
  const anchorPrediction = anchor?.prediction === 1 ? t("predict.positive") : t("predict.negative");
  const belowThreshold =
    anchor?.precision != null && anchor?.threshold != null && anchor.precision < anchor.threshold;

  return (
    <section className="instance-explanation">
      <h2>{t("predict.explainTitle")}</h2>

      <div className="xai-grid">
        {lime && (
          <div className="xai-card">
            <h3>{t("predict.limeTitle")}</h3>
            {lime.error ? (
              <p className="error-text">{lime.error}</p>
            ) : (
              <>
                <p className="explanation-hint">
                  {lime.mode === "classification"
                    ? t("predict.limeHint")
                    : t("predict.limeHintRegression")}
                </p>
                <table className="lime-table">
                  <thead>
                    <tr>
                      <th>{t("predict.limeRule")}</th>
                      <th>{t("predict.limeWeight")}</th>
                      <th />
                    </tr>
                  </thead>
                  <tbody>
                    {limeFeatures.map((f) => {
                      // Show the real category instead of the encoded number when possible.
                      const decoded = decodeRule(f.rule, legend, oneHot);
                      const ruleText = decoded ?? f.rule;
                      const abs = Math.abs(f.weight);
                      const shownValue = describeValue(f.feature, f.value, legend, oneHot);
                      const weightTip = isClassification
                        ? t("predict.tipWeightClass", {
                            direction: f.weight > 0 ? t("predict.positive") : t("predict.negative"),
                            change: f.weight > 0 ? t("predict.tipRaises") : t("predict.tipLowers"),
                            points: (abs * 100).toFixed(1),
                            weight: f.weight.toFixed(4),
                            strength: t(`predict.strength.${strengthKey(abs)}`),
                          })
                        : t("predict.tipWeightRegression", {
                            change: f.weight > 0 ? t("predict.tipRaises") : t("predict.tipLowers"),
                            value: abs.toFixed(4),
                          });
                      return (
                        <tr key={f.rule}>
                          <td className="feature-name">
                            <Tooltip
                              content={t("predict.tipRule", {
                                feature: oneHot[f.feature]?.column ?? f.feature,
                                value: shownValue,
                                rule: ruleText,
                              })}
                            >
                              {ruleText}
                            </Tooltip>
                          </td>
                          <td>
                            <Tooltip content={weightTip}>
                              {f.weight > 0 ? "+" : ""}{f.weight.toFixed(4)}
                            </Tooltip>
                          </td>
                          <td className="bar-cell">
                            <span
                              className={`bar ${f.weight > 0 ? "positive" : "negative"}`}
                              style={{ width: `${(Math.abs(f.weight) / maxWeight) * 100}%` }}
                            />
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
                <p className="xai-footnote">
                  {lime.predict_proba && (
                    <Tooltip content={t("predict.tipProba")}>
                      {t("predict.limeProba", {
                        negative: (lime.predict_proba[0] * 100).toFixed(1),
                        positive: (lime.predict_proba[1] * 100).toFixed(1),
                      })}
                    </Tooltip>
                  )}{" "}
                  {lime.score != null && (
                    <Tooltip
                      content={t("predict.tipScore", {
                        fit: t(`predict.fit.${fitKey(lime.score)}`),
                      })}
                    >
                      {t("predict.limeScore", { value: lime.score.toFixed(3) })}
                    </Tooltip>
                  )}
                </p>
              </>
            )}
          </div>
        )}

        {anchor && (
          <div className="xai-card">
            <h3>{t("predict.anchorTitle")}</h3>
            {anchor.error ? (
              <p className="notice notice-info">
                {t("predict.anchorUnavailable")} {anchor.error}
              </p>
            ) : (
              <>
                <p className="explanation-hint">{t("predict.anchorHint")}</p>
                {anchor.anchor && anchor.anchor.length > 0 ? (
                  <>
                    <p className="anchor-if">
                      <Tooltip content={t("predict.tipAnchorIf")}>{t("predict.anchorIf")}</Tooltip>
                    </p>
                    <ul className="anchor-rule">
                      {anchor.anchor.map((condition) => {
                        const decoded = decodeRule(condition, legend, oneHot);
                        const value = patientValue(condition, instance ?? [], legend, oneHot);
                        return (
                          <li key={condition}>
                            <Tooltip
                              content={
                                value != null
                                  ? t("predict.tipAnchorCondition", { value, rule: decoded ?? condition })
                                  : t("predict.tipAnchorConditionNoValue", { rule: decoded ?? condition })
                              }
                            >
                              {decoded ?? condition}
                            </Tooltip>
                          </li>
                        );
                      })}
                    </ul>
                    <p className="anchor-then">
                      <Tooltip
                        content={t("predict.tipAnchorThen", {
                          value: anchorPrediction,
                          precision: ((anchor.precision ?? 0) * 100).toFixed(0),
                        })}
                      >
                        {t("predict.anchorThen", { value: anchorPrediction })}
                      </Tooltip>
                    </p>
                  </>
                ) : (
                  <p>
                    <Tooltip content={t("predict.tipAnchorNone")}>
                      {t("predict.anchorNone", { value: anchorPrediction })}
                    </Tooltip>
                  </p>
                )}
                <p className="xai-footnote">
                  <Tooltip
                    content={t("predict.tipAnchorPrecision", {
                      value: ((anchor.precision ?? 0) * 100).toFixed(0),
                      total: 100,
                      prediction: anchorPrediction,
                    })}
                  >
                    {t("predict.anchorPrecision", { value: ((anchor.precision ?? 0) * 100).toFixed(1) })}
                  </Tooltip>
                  {" · "}
                  <Tooltip
                    content={t("predict.tipAnchorCoverage", {
                      value: ((anchor.coverage ?? 0) * 100).toFixed(0),
                    })}
                  >
                    {t("predict.anchorCoverage", { value: ((anchor.coverage ?? 0) * 100).toFixed(1) })}
                  </Tooltip>
                </p>
                {belowThreshold && (
                  <p className="notice notice-warning">
                    {t("predict.anchorBelow", {
                      threshold: ((anchor.threshold ?? 0) * 100).toFixed(0),
                    })}
                  </p>
                )}
              </>
            )}
          </div>
        )}
      </div>

      {Object.keys(legend).length > 0 && (
        <details className="encoding-legend">
          <summary>{t("predict.legendTitle")}</summary>
          <ul>
            {Object.entries(legend).map(([feature, codes]) => (
              <li key={feature}>
                <strong>{feature}:</strong>{" "}
                {Object.entries(codes)
                  .map(([code, label]) => `${code} = ${label}`)
                  .join(", ")}
              </li>
            ))}
          </ul>
        </details>
      )}

      <div className="definitions">
        <h3>{t("predict.definitionsTitle")}</h3>
        <dl>
          <dt>{t("predict.defLimeScoreTerm")}</dt>
          <dd>{t("predict.defLimeScore")}</dd>
          <dt>{t("predict.defPrecisionTerm")}</dt>
          <dd>{t("predict.defPrecision")}</dd>
          <dt>{t("predict.defCoverageTerm")}</dt>
          <dd>{t("predict.defCoverage")}</dd>
        </dl>
      </div>
    </section>
  );
}
