import { useState, useEffect } from "react";
import { useNavigate } from "react-router-dom";
import { useTranslation } from "react-i18next";
import { modelsApi, type SavedModelInfo } from "../api";
import { useAuth } from "../contexts/AuthContext";
import { PERM } from "../permissions";
import FixedTable from "../components/FixedTable";
import PageHeader from "../components/PageHeader";

export default function SavedModels() {
  const navigate = useNavigate();
  const { t } = useTranslation();
  const { can } = useAuth();
  const [models, setModels] = useState<SavedModelInfo[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    modelsApi
      .list()
      .then((res) => setModels(res.data))
      .finally(() => setLoading(false));
  }, []);

  const handleDelete = async (dataset_id: string) => {
    if (!confirm(t("models.deleteConfirm"))) return;
    await modelsApi.delete(dataset_id);
    setModels((prev) => prev.filter((m) => m.dataset_id !== dataset_id));
  };

  return (
    <div className="saved-models">
      <PageHeader
        title={t("models.title")}
        crumbs={[{ label: t("hub.models") }]}
        back={can(PERM.DATASETS_MANAGE) ? "/dashboard" : undefined}
      />

      <main>
        <FixedTable
          rowCount={models.length}
          emptyText={t("models.empty")}
          loading={loading}
          className="saved-models-scroll"
        >
            <thead>
              <tr>
                <th>{t("models.dataset")}</th>
                <th>{t("models.model")}</th>
                <th>{t("metrics.f1")}</th>
                <th>{t("metrics.accuracy")}</th>
                <th>{t("metrics.precision")}</th>
                <th>{t("metrics.recall")}</th>
                <th>{t("metrics.specificity")}</th>
                <th>{t("metrics.auc")}</th>
                <th>{t("metrics.ks")}</th>
                <th>{t("metrics.lift")}</th>
                <th className="actions-header">{t("common.actions")}</th>
              </tr>
            </thead>
            <tbody>
              {models.map((m) => (
                <tr key={m.dataset_id}>
                  <td>{m.filename}</td>
                  <td>{m.model_name}</td>
                  <td>{m.metrics.f1.toFixed(4)}</td>
                  <td>{m.metrics.accuracy.toFixed(4)}</td>
                  <td>{m.metrics.precision.toFixed(4)}</td>
                  <td>{m.metrics.recall.toFixed(4)}</td>
                  <td>{m.metrics.specificity?.toFixed(4) ?? "-"}</td>
                  <td>{m.metrics.auc.toFixed(4)}</td>
                  <td>{m.metrics.ks?.toFixed(4) ?? "-"}</td>
                  <td>{m.metrics.lift_at_10?.toFixed(2) ?? "-"}</td>
                  <td>
                    <div className="actions-row">
                      <button onClick={() => navigate(`/predict/${m.dataset_id}`)}>
                        {t("models.predict")}
                      </button>
                      {can(PERM.MODELS_EXPLAIN) && (
                        <button
                          className="button-secondary"
                          onClick={() => navigate(`/explain/${m.dataset_id}`)}
                          disabled={!m.has_explanation}
                          title={m.has_explanation ? "" : t("models.explainHint")}
                        >
                          {t("models.explain")}
                        </button>
                      )}
                      {can(PERM.MODELS_DELETE) && (
                        <button className="button-danger" onClick={() => handleDelete(m.dataset_id)}>
                          {t("common.delete")}
                        </button>
                      )}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
        </FixedTable>
      </main>
    </div>
  );
}