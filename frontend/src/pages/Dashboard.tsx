import { useState, useEffect, useRef } from "react";
import { useNavigate } from "react-router-dom";
import { useTranslation } from "react-i18next";
import { datasetsApi, type DatasetInfo } from "../api";
import Layout from "../components/Layout";
import RichTextEditor from "../components/RichTextEditor";
import { htmlToText } from "../utils/sanitizeHtml";

export default function Dashboard() {
  const { t } = useTranslation();
  const navigate = useNavigate();
  const [datasets, setDatasets] = useState<DatasetInfo[]>([]);
  const [uploading, setUploading] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const [editing, setEditing] = useState<DatasetInfo | null>(null);
  const [editName, setEditName] = useState("");
  const [editDescription, setEditDescription] = useState("");
  const [savingEdit, setSavingEdit] = useState(false);
  const [editError, setEditError] = useState("");

  useEffect(() => {
    loadDatasets();
  }, []);

  const loadDatasets = async () => {
    const res = await datasetsApi.list();
    setDatasets(res.data);
  };

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    setUploading(true);
    try {
      await datasetsApi.upload(file);
      await loadDatasets();
      if (fileInputRef.current) fileInputRef.current.value = "";
    } catch (err) {
      console.error("Upload failed", err);
    } finally {
      setUploading(false);
    }
  };

  const handleDelete = async (id: string) => {
    if (!confirm(t("dashboard.deleteConfirm"))) return;
    await datasetsApi.delete(id);
    await loadDatasets();
  };

  const openEdit = (dataset: DatasetInfo) => {
    setEditing(dataset);
    setEditName(dataset.name || dataset.filename);
    setEditDescription(dataset.description || "");
    setEditError("");
  };

  const closeEdit = () => {
    if (savingEdit) return;
    setEditing(null);
    setEditError("");
  };

  const handleSaveEdit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!editing) return;
    setSavingEdit(true);
    setEditError("");
    try {
      await datasetsApi.update(editing.id, {
        name: editName.trim() || null,
        description: htmlToText(editDescription) ? editDescription : null,
      });
      setEditing(null);
      await loadDatasets();
    } catch (err) {
      console.error("Update failed", err);
      setEditError(t("dashboard.editFailed"));
    } finally {
      setSavingEdit(false);
    }
  };

  return (
    <Layout>
      <div className="dashboard">
        <div className="actions">
          <input
            ref={fileInputRef}
            type="file"
            accept=".csv,.xlsx"
            onChange={handleUpload}
            style={{ display: "none" }}
          />
          <button
            onClick={() => fileInputRef.current?.click()}
            disabled={uploading}
          >
            {uploading ? t("dashboard.uploading") : t("dashboard.upload")}
          </button>
        </div>

        <div className="dataset-list">
          {datasets.length === 0 ? (
            <p>{t("dashboard.empty")}</p>
          ) : (
            <table>
              <thead>
                <tr>
                  <th>{t("dashboard.dataset")}</th>
                  <th>{t("dashboard.uploaded")}</th>
                  <th className="actions-header">{t("common.actions")}</th>
                </tr>
              </thead>
              <tbody>
                {datasets.map((ds) => (
                  <tr key={ds.id}>
                    <td>
                      <div className="dataset-name">
                        {ds.name || ds.filename}
                      </div>
                      {ds.name && ds.name !== ds.filename && (
                        <div className="dataset-filename">{ds.filename}</div>
                      )}
                      {ds.description && (
                        <div
                          className="dataset-description-preview"
                          title={htmlToText(ds.description)}
                        >
                          {htmlToText(ds.description)}
                        </div>
                      )}
                    </td>
                    <td>{new Date(ds.uploaded_at).toLocaleString()}</td>
                    <td>
                      <div className="actions-row">
                        <button onClick={() => openEdit(ds)}>
                          {t("dashboard.edit")}
                        </button>
                        <button onClick={() => navigate(`/configure/${ds.id}`)}>
                          {t("dashboard.configure")}
                        </button>
                        <button
                          onClick={() => navigate(`/train/${ds.id}`)}
                          disabled={!ds.configured}
                          title={ds.configured ? "" : t("dashboard.configureHint")}
                        >
                          {t("dashboard.train")}
                        </button>
                        <button
                          onClick={() => navigate(`/results/${ds.id}`)}
                          disabled={!ds.trained}
                          title={ds.trained ? "" : t("dashboard.trainHint")}
                        >
                          {t("dashboard.results")}
                        </button>
                        <button
                          onClick={() => navigate(`/predict/${ds.id}`)}
                          disabled={!ds.trained}
                          title={ds.trained ? "" : t("dashboard.trainHint")}
                        >
                          {t("dashboard.predict")}
                        </button>
                        <button onClick={() => handleDelete(ds.id)}>
                          {t("common.delete")}
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>

      {editing && (
        <div className="modal-overlay" onClick={closeEdit}>
          <div
            className="modal dataset-edit-modal"
            onClick={(e) => e.stopPropagation()}
          >
            <form onSubmit={handleSaveEdit}>
              <h2>{t("dashboard.editTitle")}</h2>
              <label>
                <span>{t("dashboard.name")}</span>
                <input
                  type="text"
                  value={editName}
                  onChange={(e) => setEditName(e.target.value)}
                  placeholder={t("dashboard.namePlaceholder")}
                  maxLength={200}
                  autoFocus
                />
              </label>
              <label>
                <span>{t("dashboard.description")}</span>
                <RichTextEditor
                  value={editDescription}
                  onChange={setEditDescription}
                  placeholder={t("dashboard.descriptionPlaceholder")}
                />
              </label>
              {editError && <p className="error-text">{editError}</p>}
              <div className="modal-actions">
                <button type="button" onClick={closeEdit} disabled={savingEdit}>
                  {t("common.cancel")}
                </button>
                <button type="submit" disabled={savingEdit}>
                  {savingEdit ? t("common.saving") : t("common.save")}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </Layout>
  );
}
