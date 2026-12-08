import { useNavigate } from "react-router-dom";
import { useTranslation } from "react-i18next";
import { useAuth } from "../contexts/AuthContext";
import { PERM } from "../permissions";

/** Admin home: one entry per section. */
export default function Dashboard() {
  const { t } = useTranslation();
  const navigate = useNavigate();
  const { user, can } = useAuth();
  const name = user?.name || user?.email || "";

  const sections = [
    { key: "datasets", path: "/manage/datasets", permission: PERM.DATASETS_MANAGE },
    { key: "models", path: "/trained-models", permission: PERM.MODELS_READ },
    { key: "users", path: "/manage/users", permission: PERM.USERS_MANAGE },
  ].filter((s) => can(s.permission));

  return (
    <div className="hub">
      <div className="hub-heading">
        <h1>{t("hub.welcome", { name })}</h1>
      </div>
      <nav className="hub-grid">
        {sections.map((s) => (
          <button key={s.key} className="hub-card" onClick={() => navigate(s.path)}>
            <span className="hub-card-title">{t(`hub.${s.key}`)}</span>
            <span className="hub-card-desc">{t(`hub.${s.key}Desc`)}</span>
          </button>
        ))}
      </nav>
    </div>
  );
}
