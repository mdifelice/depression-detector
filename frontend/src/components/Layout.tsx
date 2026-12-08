import { Link } from "react-router-dom";
import { useTranslation } from "react-i18next";
import { useAuth } from "../contexts/AuthContext";
import LanguageSelector from "./LanguageSelector";

function initials(nameOrEmail: string): string {
  const parts = nameOrEmail.split("@")[0].split(/[\s._-]+/).filter(Boolean);
  return ((parts[0]?.[0] ?? "") + (parts[1]?.[0] ?? "")).toUpperCase() || "?";
}

export default function Layout({ children }: { children: React.ReactNode }) {
  const { t } = useTranslation();
  const { user, logout } = useAuth();
  const displayName = user ? user.name || user.email : "";

  return (
    <div className="app-layout">
      <div className="topbar">
        <Link to="/" className="topbar-home" aria-label={t("common.home")}>
          <img src="/gemis-wordmark.png" alt="Gemis" className="topbar-logo" />
          <span className="topbar-app">{t("dashboard.title")}</span>
        </Link>

        <div className="topbar-right">
          <LanguageSelector />
          {user && (
            <>
              <span className="topbar-sep" aria-hidden="true" />
              <div className="topbar-user">
                {user.picture ? (
                  <img src={user.picture} alt="" className="avatar" />
                ) : (
                  <span className="avatar avatar-initials" aria-hidden="true">
                    {initials(displayName)}
                  </span>
                )}
                <div className="topbar-user-text">
                  <span className="topbar-user-name">{displayName}</span>
                  {user.role && (
                    <span className="topbar-user-role">
                      {t(`roles.${user.role}`, { defaultValue: user.role })}
                    </span>
                  )}
                </div>
              </div>
              <button className="topbar-logout" onClick={logout}>
                <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true">
                  <path
                    d="M9 20H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h3M16 17l5-5-5-5M21 12H9"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="2"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
                {t("dashboard.logout")}
              </button>
            </>
          )}
        </div>
      </div>
      {children}
      <footer className="app-footer">
        <p className="app-disclaimer">{t("footer.disclaimer")}</p>
        <p>{t("footer.builtBy")}</p>
      </footer>
    </div>
  );
}
