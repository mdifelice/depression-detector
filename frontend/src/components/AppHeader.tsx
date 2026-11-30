import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { useTranslation } from "react-i18next";
import type { User } from "../api";
import LanguageSelector from "./LanguageSelector";

interface AppHeaderProps {
  subtitle?: ReactNode;
  actions?: ReactNode;
  user?: User | null;
  onLogout?: () => void;
}

export default function AppHeader({
  subtitle,
  actions,
  user,
  onLogout,
}: AppHeaderProps) {
  const { t } = useTranslation();

  return (
    <header className="app-header">
      <div className="header-topbar">
        {actions && <div className="header-actions">{actions}</div>}
        <LanguageSelector />
        {user && (
          <div className="user-info">
            {user.picture && (
              <img src={user.picture} alt="" className="avatar" />
            )}
            <span>{user.name}</span>
            <button onClick={onLogout}>{t("dashboard.logout")}</button>
          </div>
        )}
      </div>
      <Link to="/dashboard" className="brand">
        <img src="/gemis.png" alt="GEMIS" className="gemis-logo" />
        <div className="brand-text">
          <h1 className="app-title">
            {t("appTitle.line1")}
            <span className="app-title-line2">{t("appTitle.line2")}</span>
          </h1>
        </div>
      </Link>
      <div className="header-divider" />
      {subtitle && <p className="page-subtitle">{subtitle}</p>}
    </header>
  );
}
