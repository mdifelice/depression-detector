import type { ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { useAuth } from "../contexts/AuthContext";
import AppHeader from "./AppHeader";

interface LayoutProps {
  subtitle?: ReactNode;
  actions?: ReactNode;
  showHeader?: boolean;
  children: ReactNode;
}

export default function Layout({
  subtitle,
  actions,
  showHeader = true,
  children,
}: LayoutProps) {
  const { user, logout } = useAuth();
  const { t } = useTranslation();

  return (
    <div className="app-layout">
      {showHeader && (
        <AppHeader
          subtitle={subtitle}
          actions={actions}
          user={user}
          onLogout={logout}
        />
      )}
      <div className="app-main">{children}</div>
      <footer className="app-footer">{t("footer.builtBy")}</footer>
    </div>
  );
}
