import { Fragment } from "react";
import { Link, useNavigate } from "react-router-dom";
import { useTranslation } from "react-i18next";

export interface Crumb {
  label: string;
  /** link target; omitted for the current page and for items without their own page */
  to?: string;
}

/**
 * Page title block: breadcrumb (Home is added automatically), round back button,
 * title, optional subtitle and actions on the right.
 */
export default function PageHeader({
  title,
  subtitle,
  crumbs = [],
  back,
  actions,
  className = "",
}: {
  title: string;
  subtitle?: string;
  crumbs?: Crumb[];
  /** path to go back to, or -1 for the browser history; omit to hide the button */
  back?: string | number;
  actions?: React.ReactNode;
  className?: string;
}) {
  const { t } = useTranslation();
  const navigate = useNavigate();
  const trail: Crumb[] = [{ label: t("common.home"), to: "/" }, ...crumbs];

  const goBack = () => {
    if (typeof back === "number") navigate(back);
    else if (back) navigate(back);
  };

  return (
    <header className={`page-header ${className}`.trim()}>
      <nav className="breadcrumb" aria-label="Breadcrumb">
        {trail.map((c, i) => {
          const last = i === trail.length - 1;
          return (
            <Fragment key={`${i}-${c.label}`}>
              {i > 0 && (
                <span className="breadcrumb-sep" aria-hidden="true">
                  ›
                </span>
              )}
              {c.to && !last ? (
                <Link to={c.to}>{c.label}</Link>
              ) : (
                <span className={last ? "breadcrumb-current" : ""} aria-current={last ? "page" : undefined}>
                  {c.label}
                </span>
              )}
            </Fragment>
          );
        })}
      </nav>

      <div className="page-header-row">
        <div className="page-header-title">
          {back !== undefined && (
            <button
              type="button"
              className="back-button"
              onClick={goBack}
              aria-label={t("common.back")}
              title={t("common.back")}
            >
              <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true">
                <path
                  d="M15 18l-6-6 6-6"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            </button>
          )}
          <div>
            <h1>{title}</h1>
            {subtitle && <p className="page-header-subtitle">{subtitle}</p>}
          </div>
        </div>
        {actions && <div className="page-header-actions">{actions}</div>}
      </div>
    </header>
  );
}
