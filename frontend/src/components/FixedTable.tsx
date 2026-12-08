import { useTranslation } from "react-i18next";

/**
 * Table that always takes the same height in the window. Rows scroll inside it (the
 * header stays visible); the space under the last row shows "No more rows", or
 * `emptyText` when there are no rows at all.
 */
export default function FixedTable({
  rowCount,
  emptyText,
  loading = false,
  className = "",
  children,
}: {
  rowCount: number;
  emptyText: string;
  loading?: boolean;
  className?: string;
  /** <thead> and <tbody> */
  children: React.ReactNode;
}) {
  const { t } = useTranslation();
  const message = loading ? t("common.loading") : rowCount === 0 ? emptyText : t("common.noMoreRows");
  return (
    <div className={`fixed-table ${className}`.trim()}>
      <table>{children}</table>
      <div className={`fixed-table-end${rowCount === 0 || loading ? " is-empty" : ""}`}>
        {message}
      </div>
    </div>
  );
}
