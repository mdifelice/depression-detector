import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { apiError, usersApi, type ManagedUser } from "../api";
import { useAuth } from "../contexts/AuthContext";
import FixedTable from "../components/FixedTable";
import PageHeader from "../components/PageHeader";

/** Users and roles management (admin only). */
export default function Users() {
  const { t } = useTranslation();
  const { user: me } = useAuth();
  const [users, setUsers] = useState<ManagedUser[]>([]);
  const [roles, setRoles] = useState<string[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const [email, setEmail] = useState("");
  const [name, setName] = useState("");
  const [role, setRole] = useState("");
  const [creating, setCreating] = useState(false);

  const roleLabel = (r: string | null) => (r ? t(`roles.${r}`, { defaultValue: r }) : "-");

  useEffect(() => {
    Promise.all([usersApi.list(), usersApi.roles()])
      .then(([u, r]) => {
        setUsers(u.data);
        const names = Object.keys(r.data);
        setRoles(names);
        setRole(names.includes("doctor") ? "doctor" : names[0] ?? "");
      })
      .catch((err) => setError(apiError(err, t("users.loadError"))))
      .finally(() => setLoading(false));
  }, [t]);

  const replace = (updated: ManagedUser) =>
    setUsers((prev) => prev.map((u) => (u.id === updated.id ? updated : u)));

  const run = async (action: () => Promise<void>) => {
    setError("");
    try {
      await action();
    } catch (err) {
      setError(apiError(err, t("users.genericError")));
    }
  };

  const handleCreate = (e: React.FormEvent) => {
    e.preventDefault();
    setCreating(true);
    run(async () => {
      const res = await usersApi.create({ email, role, name });
      setUsers((prev) => [...prev, res.data].sort((a, b) => a.email.localeCompare(b.email)));
      setEmail("");
      setName("");
    }).finally(() => setCreating(false));
  };

  const handleRole = (u: ManagedUser, newRole: string) =>
    run(async () => replace((await usersApi.update(u.id, { role: newRole })).data));

  const handleActive = (u: ManagedUser) =>
    run(async () => replace((await usersApi.update(u.id, { is_active: !u.is_active })).data));

  const handleDelete = (u: ManagedUser) => {
    if (!confirm(t("users.deleteConfirm", { email: u.email }))) return;
    run(async () => {
      await usersApi.delete(u.id);
      setUsers((prev) => prev.filter((x) => x.id !== u.id));
    });
  };

  return (
    <div className="users-page">
      <PageHeader
        title={t("hub.users")}
        crumbs={[{ label: t("hub.users") }]}
        back="/dashboard"
      />

      <main>
        <form className="user-create" onSubmit={handleCreate}>
          <input
            type="email"
            required
            placeholder={t("users.email")}
            value={email}
            onChange={(e) => setEmail(e.target.value)}
          />
          <input
            placeholder={t("users.nameOptional")}
            value={name}
            onChange={(e) => setName(e.target.value)}
          />
          <select value={role} onChange={(e) => setRole(e.target.value)}>
            {roles.map((r) => (
              <option key={r} value={r}>{roleLabel(r)}</option>
            ))}
          </select>
          <button type="submit" disabled={creating || !email || !role}>
            {t("users.add")}
          </button>
        </form>

        {error && <p className="error-text">{error}</p>}

        <FixedTable rowCount={users.length} emptyText={t("users.empty")} loading={loading}>
            <thead>
              <tr>
                <th>{t("users.email")}</th>
                <th>{t("users.name")}</th>
                <th>{t("users.role")}</th>
                <th>{t("users.lastLogin")}</th>
                <th className="actions-header">{t("common.actions")}</th>
              </tr>
            </thead>
            <tbody>
              {users.map((u) => {
                const isMe = u.id === me?.id;
                return (
                  <tr key={u.id} className={u.is_active ? "" : "user-inactive"}>
                    <td>
                      {u.email}
                      {isMe && <span className="muted"> ({t("users.you")})</span>}
                    </td>
                    <td>{u.name || "-"}</td>
                    <td>
                      <select
                        value={u.role ?? ""}
                        onChange={(e) => handleRole(u, e.target.value)}
                      >
                        {!u.role && <option value="">-</option>}
                        {roles.map((r) => (
                          <option key={r} value={r}>{roleLabel(r)}</option>
                        ))}
                      </select>
                    </td>
                    <td>
                      {u.last_login_at ? new Date(u.last_login_at).toLocaleString() : t("users.never")}
                    </td>
                    <td>
                      <div className="actions-row">
                        <button
                          className="button-secondary"
                          onClick={() => handleActive(u)}
                          disabled={isMe}
                        >
                          {u.is_active ? t("users.deactivate") : t("users.activate")}
                        </button>
                        <button className="button-danger" onClick={() => handleDelete(u)} disabled={isMe}>
                          {t("common.delete")}
                        </button>
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
        </FixedTable>
      </main>
    </div>
  );
}
