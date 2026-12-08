import { useEffect, useState } from "react";
import { GoogleOAuthProvider, GoogleLogin } from "@react-oauth/google";
import { authApi, type AuthConfig } from "../api";
import { useAuth } from "../contexts/AuthContext";
import { useNavigate } from "react-router-dom";
import { useTranslation } from "react-i18next";
import LanguageSelector from "../components/LanguageSelector";

const GOOGLE_CLIENT_ID = import.meta.env.VITE_GOOGLE_CLIENT_ID || "";

export default function Login() {
  const { login, devLogin } = useAuth();
  const { t, i18n } = useTranslation();
  const lang = i18n.resolvedLanguage ?? "en";
  const navigate = useNavigate();
  const [config, setConfig] = useState<AuthConfig | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    authApi.config().then((res) => setConfig(res.data)).catch(() => setConfig(null));
  }, []);

  const handleError = (err: unknown) => {
    const status = (err as { response?: { status?: number } }).response?.status;
    setError(status === 403 ? t("login.notAuthorized") : t("login.failed"));
  };

  const handleSuccess = async (credentialResponse: { credential?: string }) => {
    if (!credentialResponse.credential) return;
    try {
      await login(credentialResponse.credential);
      navigate("/");
    } catch (err) {
      handleError(err);
    }
  };

  const handleDevLogin = async (email: string) => {
    try {
      await devLogin(email);
      navigate("/");
    } catch (err) {
      handleError(err);
    }
  };

  return (
    <div className="login-container">
      <div className="login-topbar">
        <LanguageSelector />
      </div>
      <img src="/gemis-wordmark.png" alt="Gemis" className="login-logo" />
      <h1>{t("login.title")}</h1>
      <p>{t("login.subtitle")}</p>
      {/* Google renders this button itself, in the locale it was given. The provider
          only reads `locale` when it mounts, so it is remounted (key) on language change. */}
      <GoogleOAuthProvider key={lang} clientId={GOOGLE_CLIENT_ID} locale={lang}>
        <GoogleLogin
          onSuccess={handleSuccess}
          onError={() => setError(t("login.failed"))}
        />
      </GoogleOAuthProvider>
      {error && <p className="error-text">{error}</p>}
      {config?.dev_login && (
        <div className="dev-login">
          <p>{t("login.devTitle")}</p>
          {config.dev_users.map((u) => (
            <button key={u.email} onClick={() => handleDevLogin(u.email)}>
              {t("login.devAs", { role: u.role, email: u.email })}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
