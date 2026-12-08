import { BrowserRouter, Routes, Route, Navigate } from "react-router-dom";
import { useTranslation } from "react-i18next";
import { AuthProvider, useAuth } from "./contexts/AuthContext";
import { PERM } from "./permissions";
import Login from "./pages/Login";
import Dashboard from "./pages/Dashboard";
import Datasets from "./pages/Datasets";
import Users from "./pages/Users";
import ConfigureDataset from "./pages/ConfigureDataset";
import TrainDataset from "./pages/TrainDataset";
import TrainingProgress from "./pages/TrainingProgress";
import SavedModels from "./pages/SavedModels";
import Predict from "./pages/Predict";
import Explain from "./pages/Explain";
import Layout from "./components/Layout";
import "./App.css";

function ProtectedRoute({
  children,
  permission,
}: {
  children: React.ReactNode;
  /** required permission; without it the user is sent to their home page */
  permission?: string;
}) {
  const { user, loading, can } = useAuth();
  const { t } = useTranslation();
  if (loading) return <p>{t("common.loading")}</p>;
  if (!user) return <Navigate to="/login" />;
  if (permission && !can(permission)) return <Navigate to="/" replace />;
  return <Layout>{children}</Layout>;
}

/** Landing page by role: admins -> datasets dashboard, doctors -> trained models. */
function Home() {
  const { user, can } = useAuth();
  if (!user) return <Navigate to="/login" replace />;
  return <Navigate to={can(PERM.DATASETS_MANAGE) ? "/dashboard" : "/trained-models"} replace />;
}

function AppRoutes() {
  const { user, loading } = useAuth();
  const { t } = useTranslation();
  if (loading) return <p>{t("common.loading")}</p>;

  return (
    <Routes>
      <Route
        path="/login"
        element={user ? <Navigate to="/" /> : <Login />}
      />
      <Route
        path="/dashboard"
        element={
          <ProtectedRoute permission={PERM.DATASETS_MANAGE}>
            <Dashboard />
          </ProtectedRoute>
        }
      />
      <Route
        path="/manage/datasets"
        element={
          <ProtectedRoute permission={PERM.DATASETS_MANAGE}>
            <Datasets />
          </ProtectedRoute>
        }
      />
      <Route
        path="/manage/users"
        element={
          <ProtectedRoute permission={PERM.USERS_MANAGE}>
            <Users />
          </ProtectedRoute>
        }
      />
      <Route
        path="/configure/:id"
        element={
          <ProtectedRoute permission={PERM.DATASETS_MANAGE}>
            <ConfigureDataset />
          </ProtectedRoute>
        }
      />
      <Route
        path="/train/:id"
        element={
          <ProtectedRoute permission={PERM.DATASETS_MANAGE}>
            <TrainDataset />
          </ProtectedRoute>
        }
      />
      <Route
        path="/results/:id"
        element={
          <ProtectedRoute permission={PERM.DATASETS_MANAGE}>
            <TrainingProgress />
          </ProtectedRoute>
        }
      />
      <Route
        path="/trained-models"
        element={
          <ProtectedRoute permission={PERM.MODELS_READ}>
            <SavedModels />
          </ProtectedRoute>
        }
      />
      <Route
        path="/predict/:id"
        element={
          <ProtectedRoute permission={PERM.MODELS_PREDICT}>
            <Predict />
          </ProtectedRoute>
        }
      />
      <Route
        path="/explain/:id"
        element={
          <ProtectedRoute permission={PERM.MODELS_EXPLAIN}>
            <Explain />
          </ProtectedRoute>
        }
      />
      <Route path="/" element={<Home />} />
      <Route path="*" element={<Navigate to="/" />} />
    </Routes>
  );
}

function App() {
  return (
    <BrowserRouter>
      <AuthProvider>
        <AppRoutes />
      </AuthProvider>
    </BrowserRouter>
  );
}

export default App;