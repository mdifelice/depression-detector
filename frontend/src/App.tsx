import { BrowserRouter, Routes, Route, Navigate } from "react-router-dom";
import { useTranslation } from "react-i18next";
import { AuthProvider, useAuth } from "./contexts/AuthContext";
import Login from "./pages/Login";
import Dashboard from "./pages/Dashboard";
import ConfigureDataset from "./pages/ConfigureDataset";
import TrainDataset from "./pages/TrainDataset";
import TrainingProgress from "./pages/TrainingProgress";
import Predict from "./pages/Predict";
import Explain from "./pages/Explain";
import Layout from "./components/Layout";
import "./App.css";

function ProtectedRoute({ children }: { children: React.ReactNode }) {
  const { user, loading } = useAuth();
  const { t } = useTranslation();
  if (loading)
    return (
      <Layout>
        <p>{t("common.loading")}</p>
      </Layout>
    );
  if (!user) return <Navigate to="/login" />;
  return <>{children}</>;
}

function AppRoutes() {
  const { user, loading } = useAuth();
  const { t } = useTranslation();
  if (loading)
    return (
      <Layout>
        <p>{t("common.loading")}</p>
      </Layout>
    );

  return (
    <Routes>
      <Route
        path="/login"
        element={user ? <Navigate to="/dashboard" /> : <Login />}
      />
      <Route
        path="/dashboard"
        element={
          <ProtectedRoute>
            <Dashboard />
          </ProtectedRoute>
        }
      />
      <Route
        path="/configure/:id"
        element={
          <ProtectedRoute>
            <ConfigureDataset />
          </ProtectedRoute>
        }
      />
      <Route
        path="/train/:id"
        element={
          <ProtectedRoute>
            <TrainDataset />
          </ProtectedRoute>
        }
      />
      <Route
        path="/results/:id"
        element={
          <ProtectedRoute>
            <TrainingProgress />
          </ProtectedRoute>
        }
      />
      <Route
        path="/predict/:id"
        element={
          <ProtectedRoute>
            <Predict />
          </ProtectedRoute>
        }
      />
      <Route
        path="/explain/:id"
        element={
          <ProtectedRoute>
            <Explain />
          </ProtectedRoute>
        }
      />
      <Route path="*" element={<Navigate to="/dashboard" />} />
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