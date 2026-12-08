import { createContext, useContext, useState, useEffect, type ReactNode } from "react";
import { authApi, type User } from "../api";
import { hasPermission } from "../permissions";

interface AuthContextType {
  user: User | null;
  loading: boolean;
  login: (token: string) => Promise<void>;
  devLogin: (email: string) => Promise<void>;
  logout: () => Promise<void>;
  can: (permission: string) => boolean;
}

const AuthContext = createContext<AuthContextType>({
  user: null,
  loading: true,
  login: async () => {},
  devLogin: async () => {},
  logout: async () => {},
  can: () => false,
});

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<User | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    authApi
      .me()
      .then((res) => setUser(res.data))
      .catch(() => setUser(null))
      .finally(() => setLoading(false));
  }, []);

  const login = async (token: string) => {
    const res = await authApi.loginWithToken(token);
    setUser(res.data);
  };

  const devLogin = async (email: string) => {
    const res = await authApi.devLogin(email);
    setUser(res.data);
  };

  const logout = async () => {
    await authApi.logout();
    setUser(null);
  };

  const can = (permission: string) => hasPermission(user, permission);

  return (
    <AuthContext.Provider value={{ user, loading, login, devLogin, logout, can }}>
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  return useContext(AuthContext);
}
