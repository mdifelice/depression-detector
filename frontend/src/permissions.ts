import type { User } from "./api";

/** Permissions, mirroring backend/permissions.py (Resource:Action). The backend enforces
 * them; the frontend only uses them to hide what the user can't do. */
export const PERM = {
  DATASETS_MANAGE: "datasets:manage",
  MODELS_READ: "models:read",
  MODELS_PREDICT: "models:predict",
  MODELS_SAMPLE: "models:sample",
  MODELS_EXPLAIN: "models:explain",
  MODELS_DELETE: "models:delete",
  USERS_MANAGE: "users:manage",
} as const;

export function hasPermission(user: User | null, permission: string): boolean {
  if (!user) return false;
  const [resource] = permission.split(":");
  return user.permissions.some(
    (p) => p === "*:*" || p === permission || p === `${resource}:*`
  );
}
