"""Role-based access control with Casbin (policies stored in MySQL via casbin-sqlalchemy-adapter).

Endpoints declare what they need with `Depends(require(Resource.X, Action.Y))`.
Which role may do what is data (casbin_rule rows), seeded by the first Alembic migration:

    admin  -> *, *            (everything)
    doctor -> models: read, predict, sample

so roles/permissions can later be edited from an admin UI without code changes.
"""
from pathlib import Path

import casbin
from casbin_sqlalchemy_adapter import Adapter
from fastapi import HTTPException, Request

from auth import get_current_user
from config import DISABLE_AUTH
from db import engine
from models import User

MODEL_PATH = Path(__file__).resolve().parent / "rbac_model.conf"


class Resource:
    DATASETS = "datasets"   # upload, configure, train, results, training charts
    MODELS = "models"       # trained models
    USERS = "users"         # users and roles management


class Action:
    MANAGE = "manage"
    READ = "read"
    PREDICT = "predict"
    SAMPLE = "sample"       # real training rows to prefill the predict form
    EXPLAIN = "explain"     # global SHAP explanation
    LOGS = "logs"           # prediction logs
    DELETE = "delete"


ADMIN_ROLE = "admin"
DOCTOR_ROLE = "doctor"

DEFAULT_POLICIES: list[tuple[str, str, str]] = [
    (ADMIN_ROLE, "*", "*"),
    (DOCTOR_ROLE, Resource.MODELS, Action.READ),
    (DOCTOR_ROLE, Resource.MODELS, Action.PREDICT),
    (DOCTOR_ROLE, Resource.MODELS, Action.SAMPLE),
]

POLICY_RELOAD_SECONDS = 5

_enforcer: casbin.SyncedEnforcer | None = None


def get_enforcer() -> casbin.SyncedEnforcer:
    global _enforcer
    if _enforcer is None:
        if engine is None:
            raise HTTPException(status_code=503, detail="Database not configured")
        # Tables are created by Alembic, not by the adapter.
        adapter = Adapter(engine, create_all_models=False)
        _enforcer = casbin.SyncedEnforcer(str(MODEL_PATH), adapter)
        # Changes made through this process's enforcer apply at once; this picks up
        # changes made elsewhere (the CLI, other workers) within a few seconds.
        _enforcer.start_auto_load_policy(POLICY_RELOAD_SECONDS)
    return _enforcer


def subject(email: str) -> str:
    return email.lower()


def roles_of(email: str) -> list[str]:
    return get_enforcer().get_roles_for_user(subject(email))


def permissions_of(email: str) -> list[str]:
    """['models:read', ...] or ['*:*'] for admin."""
    perms = get_enforcer().get_implicit_permissions_for_user(subject(email))
    return sorted({f"{obj}:{act}" for _, obj, act in perms})


def can(user: User, obj: str, act: str) -> bool:
    if DISABLE_AUTH:
        return True
    return bool(get_enforcer().enforce(subject(user.email), obj, act))


def require(obj: str, act: str):
    """FastAPI dependency: 401 if not logged in, 403 if the user's role lacks obj:act."""

    def dependency(request: Request) -> User:
        user = get_current_user(request)
        if not can(user, obj, act):
            raise HTTPException(status_code=403, detail="You don't have permission to do this")
        return user

    return dependency
