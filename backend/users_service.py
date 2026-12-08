"""User and role operations shared by the API (routers/users.py), the CLI and dev seeding.

A user has exactly one role, stored as a Casbin grouping policy `g, <email>, <role>`.
"""
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from db_models import User
from permissions import ADMIN_ROLE, DOCTOR_ROLE, get_enforcer, roles_of, subject

# Created when DEV_LOGIN=true (or `python cli.py seed-dev`); log in with the dev buttons.
DEV_USERS = [
    {"email": "admin@example.com", "name": "Dev Admin", "role": ADMIN_ROLE},
    {"email": "doctor@example.com", "name": "Dev Doctor", "role": DOCTOR_ROLE},
]


class UserError(ValueError):
    """Invalid operation (unknown role, duplicate email, last admin...)."""


def available_roles() -> list[str]:
    """Roles = subjects that have at least one permission policy."""
    return sorted(get_enforcer().get_all_subjects())


def role_of(email: str) -> str | None:
    roles = roles_of(email)
    return roles[0] if roles else None


def to_dict(user: User) -> dict:
    return {
        "id": user.id,
        "email": user.email,
        "name": user.name,
        "picture": user.picture,
        "role": role_of(user.email),
        "is_active": user.is_active,
        "created_at": user.created_at.isoformat() if user.created_at else None,
        "last_login_at": user.last_login_at.isoformat() if user.last_login_at else None,
    }


def get_by_email(db: Session, email: str) -> User | None:
    return db.scalar(select(User).where(User.email == subject(email)))


def get_by_id(db: Session, user_id: int) -> User | None:
    return db.get(User, user_id)


def list_users(db: Session) -> list[User]:
    return list(db.scalars(select(User).order_by(User.email)))


def _check_role(role: str):
    if role not in available_roles():
        raise UserError(f"Unknown role '{role}'. Available: {', '.join(available_roles())}")


def _active_admins(db: Session) -> set[str]:
    admins = set(get_enforcer().get_users_for_role(ADMIN_ROLE))
    active = {u.email for u in db.scalars(select(User).where(User.is_active.is_(True)))}
    return admins & active


def _ensure_not_last_admin(db: Session, user: User):
    if _active_admins(db) == {user.email}:
        raise UserError("Can't remove the last active admin")


def create_user(db: Session, email: str, role: str, name: str = "") -> User:
    email = subject(email.strip())
    if not email or "@" not in email:
        raise UserError("Invalid email")
    _check_role(role)
    if get_by_email(db, email):
        raise UserError(f"User '{email}' already exists")
    user = User(email=email, name=name or "", picture="", is_active=True)
    db.add(user)
    db.commit()
    db.refresh(user)
    set_role(db, user, role)
    return user


def set_role(db: Session, user: User, role: str):
    _check_role(role)
    if role != ADMIN_ROLE and role_of(user.email) == ADMIN_ROLE:
        _ensure_not_last_admin(db, user)
    enforcer = get_enforcer()
    enforcer.delete_roles_for_user(user.email)
    enforcer.add_role_for_user(user.email, role)


def set_active(db: Session, user: User, active: bool):
    if not active and role_of(user.email) == ADMIN_ROLE:
        _ensure_not_last_admin(db, user)
    user.is_active = active
    db.commit()


def delete_user(db: Session, user: User):
    if role_of(user.email) == ADMIN_ROLE:
        _ensure_not_last_admin(db, user)
    get_enforcer().delete_roles_for_user(user.email)
    db.delete(user)
    db.commit()


def record_login(db: Session, user: User, name: str, picture: str):
    user.name = name or user.name
    user.picture = picture or user.picture
    user.last_login_at = datetime.now(timezone.utc)
    db.commit()


def seed_dev_users(db: Session) -> list[str]:
    """Idempotent: creates the sample users that don't exist yet. Returns the created emails."""
    created = []
    for spec in DEV_USERS:
        if not get_by_email(db, spec["email"]):
            create_user(db, spec["email"], spec["role"], spec["name"])
            created.append(spec["email"])
    return created
