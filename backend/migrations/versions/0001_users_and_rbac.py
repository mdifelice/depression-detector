"""users table, casbin_rule table and the default admin/doctor permissions

Revision ID: 0001
Revises:
Create Date: 2026-12-08
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# Seeded once; afterwards roles/permissions are data (editable from the admin UI).
# Keep in sync with permissions.DEFAULT_POLICIES.
DEFAULT_POLICIES = [
    ("admin", "*", "*"),
    ("doctor", "models", "read"),
    ("doctor", "models", "predict"),
    ("doctor", "models", "sample"),
]


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("email", sa.String(255), nullable=False),
        sa.Column("name", sa.String(255), nullable=False, server_default=""),
        sa.Column("picture", sa.String(1024), nullable=False, server_default=""),
        sa.Column("is_active", sa.Boolean, nullable=False, server_default=sa.true()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("last_login_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_users_email", "users", ["email"], unique=True)

    # Columns expected by casbin-sqlalchemy-adapter's CasbinRule.
    casbin_rule = op.create_table(
        "casbin_rule",
        sa.Column("id", sa.Integer, primary_key=True),
        *[sa.Column(c, sa.String(255), nullable=True) for c in ("ptype", "v0", "v1", "v2", "v3", "v4", "v5")],
    )
    op.bulk_insert(
        casbin_rule,
        [{"ptype": "p", "v0": sub, "v1": obj, "v2": act} for sub, obj, act in DEFAULT_POLICIES],
    )


def downgrade() -> None:
    op.drop_table("casbin_rule")
    op.drop_index("ix_users_email", table_name="users")
    op.drop_table("users")
