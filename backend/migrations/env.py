from alembic import context
from casbin_sqlalchemy_adapter.adapter import CasbinRule

import db_models  # noqa: F401  (registers the tables on Base.metadata)
from db import Base, engine

# Both our tables and the Casbin adapter's casbin_rule table, for --autogenerate.
target_metadata = [Base.metadata, CasbinRule.metadata]

if engine is None:
    raise RuntimeError("Database not configured: set MYSQL_HOST (or DATABASE_URL)")

with engine.connect() as connection:
    context.configure(connection=connection, target_metadata=target_metadata)
    with context.begin_transaction():
        context.run_migrations()
