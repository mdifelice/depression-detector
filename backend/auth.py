from fastapi import HTTPException, Request
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token

from config import DISABLE_AUTH, GOOGLE_CLIENT_ID
from db import SessionLocal, database_enabled
from models import User

# Used when DISABLE_AUTH=true (e.g. the single-container Render deploy, which has no
# database). permissions.can() lets it do everything.
DISABLED_AUTH_USER = User(id=0, email="test@localhost", name="Test User", picture="")


def verify_google_token(token: str) -> dict:
    try:
        return id_token.verify_oauth2_token(token, google_requests.Request(), GOOGLE_CLIENT_ID)
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid Google token")


def get_current_user(request: Request) -> User:
    """The logged-in user, reloaded from the database on every request so a role change or
    deactivation applies immediately. Cached on request.state for the rest of the request."""
    if DISABLE_AUTH:
        return DISABLED_AUTH_USER
    cached = getattr(request.state, "user", None)
    if cached is not None:
        return cached

    user_id = request.session.get("user_id")
    if user_id is None:
        raise HTTPException(status_code=401, detail="Not authenticated")
    if not database_enabled():
        raise HTTPException(status_code=503, detail="Database not configured")

    from db_models import User as DbUser

    with SessionLocal() as db:
        db_user = db.get(DbUser, user_id)
        if db_user is None or not db_user.is_active:
            request.session.clear()
            raise HTTPException(status_code=401, detail="Not authenticated")
        user = User(id=db_user.id, email=db_user.email, name=db_user.name, picture=db_user.picture)

    request.state.user = user
    return user
