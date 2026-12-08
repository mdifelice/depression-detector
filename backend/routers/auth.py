from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import RedirectResponse
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token
from google_auth_oauthlib.flow import Flow

import users_service
from auth import get_current_user, verify_google_token
from config import (
    DEV_LOGIN,
    DISABLE_AUTH,
    FRONTEND_URL,
    GOOGLE_CLIENT_ID,
    GOOGLE_CLIENT_SECRET,
    GOOGLE_REDIRECT_URI,
)
from db import SessionLocal, database_enabled
from models import CurrentUser, DevLoginRequest
from permissions import permissions_of

router = APIRouter(prefix="/auth", tags=["auth"])

_GOOGLE_CLIENT_CONFIG = {
    "web": {
        "client_id": GOOGLE_CLIENT_ID,
        "client_secret": GOOGLE_CLIENT_SECRET,
        "auth_uri": "https://accounts.google.com/o/oauth2/auth",
        "token_uri": "https://oauth2.googleapis.com/token",
    }
}
_GOOGLE_SCOPES = [
    "openid",
    "https://www.googleapis.com/auth/userinfo.email",
    "https://www.googleapis.com/auth/userinfo.profile",
]


def _google_flow() -> Flow:
    flow = Flow.from_client_config(_GOOGLE_CLIENT_CONFIG, scopes=_GOOGLE_SCOPES)
    flow.redirect_uri = GOOGLE_REDIRECT_URI
    return flow


def _start_session(request: Request, email: str, name: str = "", picture: str = "") -> int:
    """Log in an existing, active user (users are created by an admin, not on first login)."""
    if not database_enabled():
        raise HTTPException(status_code=503, detail="Database not configured")
    with SessionLocal() as db:
        user = users_service.get_by_email(db, email)
        if user is None or not user.is_active:
            raise HTTPException(status_code=403, detail="User not authorized. Contact an administrator.")
        users_service.record_login(db, user, name, picture)
        request.session.clear()
        request.session["user_id"] = user.id
        return user.id


def _current_user_response(request: Request) -> CurrentUser:
    user = get_current_user(request)
    if DISABLE_AUTH:
        return CurrentUser(**user.model_dump(), role="admin", permissions=["*:*"])
    role = users_service.role_of(user.email)
    return CurrentUser(**user.model_dump(), role=role, permissions=permissions_of(user.email))


@router.get("/config")
async def auth_config():
    """Public: tells the login page which login methods are available."""
    return {
        "dev_login": DEV_LOGIN,
        "dev_users": [
            {"email": u["email"], "role": u["role"]} for u in users_service.DEV_USERS
        ] if DEV_LOGIN else [],
    }


@router.get("/login")
async def login():
    authorization_url, _ = _google_flow().authorization_url(
        access_type="offline",
        include_granted_scopes="true",
    )
    return RedirectResponse(url=authorization_url)


@router.get("/callback")
async def callback(request: Request):
    code = request.query_params.get("code")
    if not code:
        raise HTTPException(status_code=400, detail="Missing authorization code")

    flow = _google_flow()
    flow.fetch_token(code=code)
    idinfo = id_token.verify_oauth2_token(
        flow.credentials.id_token, google_requests.Request(), GOOGLE_CLIENT_ID
    )
    _start_session(request, idinfo.get("email", ""), idinfo.get("name", ""), idinfo.get("picture", ""))
    return RedirectResponse(url=f"{FRONTEND_URL}/")


@router.post("/login-token", response_model=CurrentUser)
async def login_with_token(request: Request):
    body = await request.json()
    token = body.get("token")
    if not token:
        raise HTTPException(status_code=400, detail="Missing token")

    idinfo = verify_google_token(token)
    _start_session(request, idinfo.get("email", ""), idinfo.get("name", ""), idinfo.get("picture", ""))
    return _current_user_response(request)


@router.post("/dev-login", response_model=CurrentUser)
async def dev_login(request: Request, payload: DevLoginRequest):
    """Dev only (DEV_LOGIN=true): log in as an existing user without Google."""
    if not DEV_LOGIN:
        raise HTTPException(status_code=404, detail="Not found")
    _start_session(request, payload.email)
    return _current_user_response(request)


@router.post("/logout")
async def logout(request: Request):
    request.session.clear()
    return {"message": "Logged out"}


@router.get("/me", response_model=CurrentUser)
async def me(request: Request):
    return _current_user_response(request)
