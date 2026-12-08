import logging
from contextlib import asynccontextmanager

import uvicorn
from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from starlette.middleware.sessions import SessionMiddleware

from auth import get_current_user
from config import ALLOWED_ORIGINS, DATA_DIR, DEV_LOGIN, MODELS_DIR, SECRET_KEY
from db import SessionLocal, check_connection, database_enabled, engine, run_migrations
from models import User
from permissions import Action, Resource, can, get_enforcer
from routers.auth import router as auth_router
from routers.datasets import router as datasets_router
from routers.models import router as models_router
from routers.users import router as users_router

logger = logging.getLogger("uvicorn.error")


def _init_database():
    """Apply migrations, load the Casbin policies and (dev) seed the sample users.
    Failures are logged instead of crashing, so the app still serves /health."""
    if not database_enabled():
        logger.info("Database: disabled (no MYSQL_HOST)")
        return
    try:
        run_migrations()
        get_enforcer()
        if DEV_LOGIN:
            import users_service

            with SessionLocal() as db:
                created = users_service.seed_dev_users(db)
            logger.warning(
                "DEV_LOGIN is enabled: never use it in production. "
                f"Sample users: {[u['email'] for u in users_service.DEV_USERS]}"
                + (f" (created {created})" if created else "")
            )
        logger.info("Database: ok (migrations applied)")
    except Exception:
        logger.exception("Database initialisation failed")


@asynccontextmanager
async def lifespan(app: FastAPI):
    _init_database()
    yield
    if engine is not None:
        engine.dispose()


app = FastAPI(title="Depression Detector API", lifespan=lifespan)

app.add_middleware(
    SessionMiddleware,
    secret_key=SECRET_KEY,
    session_cookie="session",
    max_age=60 * 60 * 24 * 7,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)
app.include_router(datasets_router)
app.include_router(models_router)
app.include_router(users_router)

DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


@app.get("/static/{dataset_id}/charts/{name}")
async def chart(dataset_id: str, name: str, user: User = Depends(get_current_user)):
    """Training (ROC/confusion) and SHAP chart images. Only charts are served: the rest of
    DATA_DIR holds the uploaded datasets."""
    if not (can(user, Resource.DATASETS, Action.MANAGE) or can(user, Resource.MODELS, Action.EXPLAIN)):
        raise HTTPException(status_code=403, detail="You don't have permission to do this")
    charts_dir = (DATA_DIR / dataset_id / "charts").resolve()
    path = (charts_dir / name).resolve()
    if path.parent != charts_dir or path.suffix.lower() != ".png" or not path.is_file():
        raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(path)


@app.get("/health")
async def health():
    # Always 200 so the app stays up without a database (e.g. the Render deploy).
    return {"status": "ok", "database": check_connection()}


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
