import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("DATA_DIR", str(BASE_DIR.parent / "data")))
MODELS_DIR = Path(os.getenv("MODELS_DIR", str(BASE_DIR.parent / "models")))

GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "")
GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET", "")
GOOGLE_REDIRECT_URI = os.getenv("GOOGLE_REDIRECT_URI", "http://localhost:8000/auth/callback")

SECRET_KEY = os.getenv("SECRET_KEY", "change-me-in-production")
SESSION_MAX_AGE = 60 * 60 * 24 * 7  # 7 days

ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "http://localhost:5173").split(",")
FRONTEND_URL = os.getenv("FRONTEND_URL", "http://localhost:5173")
DISABLE_AUTH = os.getenv("DISABLE_AUTH", "false").lower() == "true"
# Dev only: seeds the sample users (admin@example.com, doctor@example.com) and enables
# POST /auth/dev-login to log in as them without Google. Never enable in production.
DEV_LOGIN = os.getenv("DEV_LOGIN", "false").lower() == "true"

# MySQL. DATABASE_URL wins if set; otherwise it is built from the MYSQL_* vars
# (the same vars the mysql Docker image reads). No host -> database disabled.
MYSQL_HOST = os.getenv("MYSQL_HOST", "")
MYSQL_PORT = int(os.getenv("MYSQL_PORT", "3306"))
MYSQL_DATABASE = os.getenv("MYSQL_DATABASE", "")
MYSQL_USER = os.getenv("MYSQL_USER", "")
MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "")
DATABASE_URL = os.getenv("DATABASE_URL", "")

ALLOWED_EXTENSIONS = {"csv", "xlsx"}
MAX_UPLOAD_SIZE = 100 * 1024 * 1024  # 100 MB
