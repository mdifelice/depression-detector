# Sistema de apoyo a la decisión clínica para el diagnóstico de depresión

A web application for uploading, configuring, training, and evaluating datasets for depression detection analysis.

## Project Structure

```
depression-detector/
├── backend/                  # FastAPI backend
│   ├── routers/              # auth, datasets and models endpoints
│   ├── training/             # preprocessing, feature engineering, evaluation
│   ├── cli.py                # whitelist management CLI
│   └── requirements.txt
├── frontend/                 # React + TypeScript + Vite app
│   └── src/
│       ├── components/       # Layout, AppHeader, RichTextEditor, ...
│       ├── contexts/
│       ├── i18n/locales/     # en.json, es.json
│       ├── pages/            # Dashboard, Configure, Train, Results, Predict, Explain
│       └── utils/            # sanitizeHtml.ts
├── data/                     # datasets, metadata, results (gitignored)
├── models/                   # trained model artifacts (gitignored)
├── .github/workflows/ci.yml  # lint + build + compileall
├── .opencode/                # OpenCode agents, commands and skill
├── AGENTS.md                 # instructions for every agent
├── CONTRIBUTING.md           # branching, PR and review workflow
├── opencode.jsonc            # OpenCode V2 configuration
└── docker-compose.yml
```

## Features

- Google OAuth login with an email whitelist. For local development, `DISABLE_AUTH=true` makes `/auth/me` and protected endpoints return a test user; `/auth/login-token` and `/auth/callback` still verify the Google token and whitelist.
- CSV/XLSX upload (up to 100 MB) and per-dataset **name** plus **HTML description** with a basic editor (bold, italic, underline, lists, link, clear formatting). Descriptions are sanitized before rendering.
- Dataset configuration: target column, positive values, ignored/nullable/categorical/multi-value columns.
- Background training with 17 scikit-learn/XGBoost classifiers, optional Grid/RandomizedSearchCV tuning, cross-validation, feature engineering, scaling, correlation filtering, class balancing and best-model selection.
- Results page with per-model metrics, logs and charts. Charts are served by the backend under `/static` and resolved in the UI through `assetUrl()`.
- Predict and Explain pages for trained datasets. There is no `/trained-models` UI page; the `/models` API powers these pages.
- Shared `Layout` with header/subtitle/actions and footer, clickable logo/title, and English/Spanish strings in both locale files.

## Prerequisites

- **Python 3.13** for the local virtualenv (the Docker image also uses 3.13).
- **Node.js 22+** (Vite 8 requires at least 20.19 or 22.12; CI and Docker use 22).
- A Google Cloud project with OAuth 2.0 credentials, unless you run local development with `DISABLE_AUTH=true`.

## Setup

### 1. Google Cloud OAuth

1. Open the [Google Cloud Console](https://console.cloud.google.com/) and select your project.
2. Configure the **OAuth consent screen**.
3. Create an **OAuth 2.0 Client ID** of type **Web application**.
4. Add authorized JavaScript origins:
   - `http://localhost:5173` and `http://127.0.0.1:5173` for local development
   - `http://localhost` for Docker
5. Add authorized redirect URIs:
   - `http://127.0.0.1:8000/auth/callback` for local development (`http://localhost:8000/auth/callback` also works if you use `localhost` consistently)
   - `http://localhost/auth/callback` for Docker
6. Put the client ID and secret in the root `.env` (see below). The client ID also goes in `frontend/.env.local` as `VITE_GOOGLE_CLIENT_ID`. Never expose the client secret to the frontend.

> The old "Google+ API" no longer exists; it is not needed for this app.

### 2. Backend

Create the shared virtualenv and install dependencies:

```bash
mkdir -p ~/.local/share/depression-detector
python3.13 -m venv ~/.local/share/depression-detector/venv
source ~/.local/share/depression-detector/venv/bin/activate
pip install -r backend/requirements.txt
```

Create the root `.env` from the example and adjust it for local development:

```bash
cp .env.example .env
```

```dotenv
GOOGLE_CLIENT_ID=your-client-id
GOOGLE_CLIENT_SECRET=your-client-secret
GOOGLE_REDIRECT_URI=http://127.0.0.1:8000/auth/callback
SECRET_KEY=change-me-in-production
FRONTEND_URL=http://127.0.0.1:5173
ALLOWED_ORIGINS=http://127.0.0.1:5173
# Optional for local work only. Remove before deploying with Docker:
DISABLE_AUTH=true
```

> `.env.example` ships Docker-oriented values for `GOOGLE_REDIRECT_URI` and `FRONTEND_URL`. Change them as above when running the backend directly. Use the **same loopback host** (`127.0.0.1`) for the UI, the API and the OAuth callback: mixing `localhost` and `127.0.0.1` makes the session cookie cross-site and breaks real Google login.

Run the backend from `backend/`, exporting the root env into the shell first:

```bash
cd backend
set -a; source ../.env; set +a
python main.py
```

The API listens on `http://localhost:8000`; `GET /health` is available for checks.

### 3. Frontend

```bash
cd frontend
npm ci
cp .env.example .env.local
```

Add the API URL to `frontend/.env.local`:

```dotenv
VITE_GOOGLE_CLIENT_ID=your-client-id
VITE_API_URL=http://127.0.0.1:8000
```

Run the dev server:

```bash
npm run dev -- --host 127.0.0.1
```

The UI is at `http://127.0.0.1:5173`; make sure that origin is authorized in Google Cloud and in `ALLOWED_ORIGINS` as shown above. `VITE_API_URL` is required locally because the Vite dev server does not proxy API calls.

### 4. Whitelist Management

Only whitelisted emails can log in. The CLI writes to `data/whitelist.json` in the repo root; it currently ignores a custom `DATA_DIR`:

```bash
cd backend

# Add an email
python cli.py add user@example.com

# Remove an email
python cli.py remove user@example.com

# List all whitelisted emails
python cli.py list
```

## Development workflow

- Read `AGENTS.md` and `CONTRIBUTING.md` before making changes.
- Use one branch and one worktree per task under `~/code/worktrees` (outside the iCloud-synced folder); never commit directly to `master`.
- Agents never push: a human reviews, verifies and pushes after CI is green.
- In OpenCode use `/plan` before non-trivial changes, `/review` for the diff and `/verify` before merging.
- Load the `dataset-schema-change` skill when touching dataset metadata fields.
- Keep TypeScript types in `frontend/src/api.ts` aligned with the Pydantic models in `backend/models.py`.
- Add every user-facing string to both `frontend/src/i18n/locales/en.json` and `es.json`.
- Never pass user-authored HTML directly to `dangerouslySetInnerHTML`; use `sanitizeHtml()`.
- Dataset configuration is persisted in `DATA_DIR/{id}.metadata.json`; preserve existing fields when adding new ones.

### Verification

Required before commit:

```bash
npm --prefix frontend run lint
npm --prefix frontend run build
python3 -m compileall -q backend
```

If the UI changed, also smoke-test the affected pages in a browser. OpenCode users can run `/verify`.

## Docker Deployment

Build and run the full stack:

```bash
cp .env.example .env
# edit .env with your Google OAuth credentials and production settings
# remove DISABLE_AUTH=true if you copied it from the local-development example
docker compose up --build
```

> `DISABLE_AUTH=true` must not be present in a deployed `.env`: it makes `/auth/me` and protected endpoints accept any request.

The app is available at `http://localhost`. To use a different port, update the `ports` mapping in `docker-compose.yml` **and** update `GOOGLE_REDIRECT_URI`, `FRONTEND_URL`, `ALLOWED_ORIGINS` and the URIs in Google Cloud Console:

```yaml
ports:
  - "3000:80"   # access at http://localhost:3000
```

The frontend image is built with an empty `VITE_API_URL` because nginx proxies `/auth`, `/datasets`, `/models`, `/static` and `/health` to the backend. Data and trained models persist in the `app-data` and `app-models` Docker volumes.

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `GOOGLE_CLIENT_ID` | Google OAuth client ID | — |
| `GOOGLE_CLIENT_SECRET` | Google OAuth client secret | — |
| `GOOGLE_REDIRECT_URI` | OAuth callback URL | `http://localhost:8000/auth/callback` |
| `SECRET_KEY` | Session encryption key | `change-me-in-production` |
| `FRONTEND_URL` | Frontend base URL for redirects | `http://localhost:5173` |
| `ALLOWED_ORIGINS` | Comma-separated CORS origins | `http://localhost:5173` |
| `DATA_DIR` | Dataset metadata, uploads and results | `<repo>/data` |
| `MODELS_DIR` | Trained model artifacts | `<repo>/models` |
| `DISABLE_AUTH` | Use a test user instead of Google auth | `false` |
| `VITE_GOOGLE_CLIENT_ID` | Frontend Google OAuth client ID | — |
| `VITE_API_URL` | Backend base URL used by the frontend | empty (relative URLs) |

### Whitelist Management (Docker)

```bash
docker compose exec backend python cli.py add user@example.com
docker compose exec backend python cli.py list
docker compose exec backend python cli.py remove user@example.com
```

## API Endpoints

### Authentication

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/auth/login` | Google OAuth login (redirect) |
| GET | `/auth/callback` | OAuth callback |
| POST | `/auth/login-token` | Login with Google ID token |
| POST | `/auth/logout` | Logout |
| GET | `/auth/me` | Get current user |

### Datasets

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/datasets` | Upload a dataset (CSV/XLSX) |
| GET | `/datasets` | List the user's datasets |
| GET | `/datasets/{id}` | Get dataset metadata, including `name` and `description` |
| GET | `/datasets/{id}/columns` | Get columns, sample, null counts and row count |
| GET | `/datasets/{id}/columns/{column}/values` | Get distinct values for a column |
| PATCH | `/datasets/{id}` | Update configuration, name or description |
| DELETE | `/datasets/{id}` | Delete a dataset |

### Training

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/datasets/{id}/training` | Get training settings |
| GET | `/datasets/{id}/training/models` | List available models |
| PATCH | `/datasets/{id}/training` | Update training settings |
| POST | `/datasets/{id}/train` | Start background training job |
| GET | `/datasets/{id}/train/status` | Get job status/progress |
| GET | `/datasets/{id}/train/logs` | Get training logs |
| GET | `/datasets/{id}/train/results` | Get per-model evaluation results |
| GET | `/datasets/{id}/train/charts` | Get chart URLs |

### Models (prediction and explanation)

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/models` | List trained models |
| GET | `/models/{dataset_id}` | Get a saved model's info |
| GET | `/models/{dataset_id}/schema` | Get prediction form schema |
| GET | `/models/{dataset_id}/sample-rows` | Get sample rows for prediction |
| POST | `/models/{dataset_id}/predict` | Make a prediction |
| POST | `/models/{dataset_id}/explain-record` | Explain a single record |
| GET | `/models/{dataset_id}/prediction-logs` | Get prediction history |
| GET | `/models/{dataset_id}/explanation` | Get global explanation data |
| DELETE | `/models/{dataset_id}` | Delete a saved model |

### Other

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| GET | `/static/{path}` | Dataset charts and other generated assets |

Training runs as a background job supporting 17 sklearn/XGBoost classifiers, optional hyperparameter tuning (Grid/RandomizedSearchCV), cross-validation, feature engineering (datetime, one-hot, ordinal, multi-value), scaling, correlation filtering, class balancing (SMOTE/RandomUnderSampler), and best-model selection (highest AUC among models with F1 >= 0.7, else highest AUC). Charts and logs are stored per dataset under `data/{id}/`; the serialized model is stored under `models/{id}.joblib`.
