# Project instructions

Stack: FastAPI backend in `backend/`, React + TypeScript frontend in `frontend/`.

## Setup

- Backend venv: `~/.local/share/depression-detector/venv` (Python 3.13). Environment comes from the root `.env`.
- Frontend: `frontend/.env.local` defines `VITE_API_URL`.
- Backend: from `backend/`, run with `set -a; source ../.env; set +a` and start `main.py`.
- Frontend: from `frontend/`, run `npm run dev -- --host 127.0.0.1`.

## Verification (required before commit)

- `npm --prefix frontend run lint`
- `npm --prefix frontend run build`
- `python3 -m compileall -q backend`
- If the UI changed, smoke-test the affected pages in a browser.

Use `/verify` in OpenCode to run the standard suite.

## Conventions

- Every user-facing string goes in **both** `frontend/src/i18n/locales/en.json` and `es.json`.
- Types in `frontend/src/api.ts` must mirror the Pydantic models in `backend/models.py`.
- Never pass user-authored HTML straight to `dangerouslySetInnerHTML`; use `sanitizeHtml()` from `src/utils/sanitizeHtml.ts`.
- Backend static assets must go through `assetUrl()` from `frontend/src/api.ts`.
- All authenticated pages use the shared `Layout`; pages pass `subtitle` and `actions` instead of rendering their own `<header>`.
- Dataset configuration is persisted in `DATA_DIR/{id}.metadata.json`; keep existing fields when adding new ones.
- When user-visible functionality, flow, or branding changes, update `README.md` and `docs/depression-detector-brochure-es.pdf` (and any other brochure versions that exist).
- Do not commit `.env`, `data/`, `models/`, `frontend/dist/` or `__pycache__/`.

## Workflow

- One branch and one worktree per task. Never let an agent push; a human pushes after review and verification.
- Use `/plan` before non-trivial changes, `/review` for the diff, and `/verify` before merging.
- Load the `dataset-schema-change` skill when a change touches dataset metadata fields.
- Keep commits small and messages imperative.

## Local environment warning

This checkout has lived inside an iCloud-synced folder, which has reverted edited files to older versions. Keep the working copy outside iCloud (for example `~/code/depression-detector`) when several people or agents work in parallel.
