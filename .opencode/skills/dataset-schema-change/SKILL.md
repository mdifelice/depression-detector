---
description: Use when a change adds, renames or removes a field in dataset metadata persisted in DATA_DIR.
---

# Dataset schema change

Dataset configuration lives in `DATA_DIR/{id}.metadata.json`. Adding a field is easy; losing existing data is not. Follow this order.

## 1. Backend model

- Add the field to the relevant Pydantic model in `backend/models.py` (usually `DatasetMetadata`, `DatasetMetadataUpdate` or `DatasetInfo`).
- Use an explicit default for new optional fields so old metadata files keep loading.
- Never remove a field from a version that has already been written to disk without a migration plan.

## 2. Router

- Update `backend/routers/datasets.py` wherever metadata is read or written so the new field is passed through.
- Keep validation close to the model: the router should not invent default values that the model does not know about.

## 3. Frontend types

- Mirror the change in `frontend/src/api.ts`. The TypeScript shape must match the Pydantic model exactly, including optionality.
- Use `assetUrl()` in `frontend/src/api.ts` for any new backend static asset URL.

## 4. UI

- Update the configure/details form and the dashboard preview to read and write the new field.
- If the field can contain user-authored HTML, sanitize before rendering with `sanitizeHtml()` from `frontend/src/utils/sanitizeHtml.ts`. Never pass raw HTML to `dangerouslySetInnerHTML`.

## 5. i18n

- Add every new user-facing string to both `frontend/src/i18n/locales/en.json` and `frontend/src/i18n/locales/es.json`.

## 6. Verify

- `npm --prefix frontend run lint`
- `npm --prefix frontend run build`
- `python3 -m compileall -q backend`
- Manually check that an existing `DATA_DIR/{id}.metadata.json` without the new field still loads and preserves its other values.
