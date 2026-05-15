# 3DITA Backend Stub

This backend is a local FastAPI stub to let the frontend run in "real mode" without the full ML backend.

## Install

```powershell
cd backend
python -m pip install -r requirements.txt
```

## Run

```powershell
cd backend
python -m uvicorn main:app --reload --host 0.0.0.0 --port 8010
```

## Supported endpoints

- `GET /health`
- `POST /api/reconstruct`
- `GET /api/job/{job_id}`
- `WS /ws/job/{job_id}`

The backend simulates reconstruction progress and returns sample `.ply` files.
