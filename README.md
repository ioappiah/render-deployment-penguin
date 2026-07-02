# Penguin Species Classifier — ML on Render

A runnable end-to-end example: train a multiclass classifier on the Palmer
Penguins dataset and deploy it as a public FastAPI web service on Render.

## Run locally
```bash
pip install -r requirements.txt
python train.py                 # writes app/penguin_model.pkl
pytest -q                       # 4 tests should pass
uvicorn app.main:app --reload   # http://127.0.0.1:8000/docs
```

## Deploy on Render
1. Push this repo to GitHub (commit `app/penguin_model.pkl` — Render's disk is ephemeral).
2. Render dashboard -> Add New -> **Web Service** (not Static Site) -> connect the repo.
3. Build Command: `pip install -r requirements.txt`
   Start Command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
   Instance: Free.
4. Deploy, then check `https://<service>.onrender.com/health`.

Or commit `render.yaml` and use **New -> Blueprint** for one-click setup.

See `penguin-render-tutorial.md` for the full write-up.
