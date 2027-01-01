# Run from the `deploy` directory

From a clean checkout, install [uv](https://docs.astral.sh/uv/) and run:

```sh
uv venv --python 3.13
uv pip install -r requirements.txt -r requirements-dev.txt
uv run --no-project python -m pytest -q tests
uv run --no-project uvicorn app.main:app --port 8000
```

In a second terminal, also in `deploy`, set `API_URL=http://127.0.0.1:8000` (`export API_URL=http://127.0.0.1:8000` in Bash, `$env:API_URL="http://127.0.0.1:8000"` in PowerShell) and run `uv run --no-project streamlit run ui/streamlit_app.py`. Open http://localhost:8501 and http://localhost:8000/docs. With no API_URL the UI uses the model in process.

Alternatively run `docker build -t paysim-demo .` then `docker run --rm -p 7860:7860 paysim-demo`. Caddy serves Streamlit and its WebSocket at `/` and FastAPI at `/docs`, `/score`, `/score_batch`, `/model-info` and `/health` on the same port. `APP_MODE=api` and `APP_MODE=ui` run a single service instead.

## Monitoring replay

```sh
uv run --no-project python -m monitoring.run --source real --window 24 --delay 1
uv run --no-project python -m monitoring.run --scenario evasion --start 20 --window 4 --delay 1
```

Each command replaces the outputs under `reports/`. Despite their `_sample` suffix, the four Parquet files hold all 208,896 validation and 89,688 test rows and their frozen predictions. The UI's data selector switches between PaySim and a separate synthetic simulation. See `monitoring/triggers.json`: windows below 150 rows are skipped. Strong drift can trigger immediately even before labels arrive. Recommendations do not change the model or thresholds.
