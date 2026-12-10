---
title: Fraud Scoring & Analyst Console
emoji: 🛡️
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---
# Fraud Scoring API + Analyst Review Queue (Module 6)

Includes Module 7 monitoring (`monitoring/`, screen "📈 Monitoring", `python -m monitoring.run`).

Champion from Module 5: `XGBoost_Tuned_under10` + Platt calibration, 3-tier policy
(`T_review=0.010`, `T_block=0.340`) read from `artifacts/model_config.json`.

| Part | What |
|---|---|
| `app/` | FastAPI: `POST /score`, `POST /score_batch`, `GET /health`, `GET /model-info` (docs at `/docs`) |
| `ui/streamlit_app.py` | Fraud-analyst review queue replaying a **synthetic** stream, SHAP reasons, cost vs baselines |
| `tests/` | Parity with the executed Module 5 notebook + API validation |

## Run locally
```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q tests                    # parity + API tests
APP_MODE=all PORT=7860 ./start.sh            # UI on :7860, API internal on :8000
APP_MODE=api PORT=8000 ./start.sh            # API only (public)
```
```bash
curl -X POST localhost:8000/score -H 'content-type: application/json' -d '{
 "type":"TRANSFER","amount":3500000,"hour_of_day":3,"dest_prior_tx_count":0,
 "account_age":"<30d","device_status":"suspicious","failed_attempts":"2-3",
 "addr_mismatch":"mismatch","ip_billing_dist":"foreign_far"}'
```
Omitted risk signals fall back to the lowest-risk value and are listed in `defaults_used`.

## Deploy on Hugging Face Spaces (free)
1. Create a Space → SDK **Docker** (blank). Use this folder's `README.md` as the Space README.
2. `git remote add space https://huggingface.co/spaces/<user>/<space>` then `git push space main`
   (log in with an HF write token as the password; never commit the token).
3. One Space runs UI + API (`APP_MODE=all`): only the UI is public.
   For a **public API**, create a 2nd Space from the same repo with Variable `APP_MODE=api`,
   and set `API_URL=https://<user>-<api-space>.hf.space` on the UI Space with `APP_MODE=ui`.

## Known limits
- Per-destination count state lives in RAM and resets on restart (use Redis/feature store in production).
- Free Spaces sleep when idle; first request after sleep takes a few seconds.
- Demo can replay a small real Test sample (`data/`) or a synthetic stream; synthetic labels are simulated.
- Scores are logged to `SCORE_LOG` (JSONL) as input for Module 7 monitoring.
