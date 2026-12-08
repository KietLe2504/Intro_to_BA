import json, logging, os, time
from datetime import datetime, timezone
from pathlib import Path
from fastapi import FastAPI
from .engine import get_engine
from .schemas import Transaction, ScoreResponse, BatchRequest

LOG = Path(os.environ.get("SCORE_LOG", "logs/scores.jsonl"))
LOG.parent.mkdir(parents=True, exist_ok=True)
app = FastAPI(title="Fraud Scoring API", version="1.0.0",
              description="XGBoost_Tuned_under10 + Platt calibration, 3-tier policy (Module 5 champion).")

def _log(tx, res):  # production log feeds Module 7 monitoring
    try:
        with LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(), "tx": tx, "res": res}) + "\n")
    except OSError:
        logging.warning("score log not writable")

@app.get("/health")
def health():
    get_engine(); return {"status": "ok"}

@app.get("/model-info")
def model_info():
    c = get_engine().cfg
    return {"champion": c["champion_name"], "calibrator": c["calibrator"], "features": c["features"],
            "policy": {k: c["policy"][k] for k in ("type", "t_review", "t_block")},
            "validation": {k: c["validation_metrics"][k] for k in ("pr_auc", "roc_auc")},
            "test_frozen": {k: c["test_metrics_frozen"][k] for k in ("pr_auc", "roc_auc")}}

@app.post("/score", response_model=ScoreResponse)
def score(tx: Transaction, explain: bool = True):
    d = tx.model_dump()
    res = get_engine().score(d, explain=explain)
    _log(d, res); return res

@app.post("/score_batch")
def score_batch(req: BatchRequest, explain: bool = False):
    txs = [t.model_dump() for t in req.transactions]
    res = get_engine().score_many(txs, explain=explain)
    for t, r in zip(txs, res): _log(t, r)
    return {"results": res}
