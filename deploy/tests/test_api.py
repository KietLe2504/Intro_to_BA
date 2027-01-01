import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.engine import get_engine

c = TestClient(app)

# expected values copied from the executed Module 5 notebook (score_live_transaction)
SAMPLES = [
    (dict(type="PAYMENT", amount=8500, hour_of_day=14, dest_prior_tx_count=0, account_age=">1y",
          device_status="known", failed_attempts="0", addr_mismatch="match", ip_billing_dist="same_city"),
     0.0024, 0.0000, "APPROVE"),
    (dict(type="TRANSFER", amount=420000, hour_of_day=15, dest_prior_tx_count=0, account_age="180-365d",
          device_status="new", failed_attempts="0", addr_mismatch="match", ip_billing_dist="same_city"),
     0.6400, 0.1422, "MANUAL_REVIEW"),
    (dict(type="TRANSFER", amount=3500000, hour_of_day=3, dest_prior_tx_count=0, account_age="<30d",
          device_status="suspicious", failed_attempts="2-3", addr_mismatch="mismatch", ip_billing_dist="foreign_far"),
     0.9587, 0.8345, "AUTO_BLOCK"),
]

@pytest.mark.parametrize("tx,raw,cal,action", SAMPLES)
def test_parity_with_notebook(tx, raw, cal, action):
    r = c.post("/score", json=tx).json()
    assert abs(r["raw_prob"] - raw) < 6e-5 and abs(r["cal_prob"] - cal) < 6e-5
    assert r["action"] == action and len(r["top_reasons"]) == 3

def test_health_and_info():
    assert c.get("/health").json() == {"status": "ok"}
    assert c.get("/model-info").json()["policy"]["t_block"] == 0.34

def test_validation_rejects_bad_input():
    assert c.post("/score", json={"type": "BOGUS", "amount": 5}).status_code == 422
    assert c.post("/score", json={"type": "PAYMENT", "amount": -1}).status_code == 422

def test_defaults_reported_and_batch():
    r = c.post("/score", json={"type": "PAYMENT", "amount": 100, "step": 27}).json()
    assert "device_status" in r["defaults_used"] and "hour_of_day" in r["defaults_used"]
    b = c.post("/score_batch", json={"transactions": [s[0] for s in SAMPLES]}).json()["results"]
    assert [x["action"] for x in b] == [s[3] for s in SAMPLES]

def test_strict_history_and_hour_in_batch(monkeypatch):
    from app.engine import Engine
    engine = Engine()
    snapshots = []
    original = engine.featurize

    def capture(tx):
        snapshots.append((tx['hour_of_day'], tx['dest_prior_tx_count']))
        return original(tx)

    monkeypatch.setattr(engine, 'featurize', capture)
    base = dict(type='TRANSFER', amount=5000, nameDest='C1')
    events = [dict(step=1), dict(step=1), dict(step=24), dict(step=2), dict(step=25),
              dict(step=26, nameDest='C2'), dict(step=26, hour_of_day=9, dest_prior_tx_count=42), {}]
    engine.score_many([base | event for event in events], explain=False)
    assert snapshots == [(0, 0), (0, 0), (23, 2), (1, 2), (0, 4), (1, 0), (9, 42), (12, 0)]
    for _ in range(2):
        assert engine.resolve_dest_count(base | {'step': 27}, update_state=False) == 5


def test_parity_with_real_test_sample():
    """Real held-out Test rows: model scores must match Module 5's saved cal_prob and tiers."""
    import pathlib, numpy as np, pandas as pd
    d = pathlib.Path(__file__).resolve().parent.parent / "data"
    X = pd.read_parquet(d / "test_sample.parquet"); P = pd.read_parquet(d / "test_predictions_sample.parquet")
    e = get_engine()
    assert len(X) == len(P) == 89688
    assert ((X.step - 1) % 24 == X.hour_of_day).all()
    txs = X[['type', 'amount', 'step', 'dest_prior_tx_count']].copy()
    for col, order in e.cfg['ordinal_order'].items():
        txs[col] = np.take(order, X[col + '_ord'])
    out = e.score_many(txs.to_dict('records'), explain=False, update_state=False)
    assert np.abs(np.array([o["cal_prob"] for o in out]) - P.cal_prob.to_numpy()).max() < 1e-5
    assert [o["action"] for o in out] == P.tier.tolist()


def test_zero_amount_is_accepted_but_negative_is_not():
    ok = c.post("/score", json={"type": "CASH_OUT", "amount": 0, "hour_of_day": 3})
    assert ok.status_code == 200 and 0 <= ok.json()["cal_prob"] <= 1
    assert c.post("/score", json={"type": "CASH_OUT", "amount": -0.01}).status_code == 422
