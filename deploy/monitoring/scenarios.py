"""Drift simulators for the demo: modify the Test stream from `start_step` on, then re-score with the real model."""
import numpy as np
import pandas as pd
from app.engine import get_engine
from .core import FEATURES, CFG

SCENARIOS = {
    "None (no drift injected)": None,
    "Amount inflation (legit amounts x3)": "inflation",
    "Fraud evasion (fraud looks benign)": "evasion",
}

def rescore(d: pd.DataFrame) -> pd.DataFrame:
    e = get_engine()
    d = d.copy()
    d["raw_prob"] = e.model.predict_proba(d[FEATURES].to_numpy(dtype=np.float32))[:, 1]
    d["cal_prob"] = e.calibrate(d["raw_prob"].to_numpy())
    return d

def apply(cur: pd.DataFrame, scenario, start_step: int, seed: int = 0) -> pd.DataFrame:
    key = SCENARIOS.get(scenario, scenario)
    if key is None:
        return cur
    d = cur.copy(); rng = np.random.default_rng(seed)
    d = d.astype({c: "int64" for c in FEATURES if str(d[c].dtype).startswith(("int", "uint"))})
    late = d.step >= start_step
    if key == "inflation":                     # covariate drift: bigger legitimate payments
        m = late & (d.is_fraud == 0)
        d.loc[m, "amount"] = d.loc[m, "amount"] * 3.0
        d["log_amount"] = np.log1p(d.amount)
        med = d["type"].map(CFG["amount_median_by_type"]); fence = d["type"].map(CFG["outlier_fence_3xIQR_by_type"])
        d["amount_to_type_median"] = d.amount / med
        d["is_amount_outlier"] = (d.amount > fence).astype(int)
    elif key == "evasion":                     # concept drift: fraudsters mimic normal behaviour
        m = late & (d.is_fraud == 1)
        d.loc[m, "hour_of_day"] = rng.integers(10, 18, m.sum())
        d.loc[m, "dest_prior_tx_count"] = rng.integers(3, 9, m.sum())
        for c in ["account_age_ord", "device_status_ord", "failed_attempts_ord", "addr_mismatch_ord", "ip_billing_dist_ord", "n_risk_flags"]:
            d.loc[m, c] = 0
    return rescore(d)
