"""Synthetic PaySim-like transaction stream for the demo (NOT real data; labels are simulated)."""
import numpy as np
import pandas as pd

TYPES = ["CASH_OUT", "PAYMENT", "CASH_IN", "TRANSFER", "DEBIT"]
P_TYPE = [0.35, 0.34, 0.22, 0.08, 0.01]
MEDIAN = {"CASH_IN": 143399, "CASH_OUT": 147357, "DEBIT": 3093, "PAYMENT": 9524, "TRANSFER": 491299}
AGE = [">1y", "180-365d", "30-180d", "<30d"]
DEV = ["known", "new", "suspicious"]
FAIL = ["0", "1", "2-3", "4+"]
ADDR = ["match", "mismatch"]
IPD = ["same_city", "same_country", "foreign_near", "foreign_far"]

def generate(n_per_step: int, step0: int, n_steps: int, seed: int = 0, fraud_rate: float = 0.015) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_per_step * n_steps
    step = np.repeat(np.arange(step0, step0 + n_steps), n_per_step)
    typ = rng.choice(TYPES, n, p=P_TYPE)
    in_scope = np.isin(typ, ["TRANSFER", "CASH_OUT"])
    p_f = fraud_rate / (P_TYPE[0] + P_TYPE[3])
    fraud = in_scope & (rng.random(n) < p_f)
    med = np.array([MEDIAN[t] for t in typ], dtype=float)
    amount = med * rng.lognormal(0.0, 0.7, n)
    amount[fraud] = med[fraud] * rng.lognormal(1.6, 0.9, fraud.sum())
    hour = np.where(rng.random(n) < 0.92, rng.integers(8, 22, n), rng.integers(0, 24, n))
    hour[fraud] = np.where(rng.random(fraud.sum()) < 0.5, rng.integers(0, 6, fraud.sum()), hour[fraud])
    def pick(opts, pl, pf):
        out = np.empty(n, dtype=object)
        out[~fraud] = rng.choice(opts, (~fraud).sum(), p=pl)
        out[fraud] = rng.choice(opts, fraud.sum(), p=pf)
        return out
    df = pd.DataFrame({
        "step": step, "type": typ, "amount": amount.round(2), "hour_of_day": hour,
        "nameDest": [f"C{x}" for x in rng.integers(0, 40000, n)],
        "dest_prior_tx_count": np.where(fraud, rng.poisson(0.3, n), rng.poisson(4.0, n)),
        "account_age": pick(AGE, [.62, .22, .13, .03], [.2, .2, .25, .35]),
        "device_status": pick(DEV, [.88, .115, .005], [.35, .35, .30]),
        "failed_attempts": pick(FAIL, [.93, .05, .018, .002], [.45, .2, .2, .15]),
        "addr_mismatch": pick(ADDR, [.96, .04], [.6, .4]),
        "ip_billing_dist": pick(IPD, [.74, .2, .05, .01], [.25, .2, .25, .30]),
        "is_fraud": fraud.astype(int),
    })
    return df
