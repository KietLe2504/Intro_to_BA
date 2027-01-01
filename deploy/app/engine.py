"""Scoring engine: raw transaction -> 15 features -> XGBoost -> Platt calibration -> 3-tier action.
Logic mirrors `score_live_transaction` in Module_5_Model_Development.ipynb."""
import json, os, threading
from bisect import bisect_left, insort
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
import joblib
import numpy as np
import xgboost as xgb

ART = Path(os.environ.get("ARTIFACT_DIR", Path(__file__).resolve().parent.parent / "artifacts"))

# safest (lowest-risk) value of each synthetic risk signal, used when the caller omits it
DEFAULTS = {"account_age": ">1y", "device_status": "known", "failed_attempts": "0",
            "addr_mismatch": "match", "ip_billing_dist": "same_city"}


class Engine:
    def __init__(self):
        self.cfg = json.loads((ART / "model_config.json").read_text(encoding="utf-8"))
        self.model = joblib.load(ART / "champion_model.joblib")
        self.features = self.cfg["features"]
        self.cal = self.cfg["calibrator_params"]
        self.pol = self.cfg["policy"]
        # Bounded, process-local demo state. Explicit counts are stateless (UI replay).
        self._dest_steps = OrderedDict()
        self._lock = threading.Lock()

    # ---- helpers
    def calibrate(self, p_raw):
        p = np.clip(np.asarray(p_raw, dtype=np.float64), 1e-6, 1 - 1e-6)
        z = np.log(p / (1 - p))
        return 1.0 / (1.0 + np.exp(-(self.cal["coef"] * z + self.cal["intercept"])))

    def tier(self, p_cal: float) -> str:
        if p_cal >= self.pol["t_block"]:
            return "AUTO_BLOCK"
        return "MANUAL_REVIEW" if p_cal >= self.pol["t_review"] else "APPROVE"

    def featurize(self, tx: dict) -> dict:
        t = tx["type"]
        amt = float(tx["amount"])
        ords = {c: self.cfg["ordinal_order"][c].index(tx[c]) for c in self.cfg["ordinal_order"]}
        flags = sum(int(ords[c] >= m) for c, m in self.cfg["risk_flag_min_code"].items())
        return {
            "log_amount": np.log1p(amt),
            "amount_to_type_median": amt / self.cfg["amount_median_by_type"][t],
            "is_amount_outlier": int(amt > self.cfg["outlier_fence_3xIQR_by_type"][t]),
            "hour_of_day": int(tx["hour_of_day"]),
            "type_CASH_IN": int(t == "CASH_IN"), "type_CASH_OUT": int(t == "CASH_OUT"),
            "type_PAYMENT": int(t == "PAYMENT"), "type_TRANSFER": int(t == "TRANSFER"),
            "dest_prior_tx_count": int(tx["dest_prior_tx_count"]),
            "account_age_ord": ords["account_age"], "device_status_ord": ords["device_status"],
            "failed_attempts_ord": ords["failed_attempts"], "addr_mismatch_ord": ords["addr_mismatch"],
            "ip_billing_dist_ord": ords["ip_billing_dist"], "n_risk_flags": flags,
        }

    def resolve_dest_count(self, tx: dict, update_state: bool) -> int:
        """Count observed events strictly before this step, including late arrivals."""
        if tx.get("dest_prior_tx_count") is not None:
            return int(tx["dest_prior_tx_count"])
        dest, step = tx.get("nameDest"), tx.get("step")
        if not dest or step is None:
            return 0
        with self._lock:
            history = self._dest_steps.get(dest, [])
            prior = bisect_left(history, step)
            if update_state:
                insort(history, step)
                self._dest_steps[dest] = history
                self._dest_steps.move_to_end(dest)
                if len(self._dest_steps) > 10000:
                    self._dest_steps.popitem(last=False)
            return prior

    # ---- scoring
    def score_many(self, txs: list, explain: bool = True, update_state: bool = True) -> list:
        rows, filled = [], []
        for tx in txs:
            tx = dict(tx)
            used = [k for k, v in DEFAULTS.items() if tx.get(k) is None]
            for k in used:
                tx[k] = DEFAULTS[k]
            if tx.get("hour_of_day") is None:
                tx["hour_of_day"] = (int(tx["step"]) - 1) % 24 if tx.get("step") is not None else 12
                used.append("hour_of_day")
            tx["dest_prior_tx_count"] = self.resolve_dest_count(tx, update_state)
            rows.append(self.featurize(tx)); filled.append(used)
        X = np.array([[r[f] for f in self.features] for r in rows], dtype=np.float32)
        p_raw = self.model.predict_proba(X)[:, 1]
        p_cal = self.calibrate(p_raw)
        contrib = None
        if explain:
            contrib = self.model.get_booster().predict(xgb.DMatrix(X, feature_names=self.features),
                                                       pred_contribs=True)[:, :-1]  # TreeSHAP, log-odds
        out = []
        for i, tx in enumerate(txs):
            res = {"raw_prob": float(p_raw[i]), "cal_prob": float(p_cal[i]),
                   "action": self.tier(float(p_cal[i])), "defaults_used": filled[i]}
            if contrib is not None:
                top = np.argsort(-np.abs(contrib[i]))[:3]
                res["top_reasons"] = [{"feature": self.features[j], "value": float(X[i, j]),
                                       "shap": round(float(contrib[i, j]), 4)} for j in top]
            out.append(res)
        return out

    def score(self, tx: dict, **kw) -> dict:
        return self.score_many([tx], **kw)[0]


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    return Engine()
