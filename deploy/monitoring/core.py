"""Module 7 core: data drift, rolling performance, retraining triggers.
Reference = Validation sample, current = held-out Test sample (simulated production stream)."""
import json, os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("MONITOR_DATA_DIR", ROOT / "data"))
ART = Path(os.environ.get("ARTIFACT_DIR", ROOT / "artifacts"))
CFG = json.loads((ART / "model_config.json").read_text(encoding="utf-8"))
TRG = json.loads((Path(__file__).with_name("triggers.json")).read_text(encoding="utf-8"))
FEATURES = CFG["features"]
NUMERIC = ["log_amount", "amount_to_type_median", "hour_of_day", "dest_prior_tx_count", "n_risk_flags"]
CATEGORICAL = [f for f in FEATURES if f not in NUMERIC]
SYNTHETIC = ["account_age_ord", "device_status_ord", "failed_attempts_ord", "addr_mismatch_ord", "ip_billing_dist_ord", "n_risk_flags"]
POL = CFG["policy"]
CATCH = POL["cost_assumptions"]["review_fraud_catch_rate"]
RULES = ["drift", "fpr", "vdr", "calibration", "review_load"]


# ----------------------------------------------------------------------------- data
def load(name: str) -> pd.DataFrame:
    """name: 'valid' (reference) or 'test' (current). Features + saved Module 5 predictions, row-aligned."""
    x = pd.read_parquet(DATA / f"{name}_sample.parquet")
    p = pd.read_parquet(DATA / f"{name}_predictions_sample.parquet")
    assert len(x) == len(p) and np.allclose(x.amount.to_numpy(), p.amount.to_numpy()), "feature/prediction files misaligned"
    d = x.copy()
    d["type"] = d["type"].astype(str)
    d["is_fraud"] = d["isFraud"].astype(int)
    d["raw_prob"] = p.raw_prob.astype(float).to_numpy()
    d["cal_prob"] = p.cal_prob.astype(float).to_numpy()
    return d.drop(columns=["isFraud"]).reset_index(drop=True)


def featurize_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Vectorised twin of app.engine.Engine.featurize for a raw frame (type, amount, hour_of_day, dest_prior_tx_count + 5 risk fields)."""
    d = pd.DataFrame(index=df.index)
    t = df["type"].astype(str)
    d["log_amount"] = np.log1p(df.amount.astype(float))
    d["amount_to_type_median"] = df.amount / t.map(CFG["amount_median_by_type"])
    d["is_amount_outlier"] = (df.amount > t.map(CFG["outlier_fence_3xIQR_by_type"])).astype(int)
    d["hour_of_day"] = df.hour_of_day.astype(int)
    for k in ["CASH_IN", "CASH_OUT", "PAYMENT", "TRANSFER"]:
        d[f"type_{k}"] = (t == k).astype(int)
    d["dest_prior_tx_count"] = df.dest_prior_tx_count.astype(int)
    flags = 0
    for c, order in CFG["ordinal_order"].items():
        code = df[c].map({v: i for i, v in enumerate(order)}).astype(int)
        d[c + "_ord"] = code
        flags = flags + (code >= CFG["risk_flag_min_code"][c]).astype(int)
    d["n_risk_flags"] = flags
    return d[FEATURES]

def load_synthetic(seed: int = 7, per_step: int = 500, ref_steps: int = 8, total_steps: int = 32):
    """Balanced synthetic stream scored by the real model: first `ref_steps` = reference, the rest = production."""
    from app.engine import get_engine
    from app.synth import generate
    raw = generate(per_step, 0, total_steps, seed=seed)
    e = get_engine()
    d = pd.concat([raw[["step", "type", "amount"]], featurize_frame(raw)], axis=1)
    d["is_fraud"] = raw.is_fraud.to_numpy()
    d["raw_prob"] = e.model.predict_proba(d[FEATURES].to_numpy(dtype=np.float32))[:, 1]
    d["cal_prob"] = e.calibrate(d["raw_prob"].to_numpy())
    d = d.loc[:, ~d.columns.duplicated()]
    return d[d.step < ref_steps].reset_index(drop=True), d[d.step >= ref_steps].reset_index(drop=True)


# ----------------------------------------------------------------------------- drift
def psi(ref, cur, categorical: bool, bins: int = 10) -> float:
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    if categorical or len(np.unique(ref)) <= 12:
        cats = np.union1d(np.unique(ref), np.unique(cur))
        p = np.array([(ref == c).mean() for c in cats]); q = np.array([(cur == c).mean() for c in cats])
    else:
        e = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
        e[0], e[-1] = -np.inf, np.inf
        p = np.histogram(ref, e)[0] / len(ref); q = np.histogram(cur, e)[0] / len(cur)
    p, q = np.clip(p, 1e-4, None), np.clip(q, 1e-4, None)
    return float(np.sum((q - p) * np.log(q / p)))

def level(v: float) -> str:
    return "drift" if v >= TRG["psi_drift"] else "warn" if v >= TRG["psi_warn"] else "ok"

def drift_table(ref: pd.DataFrame, cur: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for f in FEATURES + ["cal_prob"]:
        v = psi(ref[f], cur[f], categorical=f in CATEGORICAL)
        ks = ks_2samp(ref[f], cur[f])
        rows.append({"feature": f, "psi": v, "ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue), "level": level(v),
                     "kind": "score" if f == "cal_prob" else "synthetic" if f in SYNTHETIC else "real"})
    return pd.DataFrame(rows)

def drift_summary(ref, cur) -> dict:
    t = drift_table(ref, cur)
    feats = t[t.feature != "cal_prob"]
    return {"table": t, "drift_share": float((feats.level == "drift").mean()),
            "score_psi": float(t.loc[t.feature == "cal_prob", "psi"].iloc[0]),
            "drifted": feats.loc[feats.level == "drift", "feature"].tolist()}


# ----------------------------------------------------------------------------- performance
def perf(w: pd.DataFrame, t_block: float, t_review: float) -> dict:
    amt = w.amount.to_numpy(); fr = w.is_fraud.to_numpy() == 1; p = w.cal_prob.to_numpy()
    blk = p >= t_block; rev = (p >= t_review) & ~blk
    fv, lv = amt[fr].sum(), amt[~fr].sum()
    n_steps = max(w.step.nunique(), 1)
    out = {"n": len(w), "n_fraud": int(fr.sum()), "fraud_rate": float(fr.mean()),
           "mean_pred": float(p.mean()), "review_per_step": float(rev.sum() / n_steps),
           "block_per_step": float(blk.sum() / n_steps)}
    out["eff_vdr"] = float((amt[blk & fr].sum() + CATCH * amt[rev & fr].sum()) / fv) if fv > 0 else np.nan
    out["autoblock_vdr"] = float(amt[blk & fr].sum() / fv) if fv > 0 else np.nan
    out["fpr_value"] = float(amt[blk & ~fr].sum() / lv) if lv > 0 else np.nan
    out["block_precision"] = float((blk & fr).sum() / blk.sum()) if blk.sum() else np.nan
    out["block_recall"] = float((blk & fr).sum() / fr.sum()) if fr.sum() else np.nan
    out["calib_ratio"] = float(out["mean_pred"] / out["fraud_rate"]) if out["fraud_rate"] > 0 else np.nan
    out["pr_auc"] = float(average_precision_score(fr, p)) if TRG["min_fraud_for_metrics"] <= fr.sum() < len(fr) else np.nan
    # business cost (same model as Module 5/6): FN=amount, FP block=alpha*amount, review = fixed + friction, 90% catch
    ca = POL["cost_assumptions"]; a = ca["fp_autoblock_alpha"]
    cost = (amt[~blk & ~rev & fr].sum() + (1 - CATCH) * amt[rev & fr].sum() + ca["review_fixed_cost"] * rev.sum()
            + ca["review_legit_friction"] * amt[rev & ~fr].sum() + a * amt[blk & ~fr].sum())
    out["cost"], out["cost_do_nothing"] = float(cost), float(fv)
    return out

def make_windows(cur: pd.DataFrame, size: int) -> list:
    steps = sorted(cur.step.unique())
    return [steps[i:i + size] for i in range(0, len(steps), size)]

def baseline(ref: pd.DataFrame, t_block=None, t_review=None) -> dict:
    return perf(ref, t_block or POL["t_block"], t_review or POL["t_review"])


# ----------------------------------------------------------------------------- triggers
SEVERITY = {0: "ok", 1: "warn", 2: "act"}

def evaluate(ref: pd.DataFrame, cur: pd.DataFrame, size: int, delay: int, now_step: int,
             t_block=None, t_review=None) -> pd.DataFrame:
    """One row per window: drift + performance metrics + trigger status per rule (0 ok / 1 warn / 2 act).
    Performance needs labels, so a window only gets performance metrics once its end + `delay` <= now_step."""
    tb, tr = t_block or POL["t_block"], t_review or POL["t_review"]
    base = baseline(ref, tb, tr)
    rows, streak = [], {"fpr": 0, "calibration": 0, "review_load": 0}
    for i, steps in enumerate(make_windows(cur, size)):
        s0, s1 = int(min(steps)), int(max(steps))
        if s1 > now_step:
            break
        w = cur[cur.step.isin(steps)]
        row = {"window": i, "label": f"{s0}–{s1}" if s0 != s1 else f"{s0}", "start": s0, "end": s1, "n": len(w)}
        if len(w) < TRG["min_rows_per_window"]:        # too thin to judge: no metrics, no alarms (avoids false triggers)
            row.update(thin=True, labeled=False, worst=0, action="Too few rows in window")
            row.update({f"s_{r}": 0 for r in RULES})
            rows.append(row); continue
        row["thin"] = False
        ds = drift_summary(ref, w)
        row.update(drift_share=ds["drift_share"], score_psi=ds["score_psi"], drifted=", ".join(ds["drifted"]))
        labeled = s1 + delay <= now_step
        row["labeled"] = labeled
        if labeled:
            row.update(perf(w, tb, tr))
        # ---- rules
        sig = {r: 0 for r in RULES}
        if ds["drift_share"] >= TRG["drift_share_act"] and ds["score_psi"] >= TRG["psi_drift"]:
            sig["drift"] = 2
        elif ds["drift_share"] >= TRG["drift_share_warn"] or ds["score_psi"] >= TRG["psi_drift"]:
            sig["drift"] = 1
        if labeled:
            fpr_bad = row["fpr_value"] > TRG["fpr_guardrail"] if not np.isnan(row["fpr_value"]) else False
            streak["fpr"] = streak["fpr"] + 1 if fpr_bad else 0
            sig["fpr"] = 2 if streak["fpr"] >= TRG["consecutive_windows"] else 1 if fpr_bad else 0
            if not np.isnan(row["eff_vdr"]) and row["n_fraud"] >= TRG["min_fraud_for_metrics"]:
                drop = (base["eff_vdr"] - row["eff_vdr"]) * 100
                sig["vdr"] = 2 if drop >= TRG["vdr_drop_act_pts"] else 1 if drop >= TRG["vdr_drop_warn_pts"] else 0
                row["vdr_drop_pts"] = drop
            cr = row["calib_ratio"]
            cal_bad = (not np.isnan(cr)) and not (TRG["calibration_ratio_low"] <= cr / max(base["calib_ratio"], 1e-9) <= TRG["calibration_ratio_high"])
            streak["calibration"] = streak["calibration"] + 1 if cal_bad else 0
            sig["calibration"] = 2 if streak["calibration"] >= TRG["consecutive_windows"] else 1 if cal_bad else 0
            over = row["review_per_step"] > TRG["review_cap_per_step"]
            streak["review_load"] = streak["review_load"] + 1 if over else 0
            sig["review_load"] = 2 if streak["review_load"] >= TRG["consecutive_windows"] else 1 if over else 0
        for r in RULES:
            row[f"s_{r}"] = sig[r]
        row["worst"] = max(sig.values())
        row["action"] = recommended_action(sig)
        rows.append(row)
    return pd.DataFrame(rows)

def recommended_action(sig: dict) -> str:
    acts = []
    if sig["vdr"] == 2 or sig["drift"] == 2:
        acts.append("RETRAIN model on recent labelled data")
    if sig["fpr"] == 2:
        acts.append("RE-THRESHOLD T_block (no retraining needed)")
    if sig["calibration"] == 2:
        acts.append("RE-CALIBRATE (refit Platt scaler)")
    if sig["review_load"] == 2:
        acts.append("RAISE T_review / add analyst capacity")
    if not acts:
        w = [r for r in RULES if sig[r] == 1]
        return "Watch: " + ", ".join(w) if w else "No action"
    return " + ".join(acts)

def suggest_t_block(w: pd.DataFrame, guard: float = None, t_review: float = None) -> dict:
    """Lowest T_block (= most fraud caught) whose auto-block FPR-by-value on labelled data stays within the guardrail."""
    guard = guard or TRG["fpr_guardrail"]
    amt, fr, p = w.amount.to_numpy(), w.is_fraud.to_numpy() == 1, w.cal_prob.to_numpy()
    lv, fv = amt[~fr].sum(), max(amt[fr].sum(), 1)
    for t in np.round(np.arange(0.05, 0.991, 0.01), 2):
        fpr = amt[(p >= t) & ~fr].sum() / lv
        if fpr <= guard:
            return {"t_block": float(t), "fpr_value": float(fpr), "autoblock_vdr": float(amt[(p >= t) & fr].sum() / fv)}
    return {"t_block": 0.99, "fpr_value": float("nan"), "autoblock_vdr": float("nan")}


def current_status(ev: pd.DataFrame) -> dict:
    """Overall status = worst of the last 2 usable windows (the newest window has no labels yet, so
    label-based signals lag by `delay`)."""
    use = ev[~ev["thin"].fillna(False)] if len(ev) else ev
    if use.empty:
        return {"worst": 0, "action": "Not enough data", "label": None}
    tail = use.tail(2)
    top = tail.loc[tail.worst == tail.worst.max()].iloc[-1]
    return {"worst": int(tail.worst.max()), "action": str(top["action"]), "label": str(top["label"])}
