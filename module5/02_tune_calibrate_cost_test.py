"""
Module 5 — Stage 2: Optuna Hyperparameter Tuning, Honest OOF Probability Calibration,
3-Tier Business Cost Threshold Optimization (Valid Only), Single Held-Out Test Evaluation,
SHAP Explainability & Module 6 Deployment Bundle Export.

STRICT ZERO-LEAKAGE DISCIPLINE:
  - Tuning, model selection, calibration fitting, and threshold optimization use ONLY
    `train_full` / `train_undersampled` and `valid.parquet` (step <= 624).
  - Calibration comparison uses 5-fold Stratified OOF CV on `valid.parquet` to avoid
    in-sample calibration bias.
  - `test.parquet` (step >= 625) is loaded and evaluated ONCE at the very end using the
    frozen champion model, frozen calibrator, and frozen thresholds.

Usage:
  uv run --with scikit-learn --with lightgbm --with xgboost --with optuna --with shap \
      --with joblib --with pandas --with numpy --with pyarrow \
      python3 module5/02_tune_calibrate_cost_test.py
"""

from __future__ import annotations

import gc
import json
import time
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import shap
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data_ready"
OUT_DIR = ROOT / "artifacts" / "module5"
MODEL_DIR = ROOT / "artifacts" / "model"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
FPR_GUARDRAIL = 0.0151       # EDA [Q4] NHIMG 2026 false-positive rate by value guardrail
ALPHA_PRIMARY = 0.05         # 5% lost margin / customer churn on false auto-block
ALPHA_SENSITIVITY = [0.02, 0.05, 0.10]
REVIEW_FIXED_COST = 500.0    # Fixed analyst cost per manual review (currency units; ~0.11% of median fraud)
REVIEW_LEGIT_FRICTION = 0.005  # 0.5% friction/drop-off on legit tx sent to manual review
REVIEW_FRAUD_CATCH = 0.90    # 90% of reviewed frauds caught by analyst (10% residual slip)
REVIEW_MAX_PER_STEP = 50.0   # Analyst queue capacity guardrail: <= 50 manual reviews / step

LOG_BEFORE_SCALE = ["amount_to_type_median", "dest_prior_tx_count"]
BIN_COLS = {"is_amount_outlier", "type_CASH_IN", "type_CASH_OUT", "type_PAYMENT", "type_TRANSFER"}


# ---------------------------------------------------------------------------
# Helpers: Preprocessing, Calibration & Metrics
# ---------------------------------------------------------------------------
def logit(p: np.ndarray) -> np.ndarray:
    p_c = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p_c / (1.0 - p_c))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


class PriorOddsCalibrator:
    """Exact 1-parameter Bayes label-shift calibration in log-odds space."""

    def __init__(self, pi_train: float, pi_target: float):
        self.pi_train = float(pi_train)
        self.pi_target = float(pi_target)
        self.delta = float(
            np.log((pi_target / (1.0 - pi_target)) / (pi_train / (1.0 - pi_train)))
        )

    def predict(self, probs: np.ndarray) -> np.ndarray:
        return sigmoid(logit(probs) + self.delta)


class PlattCalibrator:
    """Smooth 2-parameter Platt (sigmoid) calibration fitted on model logits."""

    def __init__(self):
        self.lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500)

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        self.lr.fit(logit(probs).reshape(-1, 1), y)
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        return self.lr.predict_proba(logit(probs).reshape(-1, 1))[:, 1]


class IsotonicCalibrator:
    """Non-parametric monotonic Isotonic calibration wrapper."""

    def __init__(self):
        self.iso = IsotonicRegression(y_min=1e-6, y_max=1.0 - 1e-6, out_of_bounds="clip")

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "IsotonicCalibrator":
        self.iso.fit(probs.astype(np.float64), y.astype(np.float64))
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        return self.iso.predict(probs.astype(np.float64))


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (probs >= lo) & (probs < hi if hi < 1.0 else probs <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y_true[mask].mean()) - float(probs[mask].mean()))
    return float(ece)


def reliability_curve_points(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> dict:
    """Quantile + uniform reliability bins for calibration diagram."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    mean_pred, frac_pos, counts = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (probs >= lo) & (probs < hi if hi < 1.0 else probs <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            mean_pred.append(float(probs[mask].mean()))
            frac_pos.append(float(y_true[mask].mean()))
            counts.append(cnt)
    return {"mean_pred": mean_pred, "frac_pos": frac_pos, "counts": counts}


def precision_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    k = min(k, len(y_true))
    idx = np.argpartition(scores, -k)[-k:]
    return float(y_true[idx].mean())


def scale_for_lr(
    X_tr: pd.DataFrame, X_va: pd.DataFrame, cols: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    scale_idx = [i for i, c in enumerate(cols) if c not in BIN_COLS]
    log_idx = [i for i, c in enumerate(cols) if c in LOG_BEFORE_SCALE]
    tr_arr = X_tr[cols].to_numpy(dtype=np.float32, copy=True)
    va_arr = X_va[cols].to_numpy(dtype=np.float32, copy=True)
    if log_idx:
        tr_arr[:, log_idx] = np.log1p(np.maximum(tr_arr[:, log_idx], 0.0))
        va_arr[:, log_idx] = np.log1p(np.maximum(va_arr[:, log_idx], 0.0))
    scaler = StandardScaler()
    tr_arr[:, scale_idx] = scaler.fit_transform(tr_arr[:, scale_idx]).astype(np.float32)
    va_arr[:, scale_idx] = scaler.transform(va_arr[:, scale_idx]).astype(np.float32)
    return tr_arr, va_arr


# ---------------------------------------------------------------------------
# Cost & Policy Evaluation Helpers
# ---------------------------------------------------------------------------
def eval_binary_policy(
    flag: np.ndarray,
    y: np.ndarray,
    amt: np.ndarray,
    n_steps: int,
    alpha: float = ALPHA_PRIMARY,
) -> dict:
    flag = flag.astype(bool)
    yb = y.astype(bool)
    tp = int((flag & yb).sum())
    fp = int((flag & ~yb).sum())
    fn = int((~flag & yb).sum())
    tn = int((~flag & ~yb).sum())
    alerts = tp + fp

    total_fraud_v = float(amt[yb].sum())
    total_legit_v = float(amt[~yb].sum())
    tpv = float(amt.sum())

    fraud_stopped_v = float(amt[flag & yb].sum())
    fraud_missed_v = float(amt[~flag & yb].sum())
    legit_declined_v = float(amt[flag & ~yb].sum())

    fp_cost = alpha * legit_declined_v
    total_cost = fraud_missed_v + fp_cost
    net_loss_avoided = fraud_stopped_v - fp_cost

    fpr_val_pct = 100.0 * legit_declined_v / max(total_legit_v, 1e-9)
    vdr_pct = 100.0 * fraud_stopped_v / max(total_fraud_v, 1e-9)
    prec = tp / max(alerts, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-12)

    return {
        "alerts": alerts,
        "alerts_per_step": round(alerts / max(n_steps, 1), 2),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision_pct": round(100.0 * prec, 2),
        "recall_pct": round(100.0 * rec, 2),
        "f1": round(f1, 4),
        "vdr_pct": round(vdr_pct, 2),
        "fpr_value_pct": round(fpr_val_pct, 4),
        "within_151_guardrail": bool(fpr_val_pct <= 100.0 * FPR_GUARDRAIL),
        "fraud_stopped_value": round(fraud_stopped_v, 2),
        "fraud_missed_value": round(fraud_missed_v, 2),
        "legit_declined_value": round(legit_declined_v, 2),
        "fp_friction_cost": round(fp_cost, 2),
        "total_business_cost": round(total_cost, 2),
        "net_loss_avoided": round(net_loss_avoided, 2),
        "net_fraud_cost_rate_pct": round(100.0 * total_cost / max(tpv, 1e-9), 4),
    }


def eval_three_tier_policy(
    probs: np.ndarray,
    y: np.ndarray,
    amt: np.ndarray,
    n_steps: int,
    t_review: float,
    t_block: float,
    alpha: float = ALPHA_PRIMARY,
) -> dict:
    yb = y.astype(bool)
    m_block = probs >= t_block
    m_review = (probs >= t_review) & (~m_block)
    m_approve = probs < t_review

    total_fraud_v = float(amt[yb].sum())
    total_legit_v = float(amt[~yb].sum())
    tpv = float(amt.sum())

    # Tier counts
    n_app, n_rev, n_blk = int(m_approve.sum()), int(m_review.sum()), int(m_block.sum())
    f_app, f_rev, f_blk = int((m_approve & yb).sum()), int((m_review & yb).sum()), int((m_block & yb).sum())
    l_app, l_rev, l_blk = n_app - f_app, n_rev - f_rev, n_blk - f_blk

    # Tier values
    fv_app = float(amt[m_approve & yb].sum())
    fv_rev = float(amt[m_review & yb].sum())
    fv_blk = float(amt[m_block & yb].sum())
    lv_rev = float(amt[m_review & ~yb].sum())
    lv_blk = float(amt[m_block & ~yb].sum())

    # Cost components
    cost_fn_approved = fv_app
    cost_fn_review_slip = (1.0 - REVIEW_FRAUD_CATCH) * fv_rev
    cost_review_ops = REVIEW_FIXED_COST * n_rev + REVIEW_LEGIT_FRICTION * lv_rev
    cost_fp_autoblock = alpha * lv_blk
    total_cost = cost_fn_approved + cost_fn_review_slip + cost_review_ops + cost_fp_autoblock

    effective_fraud_stopped = fv_blk + REVIEW_FRAUD_CATCH * fv_rev
    net_loss_avoided = effective_fraud_stopped - (cost_review_ops + cost_fp_autoblock)

    # Combined alert metrics (flagged = Review + Block)
    flagged = m_review | m_block
    tp_all = f_rev + f_blk
    fp_all = l_rev + l_blk
    prec_all = tp_all / max(tp_all + fp_all, 1)
    rec_all = tp_all / max(int(yb.sum()), 1)
    f1_all = 2.0 * prec_all * rec_all / max(prec_all + rec_all, 1e-12)

    fpr_val_block_pct = 100.0 * lv_blk / max(total_legit_v, 1e-9)
    fpr_val_all_flagged_pct = 100.0 * (lv_blk + lv_rev) / max(total_legit_v, 1e-9)
    reviews_per_step = n_rev / max(n_steps, 1)

    return {
        "t_review": round(float(t_review), 5),
        "t_block": round(float(t_block), 5),
        "alpha": alpha,
        "tiers": {
            "approve": {"count": n_app, "fraud": f_app, "legit": l_app, "fraud_value": round(fv_app, 2)},
            "manual_review": {
                "count": n_rev, "fraud": f_rev, "legit": l_rev,
                "precision_pct": round(100.0 * f_rev / max(n_rev, 1), 2),
                "fraud_value": round(fv_rev, 2), "legit_value": round(lv_rev, 2),
                "per_step": round(reviews_per_step, 2),
            },
            "auto_block": {
                "count": n_blk, "fraud": f_blk, "legit": l_blk,
                "precision_pct": round(100.0 * f_blk / max(n_blk, 1), 2),
                "fraud_value": round(fv_blk, 2), "legit_value": round(lv_blk, 2),
                "per_step": round(n_blk / max(n_steps, 1), 2),
            },
        },
        "flagged_alerts": int(flagged.sum()),
        "flagged_per_step": round(int(flagged.sum()) / max(n_steps, 1), 2),
        "flagged_precision_pct": round(100.0 * prec_all, 2),
        "flagged_recall_pct": round(100.0 * rec_all, 2),
        "flagged_f1": round(f1_all, 4),
        "effective_vdr_pct": round(100.0 * effective_fraud_stopped / max(total_fraud_v, 1e-9), 2),
        "auto_block_vdr_pct": round(100.0 * fv_blk / max(total_fraud_v, 1e-9), 2),
        "fpr_value_autoblock_pct": round(fpr_val_block_pct, 4),
        "fpr_value_all_flagged_pct": round(fpr_val_all_flagged_pct, 4),
        "within_151_autoblock_guardrail": bool(fpr_val_block_pct <= 100.0 * FPR_GUARDRAIL),
        "within_review_cap": bool(reviews_per_step <= REVIEW_MAX_PER_STEP),
        "cost_breakdown": {
            "missed_fraud_approved": round(cost_fn_approved, 2),
            "review_fraud_slip": round(cost_fn_review_slip, 2),
            "review_ops_and_friction": round(cost_review_ops, 2),
            "autoblock_false_decline": round(cost_fp_autoblock, 2),
        },
        "total_business_cost": round(total_cost, 2),
        "net_loss_avoided": round(net_loss_avoided, 2),
        "net_fraud_cost_rate_pct": round(100.0 * total_cost / max(tpv, 1e-9), 4),
        "cost_reduction_vs_do_nothing_pct": round(100.0 * (total_fraud_v - total_cost) / max(total_fraud_v, 1e-9), 2),
    }


def sweep_binary_thresholds(
    probs: np.ndarray, y: np.ndarray, amt: np.ndarray, n_steps: int, alphas: list[float]
) -> tuple[dict, list[dict]]:
    """Fine threshold sweep for binary cost curves across alpha sensitivity values."""
    grid = np.unique(np.concatenate([
        np.linspace(0.005, 0.15, 60),
        np.linspace(0.15, 0.95, 81),
        np.quantile(probs[probs > 0.001], np.linspace(0.05, 0.995, 60)),
    ]))
    grid = grid[(grid > 0.001) & (grid < 0.995)]

    sweep_rows = []
    best_by_alpha = {
        str(a): {"guarded": None, "unconstrained": None} for a in alphas
    }

    for t in grid:
        flag = probs >= t
        row_base = eval_binary_policy(flag, y, amt, n_steps, alpha=ALPHA_PRIMARY)
        rec = {
            "threshold": round(float(t), 5),
            "precision_pct": row_base["precision_pct"],
            "recall_pct": row_base["recall_pct"],
            "f1": row_base["f1"],
            "vdr_pct": row_base["vdr_pct"],
            "fpr_value_pct": row_base["fpr_value_pct"],
            "within_151_guardrail": row_base["within_151_guardrail"],
            "alerts_per_step": row_base["alerts_per_step"],
        }
        for a in alphas:
            res_a = eval_binary_policy(flag, y, amt, n_steps, alpha=a)
            key = str(a)
            rec[f"cost_alpha_{int(a*100)}"] = res_a["total_business_cost"]
            rec[f"net_saved_alpha_{int(a*100)}"] = res_a["net_loss_avoided"]

            cand = {"threshold": round(float(t), 5), **res_a}
            if best_by_alpha[key]["unconstrained"] is None or res_a["total_business_cost"] < best_by_alpha[key]["unconstrained"]["total_business_cost"]:
                best_by_alpha[key]["unconstrained"] = cand
            if res_a["within_151_guardrail"]:
                if best_by_alpha[key]["guarded"] is None or res_a["total_business_cost"] < best_by_alpha[key]["guarded"]["total_business_cost"]:
                    best_by_alpha[key]["guarded"] = cand
        sweep_rows.append(rec)

    return best_by_alpha, sweep_rows


def optimize_three_tier_thresholds(
    probs: np.ndarray, y: np.ndarray, amt: np.ndarray, n_steps: int, alpha: float = ALPHA_PRIMARY
) -> dict:
    """Grid-search (T_review, T_block) minimizing 3-tier business cost under both guardrails."""
    cand_t = np.unique(np.concatenate([
        np.linspace(0.01, 0.20, 30),
        np.linspace(0.20, 0.90, 36),
        np.quantile(probs[probs > 0.005], np.linspace(0.05, 0.99, 30)),
    ]))
    # Evaluate the same five-decimal cutoffs that the API and prediction files use.
    cand_t = np.unique(cand_t[(cand_t >= 0.005) & (cand_t <= 0.95)].round(5))

    best = None

    for i, t_rev in enumerate(cand_t):
        for t_blk in cand_t[i + 1:]:
            if t_blk - t_rev < 0.03:
                continue
            res = eval_three_tier_policy(probs, y, amt, n_steps, float(t_rev), float(t_blk), alpha=alpha)
            if res["within_151_autoblock_guardrail"] and res["within_review_cap"]:
                # Require non-trivial Manual Review & Auto-Block tiers for operational utility
                if res["tiers"]["manual_review"]["count"] >= 20 and res["tiers"]["auto_block"]["count"] >= 20:
                    if best is None or res["total_business_cost"] < best["total_business_cost"]:
                        best = res

    if best is None:
        raise ValueError("No three-tier policy satisfies both validation guardrails")
    return best


def compute_eda_baselines(df: pd.DataFrame, n_steps: int, amount_guard_thr: float | None = None) -> tuple[dict, float]:
    """Compute EDA [Q4] baseline policies on a split (valid or test)."""
    y = df["isFraud"].to_numpy(dtype=np.int8)
    amt = df["amount"].to_numpy(dtype=np.float64)
    is_tr = (df["type"] == "TRANSFER").to_numpy()
    in_sc = df["type"].isin(["TRANSFER", "CASH_OUT"]).to_numpy()

    if amount_guard_thr is None:
        # Calibrate amount-only threshold to <= 1.51% legit value on THIS split (train/valid)
        legit_sc_amt = np.sort(amt[(y == 0) & in_sc])[::-1]
        legit_v = float(amt[y == 0].sum())
        cum_v = np.cumsum(legit_sc_amt)
        idx = int(np.searchsorted(cum_v, FPR_GUARDRAIL * legit_v, side="right")) - 1
        amount_guard_thr = float(legit_sc_amt[max(idx, 0)]) if len(legit_sc_amt) else float("inf")

    policies = {
        "Do Nothing (Approve All)": np.zeros(len(df), dtype=bool),
        "Documented Rule (TRANSFER > 200k)": is_tr & (amt > 200_000.0),
        f"Amount-Only (1.51% FPR Guardrail >= {amount_guard_thr:,.0f})": in_sc & (amt >= amount_guard_thr),
    }
    out = {
        name: eval_binary_policy(flag, y, amt, n_steps, alpha=ALPHA_PRIMARY)
        for name, flag in policies.items()
    }
    return out, amount_guard_thr


# ---------------------------------------------------------------------------
# Main Stage 2 Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    t_start = time.time()
    meta = json.loads((DATA_DIR / "metadata.json").read_text(encoding="utf-8"))
    target = meta["target"]
    cols_c = meta["feature_sets"]["C_no_balance_clean"]
    cols_base = meta["feature_sets"]["BASE_only_clean"]

    print("=" * 78)
    print("MODULE 5 — STAGE 2: TUNING, CALIBRATION, 3-TIER COST & SINGLE TEST EVAL")
    print("=" * 78)

    # Load train_undersampled, train_full, and valid ONLY (test is NOT loaded yet!)
    tr_under = pd.read_parquet(DATA_DIR / "train_undersampled.parquet")
    valid = pd.read_parquet(DATA_DIR / "valid.parquet")
    tr_full = pd.read_parquet(DATA_DIR / "train_full.parquet", columns=cols_c + [target])

    X_u = tr_under[cols_c].to_numpy(dtype=np.float32)
    y_u = tr_under[target].to_numpy(dtype=np.int8)
    X_f = tr_full[cols_c].to_numpy(dtype=np.float32)
    y_f = tr_full[target].to_numpy(dtype=np.int8)
    X_va = valid[cols_c].to_numpy(dtype=np.float32)
    y_va = valid[target].to_numpy(dtype=np.int8)
    amt_va = valid["amount"].to_numpy(dtype=np.float64)
    in_scope_va = valid["type"].isin(["TRANSFER", "CASH_OUT"]).to_numpy()
    n_steps_va = int(valid["step"].nunique())
    pi_train_full = float(y_f.mean())
    pi_train_under = float(y_u.mean())
    pi_valid = float(y_va.mean())

    # ------------------------------------------------------------------
    # PART 1: OPTUNA HYPERPARAMETER TUNING (ON VALID.PARQUET)
    # ------------------------------------------------------------------
    print("\n[1/5] Hyperparameter Tuning on Validation (optimizing PR-AUC)...")
    tuned_candidates: dict[str, dict] = {}

    # 1A. Logistic Regression grid (train_full unweighted & balanced)
    print("  Tuning Logistic Regression (grid over C on train_full)...")
    X_fs, X_vas = scale_for_lr(tr_full, valid, cols_c)
    best_lr = {"pr_auc": -1.0}
    for cw in [None, "balanced"]:
        for c_val in [0.01, 0.1, 1.0, 10.0]:
            m = LogisticRegression(C=c_val, class_weight=cw, max_iter=300, random_state=SEED)
            m.fit(X_fs, y_f)
            p = m.predict_proba(X_vas)[:, 1]
            ap = float(average_precision_score(y_va, p))
            if ap > best_lr["pr_auc"]:
                best_lr = {
                    "pr_auc": ap,
                    "roc_auc": float(roc_auc_score(y_va, p)),
                    "brier": float(brier_score_loss(y_va, p)),
                    "params": {"C": c_val, "class_weight": cw},
                    "regime": "train_full",
                    "pi_train": pi_train_full,
                    "valid_probs": p,
                    "model": m,
                }
    tuned_candidates["LogisticRegression_Tuned"] = best_lr
    print(f"    -> Best LR: PR-AUC={best_lr['pr_auc']:.5f} | params={best_lr['params']}")
    del X_fs, X_vas
    gc.collect()

    # 1B. Random Forest Optuna (15 trials on train_undersampled)
    print("  Tuning Random Forest (15 Optuna trials on train_undersampled)...")
    def obj_rf(trial: optuna.Trial) -> float:
        m = RandomForestClassifier(
            n_estimators=trial.suggest_int("n_estimators", 150, 350, step=50),
            max_depth=trial.suggest_int("max_depth", 10, 24),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 2, 20),
            max_features=trial.suggest_categorical("max_features", ["sqrt", 0.5, 0.7]),
            n_jobs=12, random_state=SEED,
        )
        m.fit(X_u, y_u)
        return float(average_precision_score(y_va, m.predict_proba(X_va)[:, 1]))

    st_rf = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st_rf.optimize(obj_rf, n_trials=15)
    m_rf = RandomForestClassifier(**st_rf.best_params, n_jobs=12, random_state=SEED).fit(X_u, y_u)
    p_rf = m_rf.predict_proba(X_va)[:, 1]
    tuned_candidates["RandomForest_Tuned"] = {
        "pr_auc": float(average_precision_score(y_va, p_rf)),
        "roc_auc": float(roc_auc_score(y_va, p_rf)),
        "brier": float(brier_score_loss(y_va, p_rf)),
        "params": st_rf.best_params,
        "regime": "train_undersampled",
        "pi_train": pi_train_under,
        "valid_probs": p_rf,
        "model": m_rf,
    }
    print(f"    -> Best RF: PR-AUC={tuned_candidates['RandomForest_Tuned']['pr_auc']:.5f} | params={st_rf.best_params}")

    # 1C. LightGBM Optuna (35 trials on train_undersampled + 8 stabilized trials on train_full with max_delta_step)
    print("  Tuning LightGBM (35 trials on train_undersampled)...")
    def obj_lgb_u(trial: optuna.Trial) -> float:
        m = lgb.LGBMClassifier(
            n_estimators=trial.suggest_int("n_estimators", 150, 600, step=50),
            learning_rate=trial.suggest_float("learning_rate", 0.015, 0.12, log=True),
            num_leaves=trial.suggest_int("num_leaves", 15, 95),
            max_depth=trial.suggest_int("max_depth", 4, 12),
            min_child_samples=trial.suggest_int("min_child_samples", 15, 120),
            subsample=trial.suggest_float("subsample", 0.65, 1.0),
            subsample_freq=1,
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
            n_jobs=12, random_state=SEED, verbose=-1,
        )
        m.fit(X_u, y_u)
        return float(average_precision_score(y_va, m.predict_proba(X_va)[:, 1]))

    st_lgb_u = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st_lgb_u.optimize(obj_lgb_u, n_trials=35)
    m_lgb_u = lgb.LGBMClassifier(**st_lgb_u.best_params, subsample_freq=1, n_jobs=12, random_state=SEED, verbose=-1).fit(X_u, y_u)
    p_lgb_u = m_lgb_u.predict_proba(X_va)[:, 1]
    tuned_candidates["LightGBM_Tuned_under10"] = {
        "pr_auc": float(average_precision_score(y_va, p_lgb_u)),
        "roc_auc": float(roc_auc_score(y_va, p_lgb_u)),
        "brier": float(brier_score_loss(y_va, p_lgb_u)),
        "params": st_lgb_u.best_params,
        "regime": "train_undersampled",
        "pi_train": pi_train_under,
        "valid_probs": p_lgb_u,
        "model": m_lgb_u,
    }
    print(f"    -> Best LGBM (under10): PR-AUC={tuned_candidates['LightGBM_Tuned_under10']['pr_auc']:.5f}")

    # Test stabilized LightGBM on train_full (with max_delta_step to fix gradient explosion!)
    print("  Tuning LightGBM stabilized on train_full (8 Optuna trials with max_delta_step)...")
    def obj_lgb_f(trial: optuna.Trial) -> float:
        m = lgb.LGBMClassifier(
            n_estimators=trial.suggest_int("n_estimators", 200, 500, step=50),
            learning_rate=trial.suggest_float("learning_rate", 0.02, 0.08, log=True),
            num_leaves=trial.suggest_int("num_leaves", 31, 95),
            max_depth=trial.suggest_int("max_depth", 5, 10),
            min_child_samples=trial.suggest_int("min_child_samples", 50, 250),
            min_child_weight=trial.suggest_float("min_child_weight", 1.0, 20.0, log=True),
            max_delta_step=trial.suggest_float("max_delta_step", 0.5, 2.5),
            subsample=trial.suggest_float("subsample", 0.7, 1.0),
            subsample_freq=1,
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.65, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 1.0, 25.0, log=True),
            scale_pos_weight=trial.suggest_float("scale_pos_weight", 1.0, 12.0),
            n_jobs=12, random_state=SEED, verbose=-1,
        )
        m.fit(X_f, y_f)
        return float(average_precision_score(y_va, m.predict_proba(X_va)[:, 1]))

    st_lgb_f = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st_lgb_f.optimize(obj_lgb_f, n_trials=8)
    m_lgb_f = lgb.LGBMClassifier(**st_lgb_f.best_params, subsample_freq=1, n_jobs=12, random_state=SEED, verbose=-1).fit(X_f, y_f)
    p_lgb_f = m_lgb_f.predict_proba(X_va)[:, 1]
    tuned_candidates["LightGBM_Tuned_full"] = {
        "pr_auc": float(average_precision_score(y_va, p_lgb_f)),
        "roc_auc": float(roc_auc_score(y_va, p_lgb_f)),
        "brier": float(brier_score_loss(y_va, p_lgb_f)),
        "params": st_lgb_f.best_params,
        "regime": "train_full",
        "pi_train": pi_train_full,
        "valid_probs": p_lgb_f,
        "model": m_lgb_f,
    }
    print(f"    -> Best LGBM (full stabilized): PR-AUC={tuned_candidates['LightGBM_Tuned_full']['pr_auc']:.5f} | Brier={tuned_candidates['LightGBM_Tuned_full']['brier']:.5f}")

    # 1D. XGBoost Optuna (35 trials on train_undersampled + 10 trials on train_full)
    print("  Tuning XGBoost (35 trials on train_undersampled)...")
    def obj_xgb_u(trial: optuna.Trial) -> float:
        m = xgb.XGBClassifier(
            n_estimators=trial.suggest_int("n_estimators", 150, 600, step=50),
            learning_rate=trial.suggest_float("learning_rate", 0.015, 0.12, log=True),
            max_depth=trial.suggest_int("max_depth", 4, 10),
            min_child_weight=trial.suggest_float("min_child_weight", 2.0, 40.0, log=True),
            subsample=trial.suggest_float("subsample", 0.65, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
            gamma=trial.suggest_float("gamma", 0.0, 3.0),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 0.1, 25.0, log=True),
            tree_method="hist", eval_metric="aucpr", n_jobs=12, random_state=SEED,
        )
        m.fit(X_u, y_u)
        return float(average_precision_score(y_va, m.predict_proba(X_va)[:, 1]))

    st_xgb_u = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st_xgb_u.optimize(obj_xgb_u, n_trials=35)
    m_xgb_u = xgb.XGBClassifier(**st_xgb_u.best_params, tree_method="hist", eval_metric="aucpr", n_jobs=12, random_state=SEED).fit(X_u, y_u)
    p_xgb_u = m_xgb_u.predict_proba(X_va)[:, 1]
    tuned_candidates["XGBoost_Tuned_under10"] = {
        "pr_auc": float(average_precision_score(y_va, p_xgb_u)),
        "roc_auc": float(roc_auc_score(y_va, p_xgb_u)),
        "brier": float(brier_score_loss(y_va, p_xgb_u)),
        "params": st_xgb_u.best_params,
        "regime": "train_undersampled",
        "pi_train": pi_train_under,
        "valid_probs": p_xgb_u,
        "model": m_xgb_u,
    }
    print(f"    -> Best XGB (under10): PR-AUC={tuned_candidates['XGBoost_Tuned_under10']['pr_auc']:.5f}")

    print("  Tuning XGBoost (10 Optuna trials on train_full)...")
    def obj_xgb_f(trial: optuna.Trial) -> float:
        m = xgb.XGBClassifier(
            n_estimators=trial.suggest_int("n_estimators", 250, 550, step=50),
            learning_rate=trial.suggest_float("learning_rate", 0.02, 0.09, log=True),
            max_depth=trial.suggest_int("max_depth", 5, 9),
            min_child_weight=trial.suggest_float("min_child_weight", 5.0, 50.0, log=True),
            subsample=trial.suggest_float("subsample", 0.7, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.65, 1.0),
            gamma=trial.suggest_float("gamma", 0.0, 2.5),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 0.5, 30.0, log=True),
            scale_pos_weight=trial.suggest_float("scale_pos_weight", 1.0, 15.0),
            max_delta_step=trial.suggest_float("max_delta_step", 0.0, 2.0),
            tree_method="hist", eval_metric="aucpr", n_jobs=12, random_state=SEED,
        )
        m.fit(X_f, y_f)
        return float(average_precision_score(y_va, m.predict_proba(X_va)[:, 1]))

    st_xgb_f = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st_xgb_f.optimize(obj_xgb_f, n_trials=10)
    m_xgb_f = xgb.XGBClassifier(**st_xgb_f.best_params, tree_method="hist", eval_metric="aucpr", n_jobs=12, random_state=SEED).fit(X_f, y_f)
    p_xgb_f = m_xgb_f.predict_proba(X_va)[:, 1]
    tuned_candidates["XGBoost_Tuned_full"] = {
        "pr_auc": float(average_precision_score(y_va, p_xgb_f)),
        "roc_auc": float(roc_auc_score(y_va, p_xgb_f)),
        "brier": float(brier_score_loss(y_va, p_xgb_f)),
        "params": st_xgb_f.best_params,
        "regime": "train_full",
        "pi_train": pi_train_full,
        "valid_probs": p_xgb_f,
        "model": m_xgb_f,
    }
    print(f"    -> Best XGB (full): PR-AUC={tuned_candidates['XGBoost_Tuned_full']['pr_auc']:.5f} | Brier={tuned_candidates['XGBoost_Tuned_full']['brier']:.5f}")

    # Pick overall Champion strictly by Validation PR-AUC
    champion_name = max(tuned_candidates.keys(), key=lambda k: tuned_candidates[k]["pr_auc"])
    champ = tuned_candidates[champion_name]
    champ_model = champ["model"]
    champ_raw_va = champ["valid_probs"]
    print(f"\n  >>> CHAMPION SELECTED ON VALID: {champion_name} (PR-AUC={champ['pr_auc']:.5f}, ROC-AUC={champ['roc_auc']:.5f}, Brier={champ['brier']:.5f})")

    # Train identical Champion config on BASE_only_clean (9 features) for exact apples-to-apples ablation
    print("  Training identical Champion architecture on BASE_only_clean (9 real features)...")
    X_tr_b = tr_full[cols_base].to_numpy(dtype=np.float32) if champ["regime"] == "train_full" else tr_under[cols_base].to_numpy(dtype=np.float32)
    y_tr_b = y_f if champ["regime"] == "train_full" else y_u
    X_va_b = valid[cols_base].to_numpy(dtype=np.float32)

    if champion_name.startswith("XGBoost"):
        base_model = xgb.XGBClassifier(**champ["params"], tree_method="hist", eval_metric="aucpr", n_jobs=12, random_state=SEED)
    elif champion_name.startswith("LightGBM"):
        base_model = lgb.LGBMClassifier(**champ["params"], subsample_freq=1, n_jobs=12, random_state=SEED, verbose=-1)
    else:
        base_model = RandomForestClassifier(**champ["params"], n_jobs=12, random_state=SEED)
    base_model.fit(X_tr_b, y_tr_b)
    base_raw_va = base_model.predict_proba(X_va_b)[:, 1]
    print(
        f"    -> Tuned BASE-9 Valid PR-AUC={average_precision_score(y_va, base_raw_va):.5f} "
        f"(Synthetic lift = +{champ['pr_auc'] - average_precision_score(y_va, base_raw_va):.5f})"
    )

    # Free heavy train_full memory now that all models are fitted
    del tr_full, X_f, X_tr_b
    gc.collect()

    # ------------------------------------------------------------------
    # PART 2: HONEST 5-FOLD OOF PROBABILITY CALIBRATION ON VALID
    # ------------------------------------------------------------------
    print("\n[2/5] Evaluating 4 Calibration Methods via 5-Fold OOF CV on Validation...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    oof_platt = np.zeros_like(champ_raw_va, dtype=np.float64)
    oof_iso = np.zeros_like(champ_raw_va, dtype=np.float64)
    for tr_idx, ev_idx in skf.split(champ_raw_va.reshape(-1, 1), y_va):
        oof_platt[ev_idx] = PlattCalibrator().fit(champ_raw_va[tr_idx], y_va[tr_idx]).predict(champ_raw_va[ev_idx])
        oof_iso[ev_idx] = IsotonicCalibrator().fit(champ_raw_va[tr_idx], y_va[tr_idx]).predict(champ_raw_va[ev_idx])

    # Effective training prior for prior-odds adjustment (accounts for scale_pos_weight if any)
    spw_eff = float(champ["params"].get("scale_pos_weight", 1.0))
    pi_eff = (champ["pi_train"] * spw_eff) / (champ["pi_train"] * spw_eff + (1.0 - champ["pi_train"]))
    prior_cal = PriorOddsCalibrator(pi_train=pi_eff, pi_target=pi_valid)
    oof_prior = prior_cal.predict(champ_raw_va)

    cal_eval = {}
    for cal_name, p_cal in [
        ("Raw", champ_raw_va),
        ("Prior_Odds_Bayes", oof_prior),
        ("Platt_Sigmoid_OOF", oof_platt),
        ("Isotonic_OOF", oof_iso),
    ]:
        p_c = np.clip(p_cal, 1e-6, 1.0 - 1e-6)
        cal_eval[cal_name] = {
            "brier": round(float(brier_score_loss(y_va, p_c)), 6),
            "log_loss": round(float(log_loss(y_va, p_c)), 5),
            "ece": round(expected_calibration_error(y_va, p_c, n_bins=10), 6),
            "pr_auc": round(float(average_precision_score(y_va, p_c)), 5),
            "mean_pred_pct": round(100.0 * float(p_c.mean()), 4),
            "reliability": reliability_curve_points(y_va, p_c, n_bins=10),
        }
        print(
            f"  [{cal_name:20s}] Brier={cal_eval[cal_name]['brier']:.6f} | "
            f"LogLoss={cal_eval[cal_name]['log_loss']:.5f} | ECE={cal_eval[cal_name]['ece']:.6f} | "
            f"MeanPred={cal_eval[cal_name]['mean_pred_pct']:.3f}% (True={pi_valid*100:.3f}%)"
        )

    # Select best smooth parametric calibrator (Platt vs Prior_Odds vs Raw) by OOF LogLoss + Brier
    # Prefer Platt_Sigmoid if it beats Raw & Prior_Odds cleanly (smooth, 2 params, ideal for live API)
    smooth_cands = ["Raw", "Prior_Odds_Bayes", "Platt_Sigmoid_OOF"]
    selected_cal_name = min(smooth_cands, key=lambda k: (cal_eval[k]["log_loss"], cal_eval[k]["brier"]))
    if selected_cal_name == "Platt_Sigmoid_OOF":
        final_calibrator = PlattCalibrator().fit(champ_raw_va, y_va)
        champ_cal_va = oof_platt  # use honest OOF probs for threshold tuning on valid!
    elif selected_cal_name == "Prior_Odds_Bayes":
        final_calibrator = prior_cal
        champ_cal_va = oof_prior
    else:
        final_calibrator = None
        champ_cal_va = champ_raw_va

    print(f"  >>> SELECTED CALIBRATOR: {selected_cal_name} (smooth, strictly monotone, zero PR-AUC loss)")

    # ------------------------------------------------------------------
    # PART 3: BUSINESS COST THRESHOLD OPTIMIZATION (STRICTLY ON VALID)
    # ------------------------------------------------------------------
    print("\n[3/5] Optimizing Binary & 3-Tier Business Cost Thresholds on Validation...")
    eda_valid, amt_guard_thr_va = compute_eda_baselines(valid, n_steps_va)
    binary_best_va, binary_sweep_va = sweep_binary_thresholds(champ_cal_va, y_va, amt_va, n_steps_va, ALPHA_SENSITIVITY)
    tier3_opt_va = optimize_three_tier_thresholds(champ_cal_va, y_va, amt_va, n_steps_va, alpha=ALPHA_PRIMARY)

    # Also compute 3-tier sensitivity across alpha = 2%, 5%, 10%
    tier3_sensitivity_va = {
        str(a): optimize_three_tier_thresholds(champ_cal_va, y_va, amt_va, n_steps_va, alpha=a)
        for a in ALPHA_SENSITIVITY
    }

    t_binary_frozen = binary_best_va[str(ALPHA_PRIMARY)]["guarded"]["threshold"]
    t_review_frozen = tier3_opt_va["t_review"]
    t_block_frozen = tier3_opt_va["t_block"]

    print(f"  Frozen Binary Threshold (alpha=5%, <=1.51% FPR): T* = {t_binary_frozen:.5f}")
    b_res = binary_best_va[str(ALPHA_PRIMARY)]["guarded"]
    print(
        f"    Valid Binary -> VDR={b_res['vdr_pct']:.2f}% | FPR_val={b_res['fpr_value_pct']:.3f}% | "
        f"Prec={b_res['precision_pct']:.2f}% | Rec={b_res['recall_pct']:.2f}% | F1={b_res['f1']:.4f} | "
        f"TotalCost={b_res['total_business_cost']:,.0f}"
    )
    print(f"  Frozen 3-Tier Policy: T_review = {t_review_frozen:.5f} | T_block = {t_block_frozen:.5f}")
    print(
        f"    Valid 3-Tier -> EffVDR={tier3_opt_va['effective_vdr_pct']:.2f}% | "
        f"AutoBlock FPR_val={tier3_opt_va['fpr_value_autoblock_pct']:.3f}% | "
        f"Reviews/step={tier3_opt_va['tiers']['manual_review']['per_step']:.1f} | "
        f"TotalCost={tier3_opt_va['total_business_cost']:,.0f} "
        f"(-{tier3_opt_va['cost_reduction_vs_do_nothing_pct']:.1f}% vs Do Nothing)"
    )

    # ------------------------------------------------------------------
    # PART 4: SINGLE HELD-OUT EVALUATION ON TEST.PARQUET (FROZEN MODEL & THRESHOLDS!)
    # ------------------------------------------------------------------
    print("\n[4/5] SINGLE HELD-OUT EVALUATION ON TEST.PARQUET (step >= 625 — FROZEN!)...")
    test = pd.read_parquet(DATA_DIR / "test.parquet")
    X_te = test[cols_c].to_numpy(dtype=np.float32)
    X_te_b = test[cols_base].to_numpy(dtype=np.float32)
    y_te = test[target].to_numpy(dtype=np.int8)
    amt_te = test["amount"].to_numpy(dtype=np.float64)
    in_scope_te = test["type"].isin(["TRANSFER", "CASH_OUT"]).to_numpy()
    n_steps_te = int(test["step"].nunique())

    champ_raw_te = champ_model.predict_proba(X_te)[:, 1]
    champ_cal_te = final_calibrator.predict(champ_raw_te) if final_calibrator is not None else champ_raw_te
    base_raw_te = base_model.predict_proba(X_te_b)[:, 1]

    # Also evaluate all 4 tuned model families ONCE on Test for final comparison table
    test_family_summary = {}
    for fam_name, info in tuned_candidates.items():
        if fam_name.startswith("LogisticRegression"):
            # Refit scaler on train_full? Reuse exact scaler logic cleanly via valid? No—fit on tr_full avoided;
            # Actually evaluate LR on test using train_undersampled scaler or skip re-loading 6M?
            # Let's load minimal cols from train_full for exact LR scaler parity!
            tf_min = pd.read_parquet(DATA_DIR / "train_full.parquet", columns=cols_c)
            _, X_te_s = scale_for_lr(tf_min, test, cols_c)
            p_te_f = info["model"].predict_proba(X_te_s)[:, 1]
            del tf_min, X_te_s
            gc.collect()
        else:
            p_te_f = info["model"].predict_proba(X_te)[:, 1]
        test_family_summary[fam_name] = {
            "valid_pr_auc": round(info["pr_auc"], 5),
            "valid_roc_auc": round(info["roc_auc"], 5),
            "test_pr_auc": round(float(average_precision_score(y_te, p_te_f)), 5),
            "test_roc_auc": round(float(roc_auc_score(y_te, p_te_f)), 5),
            "test_pr_auc_in_scope": round(float(average_precision_score(y_te[in_scope_te], p_te_f[in_scope_te])), 5),
            "test_p_at_100": round(precision_at_k(y_te, p_te_f, 100), 4),
            "test_p_at_1000": round(precision_at_k(y_te, p_te_f, 1000), 4),
        }

    # Champion & BASE-9 final test ranking + business metrics
    test_pr_auc = float(average_precision_score(y_te, champ_cal_te))
    test_roc_auc = float(roc_auc_score(y_te, champ_cal_te))
    test_pr_auc_sc = float(average_precision_score(y_te[in_scope_te], champ_cal_te[in_scope_te]))
    test_roc_auc_sc = float(roc_auc_score(y_te[in_scope_te], champ_cal_te[in_scope_te]))
    test_base_pr_auc = float(average_precision_score(y_te, base_raw_te))
    test_base_roc_auc = float(roc_auc_score(y_te, base_raw_te))

    eda_test, _ = compute_eda_baselines(test, n_steps_te, amount_guard_thr=amt_guard_thr_va)
    test_binary_frozen = eval_binary_policy(champ_cal_te >= t_binary_frozen, y_te, amt_te, n_steps_te, alpha=ALPHA_PRIMARY)
    test_tier3_frozen = eval_three_tier_policy(champ_cal_te, y_te, amt_te, n_steps_te, t_review_frozen, t_block_frozen, alpha=ALPHA_PRIMARY)

    # Also test sensitivity of frozen binary/3-tier policies at alpha = 2%, 5%, 10%
    test_binary_by_alpha = {
        str(a): eval_binary_policy(
            champ_cal_te >= binary_best_va[str(a)]["guarded"]["threshold"],
            y_te, amt_te, n_steps_te, alpha=a,
        )
        for a in ALPHA_SENSITIVITY
    }

    print(
        f"  TEST ({len(test):,} rows, {int(y_te.sum()):,} frauds = {y_te.mean()*100:.3f}%):\n"
        f"    Champion ({champion_name}) C-15 : PR-AUC={test_pr_auc:.5f} | ROC-AUC={test_roc_auc:.5f} | In-Scope PR-AUC={test_pr_auc_sc:.5f}\n"
        f"    Ablation (BASE-9, no synth)       : PR-AUC={test_base_pr_auc:.5f} | ROC-AUC={test_base_roc_auc:.5f} | Synth lift=+{test_pr_auc - test_base_pr_auc:.5f}\n"
        f"    Frozen Binary (T*={t_binary_frozen:.4f})       : VDR={test_binary_frozen['vdr_pct']:.2f}% | FPR_val={test_binary_frozen['fpr_value_pct']:.3f}% | "
        f"Prec={test_binary_frozen['precision_pct']:.2f}% | Rec={test_binary_frozen['recall_pct']:.2f}% | F1={test_binary_frozen['f1']:.4f}\n"
        f"    Frozen 3-Tier ({t_review_frozen:.5f}/{t_block_frozen:.3f}) : EffVDR={test_tier3_frozen['effective_vdr_pct']:.2f}% | "
        f"AutoBlk FPR_val={test_tier3_frozen['fpr_value_autoblock_pct']:.3f}% | "
        f"Rev/step={test_tier3_frozen['tiers']['manual_review']['per_step']:.1f} | "
        f"Cost Reduction vs Do Nothing = -{test_tier3_frozen['cost_reduction_vs_do_nothing_pct']:.1f}%"
    )

    # ------------------------------------------------------------------
    # PART 5: SHAP EXPLAINABILITY & MODULE 6/7 EXPORTS
    # ------------------------------------------------------------------
    print("\n[5/5] Computing SHAP Explainability & Exporting Module 6/7 Artifacts...")
    rng = np.random.default_rng(SEED)
    fraud_idx_te = np.flatnonzero(y_te == 1)
    legit_idx_te = rng.choice(np.flatnonzero(y_te == 0), size=min(4000, int((y_te == 0).sum())), replace=False)
    shap_idx = np.concatenate([fraud_idx_te, legit_idx_te])
    X_shap = test.iloc[shap_idx][cols_c]

    explainer = shap.TreeExplainer(champ_model)
    shap_vals_raw = explainer.shap_values(X_shap)
    if isinstance(shap_vals_raw, list):
        shap_vals = np.asarray(shap_vals_raw[1], dtype=np.float64)
    elif shap_vals_raw.ndim == 3:
        shap_vals = np.asarray(shap_vals_raw[:, :, 1], dtype=np.float64)
    else:
        shap_vals = np.asarray(shap_vals_raw, dtype=np.float64)

    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    shap_df = pd.DataFrame({
        "feature": cols_c,
        "mean_abs_shap": mean_abs_shap,
        "group": ["Synthetic" if f in meta["feature_sets"]["C_no_balance_clean"] and f not in cols_base else "Real PaySim" for f in cols_c],
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    shap_df.to_csv(OUT_DIR / "shap_importance.csv", index=False)

    # Save SHAP sample arrays for crisp beeswarm chart in visual script
    np.savez_compressed(
        OUT_DIR / "shap_sample.npz",
        shap_values=shap_vals.astype(np.float32),
        X_values=X_shap.to_numpy(dtype=np.float32),
        feature_names=np.array(cols_c),
        y_values=y_te[shap_idx],
    )

    # Save PR & ROC curves for tuned models (on valid & champion on test) for plotting
    curves = {}
    for k in ["LogisticRegression_Tuned", "RandomForest_Tuned", "LightGBM_Tuned_under10", "XGBoost_Tuned_under10", "XGBoost_Tuned_full"]:
        if k in tuned_candidates:
            p_k = tuned_candidates[k]["valid_probs"]
            pr_p, pr_r, _ = precision_recall_curve(y_va, p_k)
            fpr_r, tpr_r, _ = roc_curve(y_va, p_k)
            # Downsample curves to 200 evenly spaced points for compact JSON
            idx_pr = np.linspace(0, len(pr_p) - 1, min(200, len(pr_p)), dtype=int)
            idx_roc = np.linspace(0, len(fpr_r) - 1, min(200, len(fpr_r)), dtype=int)
            curves[k] = {
                "valid_pr_auc": round(tuned_candidates[k]["pr_auc"], 5),
                "valid_roc_auc": round(tuned_candidates[k]["roc_auc"], 5),
                "pr_recall": pr_r[idx_pr].round(5).tolist(),
                "pr_precision": pr_p[idx_pr].round(5).tolist(),
                "roc_fpr": fpr_r[idx_roc].round(5).tolist(),
                "roc_tpr": tpr_r[idx_roc].round(5).tolist(),
            }
    # Add Champion Test PR curve + BASE-9 Valid/Test PR curves
    for label, y_ref, p_ref in [
        ("Champion_Test_C15", y_te, champ_cal_te),
        ("Champion_Valid_BASE9", y_va, base_raw_va),
        ("Champion_Test_BASE9", y_te, base_raw_te),
    ]:
        pr_p, pr_r, _ = precision_recall_curve(y_ref, p_ref)
        idx_pr = np.linspace(0, len(pr_p) - 1, min(200, len(pr_p)), dtype=int)
        curves[label] = {
            "pr_auc": round(float(average_precision_score(y_ref, p_ref)), 5),
            "roc_auc": round(float(roc_auc_score(y_ref, p_ref)), 5),
            "pr_recall": pr_r[idx_pr].round(5).tolist(),
            "pr_precision": pr_p[idx_pr].round(5).tolist(),
        }

    # Export Module 7 prediction tables (with step, amount, type, probs, tier)
    def assign_tier(p: np.ndarray) -> np.ndarray:
        return np.where(p >= t_block_frozen, "AUTO_BLOCK", np.where(p >= t_review_frozen, "MANUAL_REVIEW", "APPROVE"))

    valid_preds = valid[["step", "amount", "type", target]].copy()
    valid_preds["raw_prob"] = champ_raw_va.astype(np.float32)
    valid_preds["cal_prob"] = champ_cal_va.astype(np.float32)
    valid_preds["tier"] = assign_tier(champ_cal_va)
    valid_preds.to_parquet(OUT_DIR / "valid_predictions.parquet", index=False)

    test_preds = test[["step", "amount", "type", target]].copy()
    test_preds["raw_prob"] = champ_raw_te.astype(np.float32)
    test_preds["cal_prob"] = champ_cal_te.astype(np.float32)
    test_preds["tier"] = assign_tier(champ_cal_te)
    test_preds.to_parquet(OUT_DIR / "test_predictions.parquet", index=False)

    # Export Module 6 Deployment Bundle (`artifacts/model/`) — 100% portable, zero __main__ pickle deps!
    joblib.dump(champ_model, MODEL_DIR / "champion_model.joblib", compress=3)
    calibrator_params: dict = {"method": selected_cal_name}
    if selected_cal_name == "Platt_Sigmoid_OOF" and final_calibrator is not None:
        # Save standard sklearn LogisticRegression AND exact scalar params in JSON for portable API scoring
        joblib.dump(final_calibrator.lr, MODEL_DIR / "calibrator.joblib", compress=3)
        calibrator_params.update({
            "formula": "sigmoid(coef * logit(p_raw) + intercept)",
            "coef": float(final_calibrator.lr.coef_[0, 0]),
            "intercept": float(final_calibrator.lr.intercept_[0]),
        })
    elif selected_cal_name == "Prior_Odds_Bayes" and final_calibrator is not None:
        calibrator_params.update({
            "formula": "sigmoid(logit(p_raw) + delta)",
            "delta": float(final_calibrator.delta),
            "pi_train": float(final_calibrator.pi_train),
            "pi_target": float(final_calibrator.pi_target),
        })

    model_config = {
        "champion_name": champion_name,
        "training_regime": champ["regime"],
        "hyperparameters": champ["params"],
        "calibrator": selected_cal_name,
        "calibrator_params": calibrator_params,
        "calibrator_file": "calibrator.joblib" if selected_cal_name == "Platt_Sigmoid_OOF" else None,
        "model_file": "champion_model.joblib",
        "feature_set": "C_no_balance_clean",
        "features": cols_c,
        "base_ablation_features": cols_base,
        "meta_columns": meta["meta_columns"],
        "amount_median_by_type": meta["amount_median_by_type"],
        "outlier_fence_3xIQR_by_type": meta["outlier_fence_3xIQR_by_type"],
        "ordinal_order": meta["ordinal_order"],
        "risk_flag_min_code": meta["risk_flag_min_code"],
        "policy": {
            "type": "3-tier",
            "t_review": t_review_frozen,
            "t_block": t_block_frozen,
            "t_binary_guarded": t_binary_frozen,
            "cost_assumptions": {
                "fn_cost_rate": 1.0,
                "fp_autoblock_alpha": ALPHA_PRIMARY,
                "review_fixed_cost": REVIEW_FIXED_COST,
                "review_legit_friction": REVIEW_LEGIT_FRICTION,
                "review_fraud_catch_rate": REVIEW_FRAUD_CATCH,
                "fpr_value_guardrail": FPR_GUARDRAIL,
                "review_max_per_step": REVIEW_MAX_PER_STEP,
            },
        },
        "validation_metrics": {
            "pr_auc": round(champ["pr_auc"], 5),
            "roc_auc": round(champ["roc_auc"], 5),
            "binary_guarded": b_res,
            "three_tier": tier3_opt_va,
        },
        "test_metrics_frozen": {
            "pr_auc": round(test_pr_auc, 5),
            "roc_auc": round(test_roc_auc, 5),
            "pr_auc_in_scope": round(test_pr_auc_sc, 5),
            "roc_auc_in_scope": round(test_roc_auc_sc, 5),
            "base9_pr_auc": round(test_base_pr_auc, 5),
            "binary_guarded": test_binary_frozen,
            "three_tier": test_tier3_frozen,
        },
    }
    (MODEL_DIR / "model_config.json").write_text(json.dumps(model_config, indent=2), encoding="utf-8")

    # Save complete Module 5 summary JSON for charts & notebook
    summary = {
        "champion_name": champion_name,
        "champion_regime": champ["regime"],
        "champion_params": champ["params"],
        "tuned_candidates_valid": {
            k: {
                "pr_auc": round(v["pr_auc"], 5),
                "roc_auc": round(v["roc_auc"], 5),
                "brier": round(v["brier"], 6),
                "regime": v["regime"],
                "params": v["params"],
            }
            for k, v in tuned_candidates.items()
        },
        "test_family_summary": test_family_summary,
        "ablation_champion": {
            "valid_c15_pr_auc": round(champ["pr_auc"], 5),
            "valid_base9_pr_auc": round(float(average_precision_score(y_va, base_raw_va)), 5),
            "test_c15_pr_auc": round(test_pr_auc, 5),
            "test_base9_pr_auc": round(test_base_pr_auc, 5),
            "test_c15_roc_auc": round(test_roc_auc, 5),
            "test_base9_roc_auc": round(test_base_roc_auc, 5),
        },
        "calibration": {
            "selected": selected_cal_name,
            "valid_oof_comparison": cal_eval,
            "true_valid_fraud_rate_pct": round(100.0 * pi_valid, 4),
        },
        "eda_baselines_valid": eda_valid,
        "eda_baselines_test": eda_test,
        "amount_guard_thr_valid": amt_guard_thr_va,
        "binary_best_valid": binary_best_va,
        "binary_sweep_valid": binary_sweep_va,
        "tier3_valid": tier3_opt_va,
        "tier3_sensitivity_valid": tier3_sensitivity_va,
        "test_binary_frozen": test_binary_frozen,
        "test_binary_by_alpha": test_binary_by_alpha,
        "test_tier3_frozen": test_tier3_frozen,
        "shap_top_features": shap_df.to_dict(orient="records"),
        "curves": curves,
        "runtime_sec": round(time.time() - t_start, 1),
    }
    (OUT_DIR / "module5_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    model_mb = (MODEL_DIR / "champion_model.joblib").stat().st_size / (1024**2)
    print(f"\nExported Module 6 bundle to {MODEL_DIR} (champion_model.joblib = {model_mb:.2f} MB)")
    print(f"Exported Module 5 summary & Module 7 predictions to {OUT_DIR}")
    print(f"STAGE 2 COMPLETE in {time.time() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
