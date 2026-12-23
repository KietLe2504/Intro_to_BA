"""
Module 5 — Stage 1: Controlled Model & Imbalance Benchmark Matrix + No-Synthetic Ablation.

Evaluates ALL 4 required model families (Logistic Regression, Random Forest, LightGBM, XGBoost)
across:
  1. train_undersampled (10:1, 61,831 rows — matching origin/FE)
  2. train_undersampled + SMOTENC (sampling_strategy=0.5 -> 84,315 rows)
  3. train_full (6,064,036 rows — natural prior & class-weighted / scale_pos_weight variants)
  4. No-synthetic ablation: BASE_only_clean (9 real PaySim features) vs C_no_balance_clean (15 features)

STRICT DISCIPLINE:
  - All evaluations are strictly on untouched `valid.parquet` (step 505..624).
  - `test.parquet` (step >= 625) is NOT loaded or touched anywhere in this script.
  - All scalers are fitted strictly on the active training split.

Usage:
  uv run --with scikit-learn --with lightgbm --with xgboost --with imbalanced-learn \
      --with pandas --with numpy --with pyarrow python3 module5/01_benchmark_matrix.py
"""

from __future__ import annotations

import argparse
import gc
import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from imblearn.over_sampling import SMOTENC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data_ready"
OUT_DIR = ROOT / "artifacts" / "module5"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
FPR_GUARDRAIL = 0.0151  # EDA [Q4] NHIMG 2026 false-positive rate by value guardrail
LOG_BEFORE_SCALE = ["amount_to_type_median", "dest_prior_tx_count"]
BIN_COLS = {"is_amount_outlier", "type_CASH_IN", "type_CASH_OUT", "type_PAYMENT", "type_TRANSFER"}


def scale_for_lr(
    X_tr: pd.DataFrame, X_va: pd.DataFrame, cols: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Fit log1p + StandardScaler strictly on train continuous/ordinal cols; leave binary cols 0/1."""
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


def precision_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    k = min(k, len(y_true))
    top_idx = np.argpartition(scores, -k)[-k:]
    return float(y_true[top_idx].mean())


def vdr_at_fpr_value_guardrail(
    y_true: np.ndarray, scores: np.ndarray, amounts: np.ndarray, fpr_limit: float = FPR_GUARDRAIL
) -> tuple[float, float, float]:
    """
    Value-Weighted Detection Rate (VDR) at the lowest score threshold whose
    declined legitimate dollar value stays <= fpr_limit * total_legit_value.
    Returns (vdr_pct, count_recall_pct, precision_pct).
    """
    order = np.argsort(-scores, kind="mergesort")
    y_s = y_true[order]
    a_s = amounts[order]

    is_fraud = y_s == 1
    cum_fraud_v = np.cumsum(a_s * is_fraud)
    cum_legit_v = np.cumsum(a_s * (~is_fraud))
    cum_tp = np.cumsum(is_fraud)

    total_fraud_v = float(cum_fraud_v[-1])
    total_legit_v = float(cum_legit_v[-1])
    total_fraud_n = int(cum_tp[-1])

    ok = np.flatnonzero(cum_legit_v <= fpr_limit * total_legit_v)
    if len(ok) == 0:
        return 0.0, 0.0, 0.0
    i = int(ok[-1])
    vdr = 100.0 * float(cum_fraud_v[i]) / max(total_fraud_v, 1e-9)
    rec = 100.0 * int(cum_tp[i]) / max(total_fraud_n, 1)
    prec = 100.0 * int(cum_tp[i]) / (i + 1)
    return vdr, rec, prec


def evaluate_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    amounts: np.ndarray,
    in_scope_mask: np.ndarray,
) -> dict:
    probs_clip = np.clip(probs.astype(np.float64), 1e-7, 1.0 - 1e-7)
    pr_auc = float(average_precision_score(y_true, probs_clip))
    roc_auc = float(roc_auc_score(y_true, probs_clip))
    brier = float(brier_score_loss(y_true, probs_clip))
    ll = float(log_loss(y_true, probs_clip))

    prec_c, rec_c, thr_c = precision_recall_curve(y_true, probs_clip)
    f1s = 2.0 * prec_c * rec_c / np.maximum(prec_c + rec_c, 1e-12)
    best_idx = int(np.argmax(f1s))
    best_f1 = float(f1s[best_idx])
    best_f1_prec = float(prec_c[best_idx])
    best_f1_rec = float(rec_c[best_idx])
    best_f1_thr = float(thr_c[min(best_idx, len(thr_c) - 1)]) if len(thr_c) else 0.5

    p100 = precision_at_k(y_true, probs_clip, 100)
    p1000 = precision_at_k(y_true, probs_clip, 1000)
    vdr_guard, rec_guard, prec_guard = vdr_at_fpr_value_guardrail(y_true, probs_clip, amounts)

    # In-scope TRANSFER + CASH_OUT metrics (EDA [Q4] alignment)
    pr_auc_sc = float(average_precision_score(y_true[in_scope_mask], probs_clip[in_scope_mask]))
    roc_auc_sc = float(roc_auc_score(y_true[in_scope_mask], probs_clip[in_scope_mask]))

    return {
        "pr_auc": round(pr_auc, 5),
        "roc_auc": round(roc_auc, 5),
        "pr_auc_in_scope": round(pr_auc_sc, 5),
        "roc_auc_in_scope": round(roc_auc_sc, 5),
        "best_f1": round(best_f1, 5),
        "best_f1_prec": round(best_f1_prec, 4),
        "best_f1_rec": round(best_f1_rec, 4),
        "best_f1_thr": round(best_f1_thr, 5),
        "p_at_100": round(p100, 4),
        "p_at_1000": round(p1000, 4),
        "vdr_at_151_fpr_pct": round(vdr_guard, 2),
        "recall_at_151_fpr_pct": round(rec_guard, 2),
        "prec_at_151_fpr_pct": round(prec_guard, 2),
        "brier": round(brier, 6),
        "log_loss": round(ll, 5),
    }


def make_smotenc(df_under: pd.DataFrame, cols: list[str], target: str) -> tuple[pd.DataFrame, np.ndarray]:
    cat_idx = [i for i, c in enumerate(cols) if c in BIN_COLS]
    X_arr = df_under[cols].to_numpy(dtype=np.float32)
    y_arr = df_under[target].to_numpy(dtype=np.int8)
    sm = SMOTENC(categorical_features=cat_idx, sampling_strategy=0.5, random_state=SEED)
    X_res, y_res = sm.fit_resample(X_arr, y_arr)
    out = pd.DataFrame(X_res, columns=cols)
    # Round integer/ordinal columns cleanly after interpolation
    for c in cols:
        if c not in ("log_amount", "amount_to_type_median"):
            out[c] = np.rint(out[c]).astype(np.int32)
    return out, y_res.astype(np.int8)


def main() -> None:
    t_start = time.time()
    meta = json.loads((DATA_DIR / "metadata.json").read_text(encoding="utf-8"))
    target = meta["target"]
    cols_c = meta["feature_sets"]["C_no_balance_clean"]
    cols_base = meta["feature_sets"]["BASE_only_clean"]

    print("=" * 78)
    print("MODULE 5 — STAGE 1: BENCHMARK MATRIX & NO-SYNTHETIC ABLATION (VALID ONLY)")
    print("=" * 78)

    # Load validation set (NEVER touch test.parquet here!)
    valid = pd.read_parquet(DATA_DIR / "valid.parquet")
    y_va = valid[target].to_numpy(dtype=np.int8)
    amt_va = valid["amount"].to_numpy(dtype=np.float64)
    in_scope_va = valid["type"].isin(["TRANSFER", "CASH_OUT"]).to_numpy()
    print(f"Loaded valid.parquet: {len(valid):,} rows | frauds={int(y_va.sum()):,} ({y_va.mean()*100:.4f}%)")

    # Load undersampled train (61,831 rows)
    tr_under = pd.read_parquet(DATA_DIR / "train_undersampled.parquet")
    y_under = tr_under[target].to_numpy(dtype=np.int8)
    print(f"Loaded train_undersampled.parquet: {len(tr_under):,} rows | frauds={int(y_under.sum()):,}")

    results: list[dict] = []

    def run_and_record(
        exp_id: str,
        model_family: str,
        regime: str,
        feature_set: str,
        cols: list[str],
        fit_predict_fn,
    ) -> None:
        t0 = time.time()
        probs, fit_sec, pred_ms_1k = fit_predict_fn()
        metrics = evaluate_predictions(y_va, probs, amt_va, in_scope_va)
        row = {
            "exp_id": exp_id,
            "model_family": model_family,
            "regime": regime,
            "feature_set": feature_set,
            "n_features": len(cols),
            **metrics,
            "fit_sec": round(fit_sec, 2),
            "pred_ms_per_1k": round(pred_ms_1k, 3),
        }
        results.append(row)
        print(
            f"  [{exp_id:32s}] PR-AUC={row['pr_auc']:.4f} | ROC={row['roc_auc']:.4f} | "
            f"F1*={row['best_f1']:.4f} | VDR@1.51%={row['vdr_at_151_fpr_pct']:5.1f}% | "
            f"Brier={row['brier']:.5f} | fit={fit_sec:5.1f}s"
        )

    # ------------------------------------------------------------------
    # BLOCK A: train_undersampled (10:1) — ALL 4 models on C-15
    # ------------------------------------------------------------------
    print("\n--- BLOCK A: train_undersampled (10:1, 61,831 rows) on C_no_balance_clean (15) ---")
    X_u_c = tr_under[cols_c].to_numpy(dtype=np.float32)
    X_va_c = valid[cols_c].to_numpy(dtype=np.float32)

    # 1. Logistic Regression (undersampled)
    def _lr_u():
        X_tr_s, X_va_s = scale_for_lr(tr_under, valid, cols_c)
        t0 = time.time()
        m = LogisticRegression(C=1.0, max_iter=500, random_state=SEED)
        m.fit(X_tr_s, y_under)
        ft = time.time() - t0
        t1 = time.time()
        p = m.predict_proba(X_va_s)[:, 1]
        pt = (time.time() - t1) * 1000.0 / (len(valid) / 1000.0)
        return p, ft, pt
    run_and_record("LR_under10_C15", "LogisticRegression", "under_10to1", "C_no_balance_clean", cols_c, _lr_u)

    # 2. Random Forest (undersampled)
    def _rf_u():
        t0 = time.time()
        m = RandomForestClassifier(
            n_estimators=200, max_depth=16, min_samples_leaf=5, n_jobs=12, random_state=SEED
        )
        m.fit(X_u_c, y_under)
        ft = time.time() - t0
        t1 = time.time()
        p = m.predict_proba(X_va_c)[:, 1]
        pt = (time.time() - t1) * 1000.0 / (len(valid) / 1000.0)
        return p, ft, pt
    run_and_record("RF_under10_C15", "RandomForest", "under_10to1", "C_no_balance_clean", cols_c, _rf_u)

    # 3. LightGBM (undersampled)
    def _lgb_u():
        t0 = time.time()
        m = lgb.LGBMClassifier(
            n_estimators=250, learning_rate=0.05, num_leaves=31, min_child_samples=30,
            subsample=0.8, colsample_bytree=0.8, n_jobs=12, random_state=SEED, verbose=-1
        )
        m.fit(X_u_c, y_under)
        ft = time.time() - t0
        t1 = time.time()
        p = m.predict_proba(X_va_c)[:, 1]
        pt = (time.time() - t1) * 1000.0 / (len(valid) / 1000.0)
        return p, ft, pt
    run_and_record("LGBM_under10_C15", "LightGBM", "under_10to1", "C_no_balance_clean", cols_c, _lgb_u)

    # 4. XGBoost (undersampled)
    def _xgb_u():
        t0 = time.time()
        m = xgb.XGBClassifier(
            n_estimators=250, learning_rate=0.05, max_depth=6, min_child_weight=10,
            subsample=0.8, colsample_bytree=0.8, tree_method="hist", eval_metric="aucpr",
            n_jobs=12, random_state=SEED
        )
        m.fit(X_u_c, y_under)
        ft = time.time() - t0
        t1 = time.time()
        p = m.predict_proba(X_va_c)[:, 1]
        pt = (time.time() - t1) * 1000.0 / (len(valid) / 1000.0)
        return p, ft, pt
    run_and_record("XGB_under10_C15", "XGBoost", "under_10to1", "C_no_balance_clean", cols_c, _xgb_u)

    # ------------------------------------------------------------------
    # BLOCK B: train_undersampled + SMOTENC (0.5) — ALL 4 models on C-15
    # ------------------------------------------------------------------
    print("\n--- BLOCK B: train_undersampled + SMOTENC (2:1, 84,315 rows) on C_no_balance_clean (15) ---")
    df_sm, y_sm = make_smotenc(tr_under, cols_c, target)
    X_sm_c = df_sm[cols_c].to_numpy(dtype=np.float32)

    def _lr_sm():
        X_tr_s, X_va_s = scale_for_lr(df_sm, valid, cols_c)
        t0 = time.time()
        m = LogisticRegression(C=1.0, max_iter=500, random_state=SEED)
        m.fit(X_tr_s, y_sm)
        ft = time.time() - t0
        t1 = time.time()
        p = m.predict_proba(X_va_s)[:, 1]
        pt = (time.time() - t1) * 1000.0 / (len(valid) / 1000.0)
        return p, ft, pt
    run_and_record("LR_smotenc_C15", "LogisticRegression", "under_smotenc", "C_no_balance_clean", cols_c, _lr_sm)

    def _rf_sm():
        t0 = time.time()
        m = RandomForestClassifier(
            n_estimators=200, max_depth=16, min_samples_leaf=5, n_jobs=12, random_state=SEED
        )
        m.fit(X_sm_c, y_sm)
        ft = time.time() - t0
        t1 = time.time()
        p = m.predict_proba(X_va_c)[:, 1]
        pt = (time.time() - t1) * 1000.0 / (len(valid) / 1000.0)
        return p, ft, pt
    run_and_record("RF_smotenc_C15", "RandomForest", "under_smotenc", "C_no_balance_clean", cols_c, _rf_sm)

    def _lgb_sm():
        t0 = time.time()
        m = lgb.LGBMClassifier(
            n_estimators=250, learning_rate=0.05, num_leaves=31, min_child_samples=30,
            subsample=0.8, colsample_bytree=0.8, n_jobs=12, random_state=SEED, verbose=-1
        )
        m.fit(X_sm_c, y_sm)
        ft = time.time() - t0
        t1 = time.time()
        p = m.predict_proba(X_va_c)[:, 1]
        pt = (time.time() - t1) * 1000.0 / (len(valid) / 1000.0)
        return p, ft, pt
    run_and_record("LGBM_smotenc_C15", "LightGBM", "under_smotenc", "C_no_balance_clean", cols_c, _lgb_sm)

    def _xgb_sm():
        t0 = time.time()
        m = xgb.XGBClassifier(
            n_estimators=250, learning_rate=0.05, max_depth=6, min_child_weight=10,
            subsample=0.8, colsample_bytree=0.8, tree_method="hist", eval_metric="aucpr",
            n_jobs=12, random_state=SEED
        )
        m.fit(X_sm_c, y_sm)
        ft = time.time() - t0
        t1 = time.time()
        p = m.predict_proba(X_va_c)[:, 1]
        pt = (time.time() - t1) * 1000.0 / (len(valid) / 1000.0)
        return p, ft, pt
    run_and_record("XGB_smotenc_C15", "XGBoost", "under_smotenc", "C_no_balance_clean", cols_c, _xgb_sm)

    del df_sm, X_sm_c, y_sm
    gc.collect()

    # ------------------------------------------------------------------
    # BLOCK C: train_full (6,064,036 rows) — ALL 4 models + weighting comparison
    # ------------------------------------------------------------------
    print("\n--- BLOCK C: train_full (6,064,036 rows) on C_no_balance_clean (15) ---")
    tr_full = pd.read_parquet(DATA_DIR / "train_full.parquet", columns=cols_c + [target])
    y_full = tr_full[target].to_numpy(dtype=np.int8)
    neg_pos_ratio = float((y_full == 0).sum() / max((y_full == 1).sum(), 1))
    print(f"Loaded train_full.parquet: {len(tr_full):,} rows | neg:pos = {neg_pos_ratio:.1f}:1")

    X_f_c = tr_full[cols_c].to_numpy(dtype=np.float32)

    # LR full (balanced & unweighted)
    X_f_s, X_va_s = scale_for_lr(tr_full, valid, cols_c)

    def _lr_f_bal():
        t0 = time.time()
        m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=300, random_state=SEED)
        m.fit(X_f_s, y_full)
        ft = time.time() - t0
        t1 = time.time()
        p = m.predict_proba(X_va_s)[:, 1]
        pt = (time.time() - t1) * 1000.0 / (len(valid) / 1000.0)
        return p, ft, pt
    run_and_record("LR_full_balanced_C15", "LogisticRegression", "full_balanced", "C_no_balance_clean", cols_c, _lr_f_bal)

    def _lr_f_unw():
        t0 = time.time()
        m = LogisticRegression(C=1.0, max_iter=300, random_state=SEED)
        m.fit(X_f_s, y_full)
        ft = time.time() - t0
        t1 = time.time()
        p = m.predict_proba(X_va_s)[:, 1]
        pt = (time.time() - t1) * 1000.0 / (len(valid) / 1000.0)
        return p, ft, pt
    run_and_record("LR_full_unweighted_C15", "LogisticRegression", "full_unweighted", "C_no_balance_clean", cols_c, _lr_f_unw)

    del X_f_s, X_va_s
    gc.collect()

    # Random Forest full (memory-safe subsampled bootstrap trees across all 6.06M rows)
    def _rf_f_bal():
        t0 = time.time()
        m = RandomForestClassifier(
            n_estimators=100, max_depth=16, min_samples_leaf=20,
            max_samples=0.15, class_weight="balanced_subsample",
            n_jobs=8, random_state=SEED,
        )
        m.fit(X_f_c, y_full)
        ft = time.time() - t0
        t1 = time.time()
        p = m.predict_proba(X_va_c)[:, 1]
        pt = (time.time() - t1) * 1000.0 / (len(valid) / 1000.0)
        return p, ft, pt
    run_and_record("RF_full_balanced_C15", "RandomForest", "full_balanced", "C_no_balance_clean", cols_c, _rf_f_bal)

    def _rf_f_unw():
        t0 = time.time()
        m = RandomForestClassifier(
            n_estimators=100, max_depth=16, min_samples_leaf=10,
            max_samples=0.15, n_jobs=8, random_state=SEED,
        )
        m.fit(X_f_c, y_full)
        ft = time.time() - t0
        t1 = time.time()
        p = m.predict_proba(X_va_c)[:, 1]
        pt = (time.time() - t1) * 1000.0 / (len(valid) / 1000.0)
        return p, ft, pt
    run_and_record("RF_full_unweighted_C15", "RandomForest", "full_unweighted", "C_no_balance_clean", cols_c, _rf_f_unw)

    # LightGBM full (unweighted, mild spw=10, full spw=1078)
    for tag, reg_name, spw in [
        ("LGBM_full_unweighted_C15", "full_unweighted", 1.0),
        ("LGBM_full_spw10_C15", "full_spw10", 10.0),
        ("LGBM_full_spw_full_C15", "full_spw_full", neg_pos_ratio),
    ]:
        def _lgb_f(spw_val=spw):
            t0 = time.time()
            m = lgb.LGBMClassifier(
                n_estimators=300, learning_rate=0.05, num_leaves=63, min_child_samples=50,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                scale_pos_weight=spw_val, n_jobs=12, random_state=SEED, verbose=-1
            )
            m.fit(X_f_c, y_full)
            ft = time.time() - t0
            t1 = time.time()
            p = m.predict_proba(X_va_c)[:, 1]
            pt = (time.time() - t1) * 1000.0 / (len(valid) / 1000.0)
            return p, ft, pt
        run_and_record(tag, "LightGBM", reg_name, "C_no_balance_clean", cols_c, _lgb_f)

    # XGBoost full (unweighted, mild spw=10, full spw=1078)
    for tag, reg_name, spw in [
        ("XGB_full_unweighted_C15", "full_unweighted", 1.0),
        ("XGB_full_spw10_C15", "full_spw10", 10.0),
        ("XGB_full_spw_full_C15", "full_spw_full", neg_pos_ratio),
    ]:
        def _xgb_f(spw_val=spw):
            t0 = time.time()
            m = xgb.XGBClassifier(
                n_estimators=300, learning_rate=0.05, max_depth=6, min_child_weight=20,
                subsample=0.8, colsample_bytree=0.8, tree_method="hist", eval_metric="aucpr",
                scale_pos_weight=spw_val, n_jobs=12, random_state=SEED
            )
            m.fit(X_f_c, y_full)
            ft = time.time() - t0
            t1 = time.time()
            p = m.predict_proba(X_va_c)[:, 1]
            pt = (time.time() - t1) * 1000.0 / (len(valid) / 1000.0)
            return p, ft, pt
        run_and_record(tag, "XGBoost", reg_name, "C_no_balance_clean", cols_c, _xgb_f)

    # ------------------------------------------------------------------
    # BLOCK D: No-Synthetic Ablation — BASE_only_clean (9 real features)
    # ------------------------------------------------------------------
    print("\n--- BLOCK D: No-Synthetic Ablation on BASE_only_clean (9 real PaySim features) ---")
    X_f_b = tr_full[cols_base].to_numpy(dtype=np.float32)
    X_va_b = valid[cols_base].to_numpy(dtype=np.float32)
    X_u_b = tr_under[cols_base].to_numpy(dtype=np.float32)

    def _lr_b():
        X_tr_s, X_va_s = scale_for_lr(tr_full, valid, cols_base)
        t0 = time.time()
        m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=300, random_state=SEED)
        m.fit(X_tr_s, y_full)
        ft = time.time() - t0
        t1 = time.time()
        p = m.predict_proba(X_va_s)[:, 1]
        pt = (time.time() - t1) * 1000.0 / (len(valid) / 1000.0)
        return p, ft, pt
    run_and_record("LR_full_balanced_BASE9", "LogisticRegression", "full_balanced", "BASE_only_clean", cols_base, _lr_b)

    def _rf_b():
        t0 = time.time()
        m = RandomForestClassifier(
            n_estimators=100, max_depth=16, min_samples_leaf=10,
            max_samples=0.15, n_jobs=8, random_state=SEED,
        )
        m.fit(X_f_b, y_full)
        ft = time.time() - t0
        t1 = time.time()
        p = m.predict_proba(X_va_b)[:, 1]
        pt = (time.time() - t1) * 1000.0 / (len(valid) / 1000.0)
        return p, ft, pt
    run_and_record("RF_full_unweighted_BASE9", "RandomForest", "full_unweighted", "BASE_only_clean", cols_base, _rf_b)

    def _lgb_b():
        t0 = time.time()
        m = lgb.LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=63, min_child_samples=50,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            n_jobs=12, random_state=SEED, verbose=-1
        )
        m.fit(X_f_b, y_full)
        ft = time.time() - t0
        t1 = time.time()
        p = m.predict_proba(X_va_b)[:, 1]
        pt = (time.time() - t1) * 1000.0 / (len(valid) / 1000.0)
        return p, ft, pt
    run_and_record("LGBM_full_unweighted_BASE9", "LightGBM", "full_unweighted", "BASE_only_clean", cols_base, _lgb_b)

    def _xgb_b():
        t0 = time.time()
        m = xgb.XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=6, min_child_weight=20,
            subsample=0.8, colsample_bytree=0.8, tree_method="hist", eval_metric="aucpr",
            n_jobs=12, random_state=SEED
        )
        m.fit(X_f_b, y_full)
        ft = time.time() - t0
        t1 = time.time()
        p = m.predict_proba(X_va_b)[:, 1]
        pt = (time.time() - t1) * 1000.0 / (len(valid) / 1000.0)
        return p, ft, pt
    run_and_record("XGB_full_unweighted_BASE9", "XGBoost", "full_unweighted", "BASE_only_clean", cols_base, _xgb_b)

    def _lgb_u_b():
        t0 = time.time()
        m = lgb.LGBMClassifier(
            n_estimators=250, learning_rate=0.05, num_leaves=31, min_child_samples=30,
            subsample=0.8, colsample_bytree=0.8, n_jobs=12, random_state=SEED, verbose=-1
        )
        m.fit(X_u_b, y_under)
        ft = time.time() - t0
        t1 = time.time()
        p = m.predict_proba(X_va_b)[:, 1]
        pt = (time.time() - t1) * 1000.0 / (len(valid) / 1000.0)
        return p, ft, pt
    run_and_record("LGBM_under10_BASE9", "LightGBM", "under_10to1", "BASE_only_clean", cols_base, _lgb_u_b)

    res_df = pd.DataFrame(results).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    res_df.to_csv(OUT_DIR / "benchmark_results.csv", index=False)
    (OUT_DIR / "benchmark_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )

    print("\n" + "=" * 78)
    print("TOP 12 BENCHMARK RESULTS (SORTED BY VALIDATION PR-AUC)")
    print("=" * 78)
    cols_show = [
        "exp_id", "feature_set", "regime", "pr_auc", "roc_auc",
        "best_f1", "vdr_at_151_fpr_pct", "brier", "fit_sec",
    ]
    print(res_df[cols_show].head(12).to_string(index=False))
    print(f"\nSaved benchmark results to {OUT_DIR / 'benchmark_results.csv'} ({time.time() - t_start:.1f}s total)")


WEIGHTS = (50, 100, 200, 400, 800, 1000)


def weighted_model(family: str, weight: int):
    """Fixed full-data settings within each family; change only the positive weight."""
    if family == "XGB":
        return xgb.XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=6, min_child_weight=20,
            subsample=0.8, colsample_bytree=0.8, tree_method="hist", eval_metric="aucpr",
            scale_pos_weight=weight, n_jobs=12, random_state=SEED,
        )
    if family == "LGBM":
        return lgb.LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=63, min_child_samples=50,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, max_delta_step=1.0,
            scale_pos_weight=weight, n_jobs=12, random_state=SEED, verbose=-1,
        )
    if family == "RF":
        return RandomForestClassifier(
            n_estimators=100, max_depth=16, min_samples_leaf=20, max_samples=0.15,
            class_weight={0: 1, 1: weight}, n_jobs=8, random_state=SEED,
        )
    if family == "LR":
        return LogisticRegression(C=1.0, class_weight={0: 1, 1: weight},
                                  max_iter=300, random_state=SEED)
    raise ValueError(f"Unknown model family: {family}")


def weight_sweep() -> None:
    """Supplementary validation-only experiment, independent of the frozen champion."""
    meta = json.loads((DATA_DIR / "metadata.json").read_text(encoding="utf-8"))
    cols, target = meta["features"], meta["target"]
    train = pd.read_parquet(DATA_DIR / "train_full.parquet", columns=cols + [target, "step"])
    valid = pd.read_parquet(DATA_DIR / "valid.parquet")
    if train.step.max() > 504 or not valid.step.between(505, 624).all():
        raise ValueError("Expected chronological train/validation splits")
    y = train[target].to_numpy(dtype=np.int8)
    labels = valid[target].to_numpy(dtype=np.int8)
    rows = []
    for family in ("XGB", "LGBM", "RF", "LR"):
        if family == "LR":
            x, v = scale_for_lr(train, valid, cols)
        else:
            x = train[cols].to_numpy(dtype=np.float32)
            v = valid[cols].to_numpy(dtype=np.float32)
        for weight in WEIGHTS:
            model = weighted_model(family, weight)
            start = time.perf_counter()
            model.fit(x, y)
            elapsed = time.perf_counter() - start
            scores = model.predict_proba(v)[:, 1]
            row = dict(family=family, weight=weight, train_rows=len(y), valid_rows=len(labels),
                       pr_auc=float(average_precision_score(labels, scores)),
                       brier=float(brier_score_loss(labels, scores)), fit_sec=round(elapsed, 2))
            print(row, flush=True)
            rows.append(row)
            del model
        del x, v
    pd.DataFrame(rows).to_csv(OUT_DIR / "weight_sweep.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weight-sweep", action="store_true", help="Run only the 24 full-train weight fits")
    if parser.parse_args().weight_sweep:
        weight_sweep()
    else:
        main()
