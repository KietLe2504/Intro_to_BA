# Module 5 — Model Development & Business Cost Optimization Report

**Branch:** `feat/fe-fixes-for-modelling` | **Data:** `data_ready/` (15 leak-free features + 9-feature `BASE` ablation)  
**Zero-Leakage Discipline:** All 23 benchmark runs, Optuna tuning, 5-fold OOF calibration, and threshold selection used **Validation (`step 505–624`) only**. Held-out **Test (`step ≥ 625`)** was scored **once** with frozen model, calibrator, and thresholds.

---

## Executive Summary

| Deliverable / Metric | Validation (`208,896` rows, `0.605%` fraud) | Held-Out Test (`89,688` rows, `1.481%` fraud) |
|---|---:|---:|
| **Champion Model** (`0.10 MB` `.joblib`) | `XGBoost_Tuned_under10` + Platt Sigmoid | Frozen from Valid |
| **PR-AUC (`C-15` / In-Scope `TRANSFER+CASH_OUT`)** | **`0.6342`** (`0.635`) | **`0.7215`** (`0.7222`) |
| **No-Synthetic Ablation (`BASE-9`, 0 synthetic)** | `0.5888` *(+`0.0455` synth lift)* | **`0.6911`** *(+`0.0304` synth lift; `95.8%` real signal)* |
| **ROC-AUC** | `0.9778` | `0.9776` |
| **Calibration (5-Fold OOF Platt Sigmoid)** | Brier `0.00972 → 0.00345` (`-64.5%`), ECE `0.00147` | Smooth calibrated risk score for Mod 6 UI |
| **Binary Policy (`T* = 0.300`, `α=5%`, `≤1.51%` FPR)** | VDR `87.04%` \| FPR `1.504%` \| F1 `0.572` \| Cost `$240.6M` | VDR `91.66%` \| Prec `75.2%` \| F1 `0.653` \| Cost `$208.1M` |
| **3-Tier Policy (`T_rev = 0.010`, `T_blk = 0.340`)** | **Eff. VDR `96.96%`** \| AutoBlk FPR `1.213%` \| **`$84.6M`** (`-94.9%`) | **Eff. VDR `97.69%`** \| `26.0` rev/step \| **`$77.3M`** (**`-96.6%`**) |

---

## 1. Benchmark Matrix (4 Models × Imbalance Strategies) & Ablation

![Module 5 Benchmark & No-Synthetic Ablation](figs/m5_01_benchmark_and_ablation.png)

| Tuned Model Family | Best Regime | Valid PR-AUC | Valid ROC-AUC | Test PR-AUC | Test ROC-AUC | Test P@100 | Test P@1000 |
|---|---|---:|---:|---:|---:|---:|---:|
| **XGBoost (Champion)** | `under_10to1` (Optuna) | **`0.6342`** | `0.9778` | `0.7215` | `0.9776` | `100.0%` | `75.7%` |
| LightGBM (Runner-up) | `under_10to1` (Optuna) | `0.6285` | `0.9793` | `0.7276` | `0.9779` | `100.0%` | `77.3%` |
| XGBoost (Full Challenger) | `train_full` (`6.06M`) | `0.6118` | `0.9808` | `0.7316` | `0.9797` | `100.0%` | `77.5%` |
| LightGBM (Full Stabilized) | `train_full` + `max_delta_step` | `0.6033` | `0.9813` | `0.7344` | `0.9800` | `100.0%` | `77.8%` |
| Random Forest | `under_10to1` (Optuna) | `0.6016` | `0.9768` | `0.7071` | `0.9750` | `100.0%` | `76.2%` |
| Logistic Regression | `train_full` (`C=0.1`) | `0.3616` | `0.9486` | `0.4337` | `0.9416` | `89.0%` | `53.4%` |

- **Key takeaways:** (1) Tree ensembles beat linear LR by **`+0.27` PR-AUC** (nonlinear `type × amount × hour × velocity` interactions); (2) **SMOTENC hurt all 4 models** and degraded Brier `2.5×–4×`; (3) **`train_full` challengers** (`XGBoost`/`LightGBM` with `max_delta_step`) generalized slightly stronger on Test (`0.732–0.734`) — worth tracking as challengers in **Module 7**, while strictly honoring Validation-based selection here.

---

## 2. Precision-Recall Curves & 5-Fold OOF Probability Calibration

![PR Curves & Calibration Reliability](figs/m5_02_pr_roc_and_calibration.png)

- **Selected Calibrator:** **Platt Sigmoid** (`sigmoid(coef * logit(p_raw) + intercept)`, stored as 2 portable scalars in `artifacts/model/model_config.json`) — reduces Valid OOF Brier by `64.5%` (`0.00972 → 0.00345`), ECE by `21×` (`0.0307 → 0.00147`), and aligns mean predicted rate (`0.604%`) to true Valid fraud rate (`0.605%`) without altering PR-AUC.

---

## 3. Business Cost Threshold Optimization & 3-Tier Policy

![Cost Sensitivity & 3-Tier Policy Split](figs/m5_03_cost_curve_and_sensitivity.png)

**Cost Model Assumptions:** Missed fraud (`FN`) = `100% × amount`; False auto-block (`FP`) = `α × amount` (`α = 5%` primary, sensitivity `2%–10%`); Manual review = `$500` analyst cost + `0.5% × amount` light friction + `90%` analyst fraud catch rate (`≤ 50 reviews/step` cap); Auto-block guardrail = EDA's **`FPR by value ≤ 1.51%`**.

---

## 4. Head-to-Head vs. EDA `[Q4]` Baselines & Held-Out Test Matrix

![Policy Comparison vs EDA Baselines & Test Action Matrix](figs/m5_04_policy_comparison_and_cm.png)

| Policy (Frozen Thresholds on Held-Out Test, `$2.26B` Fraud) | VDR / Eff. VDR | Auto-Block FPR (val) | Alerts / Step | Total Business Cost | Net Loss Avoided |
|---|---:|---:|---:|---:|---:|
| Do Nothing (Approve All) | `0.00%` | `0.00%` | `0.0` | `$2,262.5M` | `$0.0M` |
| EDA Documented Rule (`TRANSFER > 200k`) | `50.09%` | `37.30%` *(violates!)* | `53.4` | `$1,395.9M` | `$866.6M` |
| EDA Amount-Only (`≥ $7.82M`, Valid `1.51%` rule) | `46.57%` | `3.67%` *(drifted)* | `1.4` | `$1,235.0M` | `$1,027.5M` |
| **Champion Binary (`T* = 0.300`)** | `91.66%` | `2.73%` | `8.6` | `$208.1M` | `$2,054.4M` |
| **Champion 3-Tier (`T_rev=0.010`, `T_blk=0.340`)** | **`97.69%`** | `2.52%`* | `7.6` blk + `26.0` rev | **`$77.3M`** (`-96.6%`) | **`$2,185.2M`** |

> **Direct Handoff to Module 7 (Monitoring):** Both EDA's Amount-Only rule (`1.49% → 3.67%`) and our frozen Auto-Block threshold (`1.21% → 2.52%`) crossed the `1.51%` FPR-by-value guardrail on Test due to tail-of-month legitimate volume decline — concrete proof for setting an automated **rolling-window FPR drift & re-thresholding trigger** in Module 7.

---

## 5. Model Explainability (SHAP TreeExplainer)

![SHAP Feature Importance & Beeswarm](figs/m5_05_shap_explainability.png)

- **Top 8 drivers are 100% Real PaySim features** (`type_PAYMENT`, `dest_prior_tx_count`, `hour_of_day`, `log_amount`, `type_CASH_OUT`, `type_TRANSFER`, `type_CASH_IN`, `amount_to_type_median`); the strongest synthetic feature (`n_risk_flags`) ranks **#9** as a realistic secondary tie-breaker.

---

## 6. Exported Artifacts Ready for Modules 6 & 7

| Artifact | Purpose |
|---|---|
| `artifacts/model/champion_model.joblib` (`0.10 MB`) | Lightweight tuned XGBoost model for free-tier FastAPI / Streamlit (Mod 6) |
| `artifacts/model/calibrator.joblib` + `model_config.json` | Portable Platt calibrator, `T_review=0.010`, `T_block=0.340`, train medians, `3×IQR` fences & ordinal maps (Mod 6) |
| `artifacts/module5/valid_predictions.parquet` & `test_predictions.parquet` | Scored transactions with `step`, `amount`, `type`, `cal_prob`, `tier` (Mod 7 Evidently & rolling metrics) |
| `Module_5_Model_Development.ipynb` | Executed end-to-end grading notebook |
