# Pre-Modelling FE Handoff Fixes (`origin/FE` → `data_ready/`)

**Branch:** `feat/fe-fixes-for-modelling` (branched directly from `origin/FE`)  
**Parity Guarantee:** Every shared column across `train_undersampled`, `valid`, and `test` matches `origin/FE:FE_OUTPUT.zip` **100% row-for-row** (`max abs diff ≤ 3.6e-6`, exact medians & `3×IQR` fences).  
**Scope:** Data preparation fixes **1–3 only** — no models trained, no changes to synthetic data generation (see [NOTICE_TEAM_DISCUSSION_MAIN_VS_FE.md](NOTICE_TEAM_DISCUSSION_MAIN_VS_FE.md) for Item 4).

---

## Summary at a Glance

| Fix | Change Applied | Evidence / Why | Impact on Modules 5–8 |
|---|---|---|---|
| **Fix 1** | Drop `errorBalanceDest`, `dest_balance_both_zero` (`B_no_orig_balance` → **`C_no_balance_clean`** + `BASE_only_clean`) | Both use post-transaction `newbalanceDest`; flagged `diagnostic only` in EDA `[Q1.4]/[Q3.2]`; inflate val PR-AUC by **`+0.2253`** | Makes model deployable in real-time API (Mod 6) & leak-free |
| **Fix 2** | Keep `step`, raw `amount`, `type` as **metadata** (not features) + export **`train_full.parquet`** alongside `train_undersampled.parquet` | Fraud rate jumps **`16×`** over `step`; top `9.1%` of fraud cases drive **`50.7%`** of `$` loss; 10:1 drops `98.98%` of legit rows | Unlocks Mod 5 `$` cost metric, calibration, class-weight comparison & Mod 7 rolling monitoring |
| **Fix 3** | Drop `is_dest_merchant` (keep `type_PAYMENT`) | **`0` mismatches** across all `6,362,620` rows (`r = 1.0000`, `VIF = ∞`) | Removes exact collinearity for Logistic Regression in Mod 5 |

---

## Fix 1 — Remove Post-Transaction Destination Balance Leakage

![Fix 1 — Destination Balance Leakage & Ablation Proof](figs/01_fix1_dest_balance_leakage.png)

- **Decision:** Use **`C_no_balance_clean` (15 features)** as the primary feature set and **`BASE_only_clean` (9 features)** as the mandatory no-synthetic ablation (as requested in Step 6 of `Tổng hợp FE và Hướng dẫn Model cho bước tiếp theo.md`).

---

## Fix 2 — Preserve Metadata (`step`, `amount`, `type`) & Export Full Train

![Fix 2 — Metadata & Full Train Justification](figs/02_fix2_metadata_and_full_train.png)

| Exported File (`data_ready/`) | Rows | Frauds | Fraud Rate | Step Range | Role in Modules 5–7 |
|---|---:|---:|---:|---|---|
| `train_full.parquet` | `6,064,036` | `5,621` | `0.0927%` | `1 – 504` | `class_weight` / `scale_pos_weight` comparison & probability calibration |
| `train_undersampled.parquet` | `61,831` | `5,621` | `9.0909%` | `1 – 504` | Fast baseline iteration (exact `origin/FE` seed=1 10:1 sample) |
| `valid.parquet` | `208,896` | `1,264` | `0.6051%` | `505 – 624` | Model selection, hyperparameter tuning & `$` cost threshold selection |
| `test.parquet` | `89,688` | `1,328` | `1.4807%` | `625 – 743` | Final held-out evaluation + Mod 7 rolling-window drift/performance |
| `metadata.json` | — | — | — | — | Tracked schema, train medians, `3×IQR` fences & ordinal maps for Mod 6 API |

---

## Fix 3 — Remove Exact Duplicate Feature (`is_dest_merchant`)

![Fix 3 — Exact Collinearity & Final Column Contract](figs/03_fix3_collinearity_and_schema_diff.png)

---

## Reproducibility

```bash
# 1. Regenerate ready-to-model parquet splits + metadata.json
uv run --with pandas --with numpy --with pyarrow \
    python3 prepare_modelling_data.py --input ../data/data_synthetic.csv.gz --output data_ready

# 2. Regenerate all charts in docs/figs/
uv run --with pandas --with numpy --with matplotlib \
    python3 generate_handoff_charts.py
```
