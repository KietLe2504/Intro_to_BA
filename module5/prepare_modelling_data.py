"""
Prepare modelling splits from Module 3's cleaned Parquet (or the extended CSV).
The five simulated context fields depend on the label and a post-payment check.
Use the nine-feature ablation to assess performance without these fields.

Applies ONLY the 3 documented pre-modelling handoff fixes (see docs/FE_FIXES_DECISION.md):
  - Fix 1: Switch default feature set from B_no_orig_balance (18) to C_no_balance (drop
           post-transaction `errorBalanceDest` & `dest_balance_both_zero`); record BASE
           (no-synthetic) ablation set alongside C_no_balance.
  - Fix 2: Preserve `step`, raw `amount`, and `type` as metadata columns (not model inputs)
           for Module 5 cost-based evaluation & Module 7 rolling-window monitoring, and
           export BOTH `train_full.parquet` and `train_undersampled.parquet` (10:1, seed=1).
  - Fix 3: Drop `is_dest_merchant`, verified 100.00% identical to `type_PAYMENT` across all
           6,362,620 rows, eliminating exact multicollinearity for Logistic Regression.

Does NOT regenerate synthetic data or alter Module 1/3 (see docs/NOTICE_TEAM_DISCUSSION_MAIN_VS_FE.md).
Does NOT train any models.

For a CPU rebuild from the original PaySim CSV, follow README.md or run:
  uv run --no-project --python 3.13 --with-requirements module5/requirements.txt python reproduce.py --rebuild /path/to/PaySim.csv
To prepare splits only, run this script after Module 3. Override --output to
avoid replacing the committed splits in data_ready/.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Exact constants inherited from origin/FE:Module_4_Feature_Engineering.ipynb
TARGET = "isFraud"
SEED = 42
SPLIT = (504, 624)  # train: <=504 | valid: 505..624 | test: >=625
UNDER_RATIO = 10
UNDERSAMPLE_SEED = 1

ORDER = {
    "account_age": [">1y", "180-365d", "30-180d", "<30d"],
    "device_status": ["known", "new", "suspicious"],
    "failed_attempts": ["0", "1", "2-3", "4+"],
    "addr_mismatch": ["match", "mismatch"],
    "ip_billing_dist": ["same_city", "same_country", "foreign_near", "foreign_far"],
}

RISK_MIN = {
    "account_age": 3,
    "device_status": 1,
    "failed_attempts": 2,
    "addr_mismatch": 1,
    "ip_billing_dist": 2,
}

# Feature sets after Fixes 1 & 3 (zero post-transaction balance columns, zero duplicate cols)
BASE_CLEAN = [
    "log_amount",
    "amount_to_type_median",
    "is_amount_outlier",
    "hour_of_day",
    "type_CASH_IN",
    "type_CASH_OUT",
    "type_PAYMENT",
    "type_TRANSFER",
    "dest_prior_tx_count",
]

SYN_FEATURES = [f"{c}_ord" for c in ORDER] + ["n_risk_flags"]

C_NO_BALANCE_CLEAN = BASE_CLEAN + SYN_FEATURES  # 15 features (9 BASE + 6 SYN)

# Preserved alongside features for Module 5 (cost metric) & Module 7 (drift/rolling monitoring)
META_COLS = ["step", "amount", "type"]


def build_datasets(input_path: Path, output_dir: Path) -> dict:
    t0 = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/6] Loading extended PaySim data: {input_path}")
    df = (pd.read_parquet(input_path) if input_path.suffix == ".parquet"
          else pd.read_csv(input_path))
    # Normalize the categorical dtypes in Module 3’s cleaned Parquet export.
    df["type"] = df["type"].astype(str)
    print(f"      Loaded shape: {df.shape} ({time.time() - t0:.1f}s)")
    assert len(df) == 6_362_620, f"Expected 6,362,620 rows, got {len(df)}"

    # Drop auxiliary probability columns and legacy rule flag (matching origin/FE Cell 1)
    drop_aux = [c for c in df.columns if c.endswith("_p") or c == "isFlaggedFraud"]
    df = df.drop(columns=drop_aux)

    # Validate required columns and chronological ordering (matching origin/FE Cell 1)
    for col in [TARGET, "step", "type", "amount", "nameOrig", "nameDest", "hour_of_day"]:
        assert col in df.columns, f"Missing required column: {col}"
    assert df[TARGET].notna().all() and set(df[TARGET].unique()).issubset({0, 1})
    assert df["step"].notna().all() and np.isfinite(df["step"]).all()
    assert (df["amount"] >= 0).all()
    assert (df["hour_of_day"] == (df["step"] - 1) % 24).all()

    df = df.sort_values("step", kind="stable").reset_index(drop=True)
    assert df["step"].is_monotonic_increasing

    # Temporal split (exact origin/FE boundaries)
    df["split"] = np.select(
        [df["step"] <= SPLIT[0], df["step"] <= SPLIT[1]],
        ["train", "valid"],
        default="test",
    )

    # [2/6] Strictly prior-step destination velocity (exact origin/FE Cell 4 logic)
    print("[2/6] Computing strictly prior-step dest_prior_tx_count...")
    dest_step_counts = (
        df.groupby(["nameDest", "step"], sort=False)
        .size()
        .rename("tx_count")
        .reset_index()
    )
    dest_step_counts["cum_count"] = (
        dest_step_counts.groupby("nameDest", sort=False)["tx_count"].cumsum()
    )
    dest_step_counts["prior_count"] = (
        dest_step_counts["cum_count"] - dest_step_counts["tx_count"]
    )
    prior_map = dest_step_counts.set_index(["nameDest", "step"])["prior_count"]
    row_keys = pd.MultiIndex.from_frame(df[["nameDest", "step"]])
    df["dest_prior_tx_count"] = prior_map.reindex(row_keys).to_numpy().astype("int32")
    assert df["dest_prior_tx_count"].notna().all()

    # [3/6] Train-only amount statistics & transactional features (exact origin/FE Cell 6)
    print("[3/6] Computing train-only amount stats, type one-hot, and Fix 3 verification...")
    tr_mask = df["split"] == "train"
    tr = df.loc[tr_mask]

    med = tr.groupby("type")["amount"].median().to_dict()
    q = tr.groupby("type")["amount"].quantile([0.25, 0.75]).unstack()
    fence = (q[0.75] + 3.0 * (q[0.75] - q[0.25])).to_dict()

    df["log_amount"] = np.log1p(df["amount"]).astype("float32")
    df["amount_to_type_median"] = (df["amount"] / df["type"].map(med)).astype("float32")
    df["is_amount_outlier"] = (df["amount"] > df["type"].map(fence)).astype("int8")
    df["hour_of_day"] = df["hour_of_day"].astype("int8")

    for t in ["CASH_IN", "CASH_OUT", "PAYMENT", "TRANSFER"]:
        df[f"type_{t}"] = (df["type"] == t).astype("int8")

    # Verify Fix 3: is_dest_merchant is 100.00% identical to type_PAYMENT
    is_dest_merchant = df["nameDest"].str.startswith("M").astype("int8")
    mismatches = int((is_dest_merchant != df["type_PAYMENT"]).sum())
    assert mismatches == 0, f"Expected 0 mismatches between is_dest_merchant and type_PAYMENT, got {mismatches}"
    print(
        f"      Fix 3 verified: is_dest_merchant == type_PAYMENT on "
        f"{len(df):,}/{len(df):,} rows (0 mismatches) -> dropped from feature set."
    )

    # [4/6] Ordinal encoding for synthetic columns & n_risk_flags (exact origin/FE Cell 9)
    print("[4/6] Encoding synthetic ordinal features and n_risk_flags...")
    for col, order in ORDER.items():
        df[col] = df[col].astype(str)
        assert set(df[col].unique()) <= set(order), f"Unexpected categories in {col}"
        df[f"{col}_ord"] = df[col].map({lbl: i for i, lbl in enumerate(order)}).astype("int8")

    df["n_risk_flags"] = sum(
        (df[f"{c}_ord"] >= m).astype("int8") for c, m in RISK_MIN.items()
    ).astype("int8")

    # Fix 1 assertion: confirm zero balance columns in selected feature set
    forbidden_balance_cols = {
        "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
        "orig_drained", "errorBalanceOrig", "consistent",
        "errorBalanceDest", "dest_balance_both_zero",
    }
    assert forbidden_balance_cols.isdisjoint(C_NO_BALANCE_CLEAN), "Balance column leaked into features!"

    # Cast metadata dtypes cleanly
    df["step"] = df["step"].astype("int32")
    df["amount"] = df["amount"].astype("float64")
    df["type"] = df["type"].astype("category")
    df[TARGET] = df[TARGET].astype("int8")

    # [5/6] Split + exact origin/FE seed=1 10:1 undersampling on Train
    print("[5/6] Splitting Train / Valid / Test and generating 10:1 undersampled Train...")
    export_cols = META_COLS + C_NO_BALANCE_CLEAN + [TARGET]

    parts = {
        k: df.loc[df["split"] == k, export_cols].reset_index(drop=True).copy()
        for k in ("train", "valid", "test")
    }

    for name, part in parts.items():
        assert len(part) > 0
        assert part[C_NO_BALANCE_CLEAN].notna().all().all(), f"NaN in {name}"
        assert np.isfinite(part[C_NO_BALANCE_CLEAN].to_numpy(dtype="float64")).all(), f"Inf in {name}"
        assert part[META_COLS].notna().all().all(), f"NaN in metadata of {name}"

    train_full = parts["train"]
    pos = np.flatnonzero(train_full[TARGET].to_numpy() == 1)
    neg = np.flatnonzero(train_full[TARGET].to_numpy() == 0)

    # Exact RNG sequence from origin/FE Cells 14 & 17
    rng = np.random.default_rng(UNDERSAMPLE_SEED)
    sampled_neg = rng.choice(neg, size=len(pos) * UNDER_RATIO, replace=False)
    idx_seed1 = np.concatenate([pos, sampled_neg])
    rng.shuffle(idx_seed1)
    train_under = (
        train_full.iloc[idx_seed1]
        .sample(frac=1, random_state=SEED)
        .reset_index(drop=True)
    )

    assert len(train_under) == len(pos) * (UNDER_RATIO + 1)
    assert int(train_under[TARGET].sum()) == len(pos)

    # [6/6] Export Parquet files + metadata.json
    print("[6/6] Exporting Parquet files and metadata.json...")
    outputs = {
        "train_full": train_full,
        "train_undersampled": train_under,
        "valid": parts["valid"],
        "test": parts["test"],
    }

    split_stats = {}
    for name, frame in outputs.items():
        out_path = output_dir / f"{name}.parquet"
        frame.to_parquet(out_path, index=False, compression="snappy")
        size_mb = out_path.stat().st_size / (1024**2)
        n_fraud = int(frame[TARGET].sum())
        split_stats[name] = {
            "file": out_path.name,
            "rows": int(len(frame)),
            "fraud": n_fraud,
            "non_fraud": int(len(frame) - n_fraud),
            "fraud_rate_pct": round(float(frame[TARGET].mean() * 100), 4),
            "step_min": int(frame["step"].min()),
            "step_max": int(frame["step"].max()),
            "total_amount": round(float(frame["amount"].sum()), 2),
            "fraud_amount": round(float(frame.loc[frame[TARGET] == 1, "amount"].sum()), 2),
            "size_mb": round(size_mb, 2),
        }
        print(
            f"      {out_path.name:28s} | rows={len(frame):>9,} | "
            f"fraud={n_fraud:>5,} ({frame[TARGET].mean()*100:.4f}%) | {size_mb:.2f} MB"
        )

    metadata = {
        "schema_version": "origin-FE-v2-handoff-fixed",
        "source_branch": "origin/FE",
        "source_file": input_path.name,
        "target": TARGET,
        "meta_columns": META_COLS,
        "selected_feature_set": "C_no_balance_clean",
        "features": C_NO_BALANCE_CLEAN,
        "feature_sets": {
            "C_no_balance_clean": C_NO_BALANCE_CLEAN,
            "BASE_only_clean": BASE_CLEAN,
        },
        "changes_from_origin_FE": {
            "fix_1_dropped_dest_balance": [
                "errorBalanceDest",
                "dest_balance_both_zero",
            ],
            "fix_2_added_metadata_and_full_train": {
                "meta_columns_preserved": META_COLS,
                "train_exports": ["train_full.parquet", "train_undersampled.parquet"],
            },
            "fix_3_dropped_duplicate_col": {
                "dropped": "is_dest_merchant",
                "identical_to": "type_PAYMENT",
                "mismatches_across_6362620_rows": mismatches,
            },
        },
        "split_steps": list(SPLIT),
        "splits": split_stats,
        "amount_median_by_type": {str(k): float(v) for k, v in med.items()},
        "outlier_fence_3xIQR_by_type": {str(k): float(v) for k, v in fence.items()},
        "ordinal_order": ORDER,
        "risk_flag_min_code": RISK_MIN,
        "train_sampling": {
            "train_full": "Original distribution; no resampling (use for class_weight / calibration / SMOTE experiments)",
            "train_undersampled": {
                "method": "Random undersampling",
                "negative_to_positive_ratio": UNDER_RATIO,
                "seed": UNDERSAMPLE_SEED,
                "shuffle_seed": SEED,
            },
        },
        "valid_test": "Original distribution; no resampling",
        "scaling": "Not applied (fit scaler on train inside Module 5 pipeline for linear models)",
        "limitations": [
            "Synthetic features (account_age_ord..ip_billing_dist_ord, n_risk_flags) were generated using isFraud in origin/FE; always report BASE_only_clean alongside C_no_balance_clean in Module 5.",
            "dest_prior_tx_count requires a strictly prior-step destination counter when serving live predictions in Module 6.",
            "See docs/Data_Dictionary.md and module5/generate_synthetic.py for the frozen categorical schema.",
        ],
    }

    meta_path = output_dir / "metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"      Saved metadata to {meta_path}")
    print(f"ALL DONE in {time.time() - t0:.1f}s.")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare chronological modelling splits from extended PaySim data.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("working/cleaning/data_cleaned_v2_pre_fe.parquet"),
        help="Module 3 cleaned Parquet (default) or the extended CSV/CSV.gz",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data_ready"),
        help="Output directory for parquet files and metadata.json",
    )
    args = parser.parse_args()
    build_datasets(args.input, args.output)


if __name__ == "__main__":
    main()
