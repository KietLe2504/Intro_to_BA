"""
Generate 4 visual-first charts for:
  - docs/FE_FIXES_DECISION.md (Charts 01, 02, 03)
  - docs/NOTICE_TEAM_DISCUSSION_MAIN_VS_FE.md (Chart 04)

Computes empirical metrics directly from origin/FE's `data_synthetic.csv.gz`
and cites exact recorded ablation values from `origin/FE:Module_4_Feature_Engineering.ipynb`
(Cell 15). Does NOT train any models.

Usage:
  uv run --with pandas --with numpy --with matplotlib python3 generate_handoff_charts.py
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

DATA_PATH = Path("../data/data_synthetic.csv.gz")
FIG_DIR = Path("docs/figs")
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Consistent visual theme
C_BLUE = "#2563EB"
C_RED = "#DC2626"
C_AMBER = "#D97706"
C_GREEN = "#059669"
C_SLATE = "#334155"
C_GRAY = "#94A3B8"
C_BG = "#F8FAFC"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#CBD5E1",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.sans-serif": ["DejaVu Sans", "Arial", "sans-serif"],
    "axes.titleweight": "bold",
    "axes.titlesize": 12,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
})


def load_minimal() -> pd.DataFrame:
    cols = [
        "step", "type", "amount", "nameDest",
        "oldbalanceDest", "newbalanceDest", "isFraud",
    ]
    print(f"Loading {DATA_PATH} (minimal columns for charts)...")
    df = pd.read_csv(DATA_PATH, usecols=cols)
    return df


# ---------------------------------------------------------------------------
# CHART 1: Fix 1 — Destination Balance Leakage & origin/FE Ablation Proof
# ---------------------------------------------------------------------------
def make_chart_01(df: pd.DataFrame) -> None:
    print("Generating 01_fix1_dest_balance_leakage.png ...")
    sc = df[df["type"].isin(["TRANSFER", "CASH_OUT"])]
    tr = df[df["type"] == "TRANSFER"]

    def rates(sub: pd.DataFrame, mask: pd.Series) -> tuple[float, float]:
        f = sub["isFraud"] == 1
        return float(mask[~f].mean() * 100), float(mask[f].mean() * 100)

    tr_both0 = (tr["oldbalanceDest"] == 0) & (tr["newbalanceDest"] == 0)
    sc_both0 = (sc["oldbalanceDest"] == 0) & (sc["newbalanceDest"] == 0)
    sc_err_nz = ~np.isclose(sc["newbalanceDest"] - sc["oldbalanceDest"] - sc["amount"], 0.0, atol=1e-2)

    r1_l, r1_f = rates(tr, tr_both0)
    r2_l, r2_f = rates(sc, sc_both0)
    r3_l, r3_f = rates(sc, sc_err_nz)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.2), gridspec_kw={"width_ratios": [1.08, 1.0]})
    fig.suptitle(
        "FIX 1: Why We Drop Destination Balance Features (B_no_orig_balance → C_no_balance)",
        fontsize=14.5, fontweight="bold", color="#0F172A", y=0.98,
    )
    fig.text(
        0.5, 0.925,
        "Both dropped features require newbalanceDest (post-settlement state) — unavailable at real-time API scoring & flagged 'diagnostic only' in EDA [Q1.4]/[Q3.2]",
        ha="center", fontsize=10.2, color="#475569",
    )

    # Left panel: Real-data prevalence Legit vs Fraud
    labels = [
        "dest_balance_both_zero\n(TRANSFER only)",
        "dest_balance_both_zero\n(TRANSFER + CASH_OUT)",
        "errorBalanceDest ≠ 0\n(TRANSFER + CASH_OUT)",
    ]
    legit_vals = [r1_l, r2_l, r3_l]
    fraud_vals = [r1_f, r2_f, r3_f]
    y = np.arange(len(labels))
    h = 0.34

    b1 = ax1.barh(y + h / 2, legit_vals, height=h, color=C_BLUE, alpha=0.88, label="Legitimate (isFraud = 0)")
    b2 = ax1.barh(y - h / 2, fraud_vals, height=h, color=C_RED, alpha=0.90, label="Fraud (isFraud = 1)")

    for bar, val in zip(b1, legit_vals):
        ax1.text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", fontsize=9.5, color=C_BLUE, fontweight="bold")
    for bar, val in zip(b2, fraud_vals):
        ax1.text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", fontsize=9.5, color=C_RED, fontweight="bold")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 118)
    ax1.set_xlabel("% of Transactions Exhibiting Post-Transaction Indicator")
    ax1.set_title("A. Post-Transaction Balance Signal in Raw Data (6.36M rows)", pad=12, color="#0F172A")
    ax1.grid(axis="x", alpha=0.3, linestyle="--")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # Warning box on Left Panel
    ax1.text(
        0.50, -0.22,
        "Formula uses newbalanceDest = balance AFTER transaction settles/cancels.\n"
        "EDA [Q3.2] already marked these as 'no: balance field (diagnostic only)'.",
        transform=ax1.transAxes, ha="center", va="top", fontsize=9.2, color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#FEF2F2", edgecolor="#FCA5A5", linewidth=1.1),
    )

    # Right panel: Recorded ablation from origin/FE Cell 15
    ab_labels = [
        "A_full (21 cols)\nOrig + Dest Balance",
        "B_no_orig_balance (18 cols)\nDest Balance Kept [origin/FE]",
        "B − synthetic (12 cols)\nDest Balance Still Kept",
        "C_no_balance (16 → 15 clean)\nZero Balance [SELECTED]",
    ]
    ab_means = [0.999586, 0.813514, 0.802099, 0.588255]
    ab_stds = [0.000102, 0.003857, 0.005695, 0.031050]
    ab_colors = [C_RED, C_AMBER, "#F59E0B", C_GREEN]
    y2 = np.arange(len(ab_labels))

    bars = ax2.barh(y2, ab_means, xerr=ab_stds, height=0.48, color=ab_colors, alpha=0.90, capsize=4, edgecolor="white")
    for idx_b, (bar, mean, std, col) in enumerate(zip(bars, ab_means, ab_stds, ab_colors)):
        if idx_b == 3:
            # Place C_no_balance value cleanly inside the green bar so arrow to the right has zero overlap
            ax2.text(
                mean - 0.05, bar.get_y() + bar.get_height() / 2,
                f"{mean:.4f}", va="center", ha="right", fontsize=10.2, fontweight="bold", color="white",
            )
        else:
            ax2.text(
                mean + std + 0.018, bar.get_y() + bar.get_height() / 2,
                f"{mean:.4f}", va="center", ha="left", fontsize=10.0, fontweight="bold", color="#0F172A",
            )

    # Highlight +0.2253 shortcut jump between C and B cleanly to the right of C's error bar
    ax2.plot([0.8135, 0.8135], [1.24, 3.16], color=C_RED, linestyle=":", lw=1.5, alpha=0.85)
    ax2.annotate(
        "", xy=(0.8135, 3.0), xytext=(0.625, 3.0),
        arrowprops=dict(arrowstyle="<->", color=C_RED, lw=2.0),
    )
    ax2.text(
        0.825, 3.0, "+0.2253 PR-AUC\nfrom 2 post-tx cols",
        ha="left", va="center", fontsize=8.9, fontweight="bold", color=C_RED,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#FFF7ED", edgecolor="#FDBA74"),
    )

    ax2.set_yticks(y2)
    ax2.set_yticklabels(ab_labels, fontsize=9.6)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1.24)
    ax2.set_xlabel("Validation PR-AUC (LightGBM, 10:1 Undersample, 3 Seeds)")
    ax2.set_title("B. origin/FE Ablation Proof (Source: Module 4 Cell 15)", pad=12, color="#0F172A")
    ax2.grid(axis="x", alpha=0.3, linestyle="--")

    ax2.text(
        0.50, -0.22,
        "Synthetic features add only +0.0114 (0.8021 → 0.8135), whereas\n"
        "the 2 destination balance columns inflate PR-AUC by +0.2253!",
        transform=ax2.transAxes, ha="center", va="top", fontsize=9.2, color="#065F46",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#ECFDF5", edgecolor="#6EE7B7", linewidth=1.1),
    )

    plt.tight_layout(rect=[0, 0.06, 1, 0.89])
    plt.savefig(FIG_DIR / "01_fix1_dest_balance_leakage.png", dpi=190, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# CHART 2: Fix 2 — Why We Preserve `step`, Exact `amount`, and `train_full`
# ---------------------------------------------------------------------------
def make_chart_02(df: pd.DataFrame) -> None:
    print("Generating 02_fix2_metadata_and_full_train.png ...")
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18.2, 6.0))
    fig.suptitle(
        "FIX 2: Why We Preserve step & Raw amount Metadata + Export train_full",
        fontsize=14.5, fontweight="bold", color="#0F172A", y=0.98,
    )
    fig.text(
        0.5, 0.922,
        "Metadata columns are NEVER passed as model inputs — they unlock Module 5 cost-based thresholds, calibration & Module 7 rolling-window monitoring",
        ha="center", fontsize=10.2, color="#475569",
    )

    # Panel A: Daily fraud rate across 31 days (log scale so Days 1-30 & Day 31 are all legible)
    day = (df["step"] - 1) // 24 + 1
    by_day = df.assign(day=day).groupby("day")["isFraud"].agg(n="size", fraud="sum")
    by_day["rate_pct"] = 100.0 * by_day["fraud"] / by_day["n"]

    ax1.axvspan(1, 21, color="#DBEAFE", alpha=0.42, label="Train (step ≤ 504): 0.093%")
    ax1.axvspan(21, 26, color="#FEF3C7", alpha=0.55, label="Valid (505–624): 0.605%")
    ax1.axvspan(26, 31.5, color="#FEE2E2", alpha=0.50, label="Test (step ≥ 625): 1.481%")
    ax1.plot(by_day.index, by_day["rate_pct"], color=C_RED, lw=2.2, marker="o", markersize=3.8)
    ax1.axvline(21, color=C_SLATE, linestyle="--", lw=1.2)
    ax1.axvline(26, color=C_SLATE, linestyle="--", lw=1.2)
    ax1.set_yscale("log")
    ax1.set_ylim(0.03, 550)

    ax1.annotate(
        "16× fraud-rate jump\n(Train → Test)\nNeeds step for Mod 7\nrolling-window metrics",
        xy=(28.0, by_day.loc[28, "rate_pct"]),
        xytext=(10.5, 4.8),
        fontsize=8.5, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#FCA5A5"),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.4),
    )

    ax1.set_xlim(1, 31.5)
    ax1.set_xlabel("Simulation Day (derived from step)")
    ax1.set_ylabel("Daily Fraud Rate (%, log scale)")
    ax1.set_title("A. Why step Is Required (Module 7)", pad=10)
    ax1.grid(alpha=0.3, linestyle="--")
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # Panel B: Fraud Count Share vs Fraud Dollar Share across amount tiers (why `amount` is required)
    fraud_df = df.loc[df["isFraud"] == 1, ["amount"]]
    bins = [-1, 1e5, 5e5, 2e6, 5e6, np.inf]
    tier_labels = ["<100k", "100k–500k", "500k–2M", "2M–5M", "≥5M"]
    tiers = pd.cut(fraud_df["amount"], bins=bins, labels=tier_labels)
    t_cnt = fraud_df.groupby(tiers, observed=False).size()
    t_val = fraud_df.groupby(tiers, observed=False)["amount"].sum()
    cnt_pct = 100.0 * t_cnt / t_cnt.sum()
    val_pct = 100.0 * t_val / t_val.sum()

    x = np.arange(len(tier_labels))
    w = 0.36
    b1 = ax2.bar(x - w / 2, cnt_pct.values, width=w, color=C_BLUE, alpha=0.88, label="% of Fraud Count")
    b2 = ax2.bar(x + w / 2, val_pct.values, width=w, color=C_AMBER, alpha=0.92, label="% of Fraud Loss ($)")

    for bar, v in zip(b1, cnt_pct.values):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.4, color=C_BLUE, fontweight="bold")
    for bar, v in zip(b2, val_pct.values):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.4, color="#B45309", fontweight="bold")

    ax2.annotate(
        f"Top tier: {cnt_pct.iloc[-1]:.1f}% of cases,\nbut {val_pct.iloc[-1]:.1f}% of $ loss!",
        xy=(4 + w / 2, val_pct.iloc[-1]),
        xytext=(1.75, max(val_pct.max(), cnt_pct.max()) * 0.86),
        fontsize=8.8, fontweight="bold", color="#92400E",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFBEB", edgecolor="#FCD34D"),
        arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.4),
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(tier_labels, fontsize=9.2)
    ax2.set_ylim(0, max(val_pct.max(), cnt_pct.max()) * 1.20)
    ax2.set_xlabel("Transaction Amount Tier")
    ax2.set_ylabel("Share of Total Fraud (%)")
    ax2.set_title("B. Why Raw amount Is Required (Module 5 Cost)", pad=10)
    ax2.grid(axis="y", alpha=0.3, linestyle="--")
    ax2.legend(loc="upper left", fontsize=8.6, frameon=True, facecolor="white")

    # Panel C: train_undersampled vs train_full (volume & class prior distortion)
    tr_df = df[df["step"] <= 504]
    n_pos = int(tr_df["isFraud"].sum())
    n_neg_full = int((tr_df["isFraud"] == 0).sum())
    n_neg_under = n_pos * 10
    prior_full = 100.0 * n_pos / (n_pos + n_neg_full)
    prior_under = 100.0 * n_pos / (n_pos + n_neg_under)

    cats = ["train_undersampled\n(origin/FE only)\n61,831 rows", "train_full\n(Added in Fix 2)\n6,064,036 rows"]
    priors = [prior_under, prior_full]
    colors = [C_AMBER, C_GREEN]

    bars3 = ax3.bar([0, 1], priors, width=0.40, color=colors, alpha=0.90, edgecolor="white")
    for bar, p in zip(bars3, priors):
        ax3.text(bar.get_x() + bar.get_width() / 2, p + 0.3, f"{p:.3f}%", ha="center", va="bottom", fontsize=10.5, fontweight="bold", color="#0F172A")

    ax3.set_xticks([0, 1])
    ax3.set_xticklabels(cats, fontsize=9.2)
    ax3.set_xlim(-0.45, 1.55)
    ax3.set_ylim(0, 12.2)
    ax3.set_ylabel("Training Set Fraud Rate (%)")
    ax3.set_title("C. Why Export train_full + undersampled", pad=10)
    ax3.grid(axis="y", alpha=0.3, linestyle="--")

    # Place info box cleanly in open whitespace above train_full (zero overlap with orange bar)
    ax3.text(
        0.67, 0.56,
        "10:1 undersampling drops\n98.98% of legit rows &\nshifts fraud prior 98×.\n\n"
        "Exporting BOTH enables:\n"
        "• class_weight vs undersample\n"
        "• True-prior calibration\n"
        "• Fast iteration on 61.8k rows",
        transform=ax3.transAxes, ha="center", va="center", fontsize=8.4, color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.42", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.1),
    )

    plt.tight_layout(rect=[0, 0.02, 1, 0.89])
    plt.savefig(FIG_DIR / "02_fix2_metadata_and_full_train.png", dpi=190, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# CHART 3: Fix 3 — Exact Collinearity & Final Schema Waterfall
# ---------------------------------------------------------------------------
def make_chart_03(df: pd.DataFrame) -> None:
    print("Generating 03_fix3_collinearity_and_schema_diff.png ...")
    is_pay = (df["type"] == "PAYMENT").to_numpy()
    is_m = df["nameDest"].str.startswith("M").to_numpy()

    c00 = int((~is_pay & ~is_m).sum())
    c01 = int((~is_pay & is_m).sum())
    c10 = int((is_pay & ~is_m).sum())
    c11 = int((is_pay & is_m).sum())
    mat = np.array([[c00, c01], [c10, c11]], dtype=float)
    total = len(df)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 6.8), gridspec_kw={"width_ratios": [0.92, 1.38]})
    fig.suptitle(
        "FIX 3: Exact Duplicate Column (is_dest_merchant == type_PAYMENT) & Final Clean Schema",
        fontsize=14.2, fontweight="bold", color="#0F172A", y=0.98,
    )
    fig.text(
        0.5, 0.925,
        "100% row-for-row parity verified against origin/FE FE_OUTPUT.zip on all 15 shared features + target across train, valid & test",
        ha="center", fontsize=10.2, color="#065F46", fontweight="bold",
    )

    # Left panel: 2x2 contingency heatmap
    im = ax1.imshow(mat / total, cmap="Blues", vmin=0, vmax=0.85)
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["is_dest_merchant = 0\n(Customer C...)", "is_dest_merchant = 1\n(Merchant M...)"], fontsize=9.5)
    ax1.set_yticks([0, 1])
    ax1.set_yticklabels(["type_PAYMENT = 0\n(Other 4 types)", "type_PAYMENT = 1\n(PAYMENT)"], fontsize=9.5)
    ax1.set_title("A. Exact 2×2 Overlap Across All 6,362,620 Rows", pad=12)

    for i in range(2):
        for j in range(2):
            v = int(mat[i, j])
            pct = 100.0 * v / total
            txt_col = "white" if (v / total) > 0.45 else ("#DC2626" if v == 0 else "#0F172A")
            lbl = f"{v:,}\n({pct:.2f}%)" if v > 0 else "0\n(0.00%)\nZERO MISMATCH"
            ax1.text(j, i, lbl, ha="center", va="center", fontsize=10.5, fontweight="bold", color=txt_col)

    ax1.spines["top"].set_visible(True)
    ax1.spines["right"].set_visible(True)
    ax1.text(
        0.5, -0.20,
        "Pearson r = 1.0000  |  Exact Collinearity (VIF = ∞)\n"
        "Redundant for Logistic Regression → Drop is_dest_merchant, keep type_PAYMENT.",
        transform=ax1.transAxes, ha="center", va="top", fontsize=9.2, color="#1E3A8A",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=1.1),
    )

    # Right panel: Visual Schema Diff Card (plenty of vertical breathing room, zero overlap)
    ax2.axis("off")
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 11.2)
    ax2.set_title("B. Final Column Contract: origin/FE (18) → data_ready (15 Features + 3 Meta)", pad=12)

    boxes = [
        (
            0.2, 8.75, 9.6, 2.15, "#ECFDF5", "#34D399", "#065F46",
            "KEPT — BASE_only_clean (9 Real PaySim Features — No-Synthetic Ablation)",
            "log_amount  •  amount_to_type_median  •  is_amount_outlier  •  hour_of_day\n"
            "type_CASH_IN  •  type_CASH_OUT  •  type_PAYMENT  •  type_TRANSFER  •  dest_prior_tx_count",
        ),
        (
            0.2, 6.20, 9.6, 2.10, "#EFF6FF", "#60A5FA", "#1E40AF",
            "KEPT — SYN (6 Synthetic Ordinal Features → Combined = 15-Feature C_no_balance_clean)",
            "account_age_ord  •  device_status_ord  •  failed_attempts_ord\n"
            "addr_mismatch_ord  •  ip_billing_dist_ord  •  n_risk_flags",
        ),
        (
            0.2, 3.05, 4.65, 2.65, "#FEF2F2", "#F87171", "#991B1B",
            "DROPPED — Fix 1 (2 cols)",
            "✗ errorBalanceDest\n✗ dest_balance_both_zero\nPost-tx leakage: uses newbalanceDest",
        ),
        (
            5.15, 3.05, 4.65, 2.65, "#FFFBEB", "#FBBF24", "#92400E",
            "DROPPED — Fix 3 (1 col)",
            "✗ is_dest_merchant\n100% duplicate of type_PAYMENT\n(0 mismatches across 6.36M rows)",
        ),
        (
            0.2, 0.35, 9.6, 2.20, "#F5F3FF", "#A78BFA", "#5B21B6",
            "ADDED — Fix 2 Metadata (3 cols — NEVER passed as model inputs)",
            "+ step (Mod 7 rolling windows)   •   + amount (Mod 5 $ cost metric)   •   + type (segment audit)\n"
            "+ train_full.parquet (6,064,036 rows) exported alongside train_undersampled.parquet (61,831 rows)",
        ),
    ]

    for (x, y, w, h, fc, ec, tc, title, body) in boxes:
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.10,rounding_size=0.18",
            facecolor=fc, edgecolor=ec, linewidth=1.4,
        )
        ax2.add_patch(rect)
        ax2.text(x + 0.22, y + h - 0.30, title, fontsize=9.4, fontweight="bold", color=tc, va="top")
        ax2.text(x + 0.22, y + h - 0.85, body, fontsize=8.8, color="#1E293B", va="top", linespacing=1.48)

    plt.tight_layout(rect=[0, 0.05, 1, 0.89])
    plt.savefig(FIG_DIR / "03_fix3_collinearity_and_schema_diff.png", dpi=190, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# CHART 4: Notice Document (Item 4) — Branch & Rubric Gap Matrix
# ---------------------------------------------------------------------------
def make_chart_04() -> None:
    print("Generating 04_notice_main_vs_fe_gaps.png ...")
    fig, ax = plt.subplots(figsize=(15.5, 6.8))
    ax.axis("off")
    ax.set_xlim(0, 15.5)
    ax.set_ylim(0, 8.6)

    # Banner
    banner = patches.FancyBboxPatch(
        (0.2, 7.55), 15.1, 0.90, boxstyle="round,pad=0.08,rounding_size=0.15",
        facecolor="#FFFBEB", edgecolor="#F59E0B", linewidth=1.8,
    )
    ax.add_patch(banner)
    ax.text(
        7.75, 8.12,
        "NOTICE FOR TEAM DISCUSSION (ITEM 4): main vs origin/FE Reconciliation Gaps",
        ha="center", va="center", fontsize=13.5, fontweight="bold", color="#92400E",
    )
    ax.text(
        7.75, 7.77,
        "STATUS: NOT MODIFIED ON THIS BRANCH — Left intentionally for team alignment (Hoàng Nguyên Long + Dương Hùng Anh + Team) before final merge",
        ha="center", va="center", fontsize=9.6, color="#78350F",
    )

    # Column headers
    col_x = [0.25, 3.35, 7.05, 10.95]
    col_w = [2.95, 3.55, 3.75, 4.30]
    headers = ["Rubric / Repo Area", "main Branch (v1)", "origin/FE Branch (v2)", "Action Needed Before Submission"]

    for x, w, htxt in zip(col_x, col_w, headers):
        hdr = patches.FancyBboxPatch(
            (x, 6.65), w, 0.65, boxstyle="round,pad=0.04,rounding_size=0.10",
            facecolor="#1E293B", edgecolor="#1E293B",
        )
        ax.add_patch(hdr)
        ax.text(x + w / 2, 6.975, htxt, ha="center", va="center", fontsize=10.2, fontweight="bold", color="white")

    # Status styles: (bg, border, text_color)
    OK = ("#ECFDF5", "#6EE7B7", "#065F46")
    WARN = ("#FFFBEB", "#FCD34D", "#92400E")
    BAD = ("#FEF2F2", "#FCA5A5", "#991B1B")
    INFO = ("#EFF6FF", "#93C5FD", "#1E3A8A")
    NEUT = ("#F8FAFC", "#CBD5E1", "#334155")

    rows = [
        (
            "1. Module 1 & 3\nNotebooks",
            ("✓ Present (v1)\nModule_1 + Module_3\nkept in repo", OK),
            ("✗ Deleted on FE branch\nFE loads data_synthetic.csv\ndirectly (skips Mod 3)", BAD),
            ("Restore Module 1 & 3 notebooks\nupdated to v2 pipeline when\nmerging FE → main", INFO),
        ),
        (
            "2. Data_Dictionary.md\n(Graded in Rubric)",
            ("✓ Matches v1\nDocuments Long's 6\ncontinuous columns", OK),
            ("⚠ Outdated / Mismatched\nStill describes v1's 6 cols,\nNOT v2's 5 categorical cols", WARN),
            ("Update Data_Dictionary.md to\ndocument v2's 5 synthetic cols\n(matching synthetic_data.md)", INFO),
        ),
        (
            "3. Synthetic Generator\nPython Code",
            ("✓ In Repo (v1)\nInside Module_1 notebook\n(fully reproducible)", OK),
            ("✗ Missing from Repo\nOnly synthetic_data.md +\nGoogle Drive link exists", BAD),
            ("Commit the Python generator\nscript/notebook for v2\n(Rubric: all code in GitHub)", INFO),
        ),
        (
            "4. Synthetic Signal\nRealism",
            ("✗ Severe Leakage\nAUCs 0.948–0.994 →\nPR-AUC ~0.9985", BAD),
            ("✓ Realistic Soft Logit\nHeavy overlap; single-col\nAUCs 0.55–0.58", OK),
            ("Keep origin/FE v2 synthetic\ndesign as the team standard\n(already validated!)", OK),
        ),
        (
            "5. inc_scale = 0.25\n(consistent input)",
            ("— N/A\n(v1 did not use\nbalance consistency)", NEUT),
            ("⚠ Minor Indirect Link\nconsistent uses orig\nbalances (w_inc × 0.25)", WARN),
            ("Discuss with Hùng Anh:\nSet inc_scale = 0 if regenerated,\nor disclose clearly in report", INFO),
        ),
    ]

    row_h = 1.02
    gap = 0.14
    y_top = 6.45

    for idx, (area, c_main, c_fe, c_act) in enumerate(rows):
        y = y_top - (idx + 1) * row_h - idx * gap
        # Area cell
        p0 = patches.FancyBboxPatch(
            (col_x[0], y), col_w[0], row_h, boxstyle="round,pad=0.04,rounding_size=0.10",
            facecolor="#F1F5F9", edgecolor="#CBD5E1", linewidth=1.1,
        )
        ax.add_patch(p0)
        ax.text(col_x[0] + 0.16, y + row_h / 2, area, ha="left", va="center", fontsize=9.6, fontweight="bold", color="#0F172A")

        for k, (txt, style) in enumerate([c_main, c_fe, c_act], start=1):
            bg, ec, tc = style
            pk = patches.FancyBboxPatch(
                (col_x[k], y), col_w[k], row_h, boxstyle="round,pad=0.04,rounding_size=0.10",
                facecolor=bg, edgecolor=ec, linewidth=1.2,
            )
            ax.add_patch(pk)
            ax.text(
                col_x[k] + 0.16, y + row_h / 2, txt,
                ha="left", va="center", fontsize=8.8, color=tc, linespacing=1.32,
                fontweight="bold" if txt.startswith(("✓", "✗", "⚠")) else "normal",
            )

    # Footer note
    ax.text(
        7.75, 0.22,
        "None of the above blocks starting Module 5 modeling on data_ready/, but Items 1–3 are directly graded in the final submission rubric.",
        ha="center", va="center", fontsize=9.3, style="italic", color="#475569",
    )

    plt.tight_layout()
    plt.savefig(FIG_DIR / "04_notice_main_vs_fe_gaps.png", dpi=190, bbox_inches="tight")
    plt.close()


def main() -> None:
    df = load_minimal()
    make_chart_01(df)
    make_chart_02(df)
    make_chart_03(df)
    make_chart_04()
    print(f"All 4 charts saved to {FIG_DIR.resolve()}")


if __name__ == "__main__":
    main()
