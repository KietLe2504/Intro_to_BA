"""
Generate tailored, minimal-aesthetic, exact-aspect-ratio figures for the
7-slide LaTeX Beamer deck (`slides/module5_team_report.tex`).

Visual style: Swiss minimalist (pure white canvas, restrained dark slate + single blue accent
+ semantic green/red highlights, crisp typography sized for 16:9 Beamer slides, zero clutter).

Usage:
  uv run --with pandas --with numpy --with matplotlib python3 slides/generate_slide_figs.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ART_DIR = ROOT / "artifacts" / "module5"
FIG_DIR = ROOT / "slides" / "figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Restrained minimalist palette
INK = "#0F172A"
MUTED = "#64748B"
RULE = "#CBD5E1"
BLUE = "#1D4ED8"
SKY = "#0284C7"
GREEN = "#047857"
AMBER = "#B45309"
RED = "#B91C1C"
PURPLE = "#6D28D9"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": RULE,
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.sans-serif": ["DejaVu Sans", "Arial", "sans-serif"],
    "axes.titleweight": "bold",
    "axes.titlesize": 11.2,
    "axes.labelsize": 9.8,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
})


def load_data() -> tuple[pd.DataFrame, dict, dict]:
    bench = pd.read_csv(ART_DIR / "benchmark_results.csv")
    summary = json.loads((ART_DIR / "module5_summary.json").read_text(encoding="utf-8"))
    shap_npz = dict(np.load(ART_DIR / "shap_sample.npz", allow_pickle=True))
    return bench, summary, shap_npz


# ---------------------------------------------------------------------------
# Slide 2A: Why we drop 2 destination balance columns (origin/FE Cell 15 ablation)
# ---------------------------------------------------------------------------
def make_s2_dest_drop() -> None:
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    labels = [
        "A_full (21)\nOrig + Dest Bal",
        "B_no_orig (18)\norigin/FE export",
        "B − synthetic (12)\nDest Bal kept",
        "C_no_balance\n15 clean [OURS]",
    ]
    means = [0.9996, 0.8135, 0.8021, 0.5883]
    stds = [0.0001, 0.0039, 0.0057, 0.0311]
    cols = ["#CBD5E1", "#F59E0B", "#FCD34D", GREEN]
    y = np.arange(len(labels))

    bars = ax.barh(y, means, xerr=stds, height=0.52, color=cols, capsize=3, edgecolor="none")
    for idx, (bar, m, s) in enumerate(zip(bars, means, stds)):
        if idx == 3:
            ax.text(m - 0.04, bar.get_y() + bar.get_height() / 2, f"{m:.4f}",
                    va="center", ha="right", fontsize=9.8, fontweight="bold", color="white")
        else:
            ax.text(m + s + 0.018, bar.get_y() + bar.get_height() / 2, f"{m:.4f}",
                    va="center", ha="left", fontsize=9.4, fontweight="bold", color=INK)

    ax.plot([0.8135, 0.8135], [1.26, 3.16], color=RED, linestyle=":", lw=1.4)
    ax.annotate("", xy=(0.8135, 3.0), xytext=(0.625, 3.0),
                arrowprops=dict(arrowstyle="<->", color=RED, lw=1.8))
    ax.text(0.83, 3.0, "+0.225 leak\n(2 dest bal cols)", va="center", ha="left",
            fontsize=8.6, fontweight="bold", color=RED)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.8, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.24)
    ax.set_xlabel("Validation PR-AUC (origin/FE Module 4 Cell 15)")
    ax.set_title("Fix 1: Post-Tx Destination Balance Inflates PR-AUC (+0.225)", loc="left", pad=8, color=INK)
    ax.grid(axis="x", alpha=0.25, linestyle="--")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "s2_dest_balance_drop.png", dpi=220, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Slide 2B: Minimal Final Column Contract (origin/FE 18 -> data_ready 15 + 3 meta)
# ---------------------------------------------------------------------------
def make_s2_contract() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.1))
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10.2)
    ax.set_title("Final Column Contract: origin/FE (18) → data_ready (15 Features + 3 Meta)",
                 loc="left", fontsize=10.6, fontweight="bold", color=INK, pad=6)

    cards = [
        (0.05, 7.65, 9.9, 2.25, "#F0FDF4", "#86EFAC", GREEN,
         "KEPT · BASE_only_clean (9 Real PaySim — No-Synthetic Ablation)",
         "log_amount · amount_to_type_median · is_amount_outlier · hour_of_day\n"
         "type_CASH_IN · type_CASH_OUT · type_PAYMENT · type_TRANSFER · dest_prior_tx_count"),
        (0.05, 5.15, 9.9, 2.15, "#EFF6FF", "#93C5FD", BLUE,
         "KEPT · SYN (6 Synthetic Ordinal → Combined = 15-Feature C_no_balance_clean)",
         "account_age_ord · device_status_ord · failed_attempts_ord\n"
         "addr_mismatch_ord · ip_billing_dist_ord · n_risk_flags"),
        (0.05, 2.55, 4.8, 2.25, "#FEF2F2", "#FCA5A5", RED,
         "DROPPED · Fix 1 (2 cols)",
         "× errorBalanceDest\n× dest_balance_both_zero\n(uses post-tx newbalanceDest)"),
        (5.15, 2.55, 4.8, 2.25, "#FFFBEB", "#FCD34D", AMBER,
         "DROPPED · Fix 3 (1 col)",
         "× is_dest_merchant\n100% identical to type_PAYMENT\n(0 mismatches in 6.36M rows)"),
        (0.05, 0.20, 9.9, 2.00, "#F8FAFC", "#94A3B8", INK,
         "ADDED · Fix 2 Metadata (NOT Model Inputs) + Full Train Export",
         "+ step (Mod 7 rolling windows) · + amount (Mod 5 $ cost) · + type (slice audit)\n"
         "+ train_full.parquet (6.06M) + train_undersampled.parquet (61.8k) · 100% parity w/ origin/FE"),
    ]

    for (x, y, w, h, fc, ec, tc, title, body) in cards:
        ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
                                            facecolor=fc, edgecolor=ec, lw=1.2))
        ax.text(x + 0.18, y + h - 0.28, title, fontsize=8.5, fontweight="bold", color=tc, va="top")
        ax.text(x + 0.18, y + h - 0.78, body, fontsize=7.9, color=INK, va="top", linespacing=1.42)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "s2_column_contract.png", dpi=220, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Slide 4: Benchmark Matrix (4 Models x Imbalance) & BASE-9 vs C-15 Ablation
# ---------------------------------------------------------------------------
def make_s4_benchmark(bench: pd.DataFrame, summary: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.7), gridspec_kw={"width_ratios": [1.38, 1.0]})

    b_c = bench[bench["feature_set"] == "C_no_balance_clean"].set_index("exp_id")["pr_auc"].to_dict()
    fam_labels = ["Logistic\nRegression", "Random\nForest", "LightGBM", "XGBoost"]
    regimes = [
        ("under_10to1 (61.8k)", ["LR_under10_C15", "RF_under10_C15", "LGBM_under10_C15", "XGB_under10_C15"], BLUE),
        ("under + SMOTENC", ["LR_smotenc_C15", "RF_smotenc_C15", "LGBM_smotenc_C15", "XGB_smotenc_C15"], "#D97706"),
        ("train_full (unweighted)", ["LR_full_unweighted_C15", "RF_full_unweighted_C15", "LGBM_full_unweighted_C15", "XGB_full_unweighted_C15"], SKY),
        ("train_full (weighted/spw)", ["LR_full_balanced_C15", "RF_full_balanced_C15", "LGBM_full_spw_full_C15", "XGB_full_spw10_C15"], RED),
        ("Optuna Tuned (Best)", [
            summary["tuned_candidates_valid"]["LogisticRegression_Tuned"]["pr_auc"],
            summary["tuned_candidates_valid"]["RandomForest_Tuned"]["pr_auc"],
            summary["tuned_candidates_valid"]["LightGBM_Tuned_under10"]["pr_auc"],
            summary["tuned_candidates_valid"]["XGBoost_Tuned_under10"]["pr_auc"],
        ], GREEN),
    ]

    x = np.arange(len(fam_labels))
    w = 0.155
    offsets = np.linspace(-2 * w, 2 * w, len(regimes))
    for (lbl, vals_or_keys, col), off in zip(regimes, offsets):
        vals = [v if isinstance(v, float) else b_c[v] for v in vals_or_keys]
        bars = ax1.bar(x + off, vals, width=w * 0.90, color=col, alpha=0.90, label=lbl, edgecolor="none")
        for idx_b, (bar, v) in enumerate(zip(bars, vals)):
            if lbl == "Optuna Tuned (Best)" or (idx_b == 2 and lbl.startswith("train_full (weighted")):
                ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}",
                         ha="center", va="bottom", fontsize=8.3, fontweight="bold",
                         color=GREEN if col == GREEN else RED)

    ax1.annotate(
        "LGBM spw=1078 collapses (0.034);\nrescued to 0.603 via max_delta_step",
        xy=(2 + offsets[3], 0.055), xytext=(0.02, 0.50),
        fontsize=8.0, fontweight="bold", color=RED,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FEF2F2", edgecolor="#FCA5A5"),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.2, connectionstyle="arc3,rad=0.10"),
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(fam_labels, fontsize=9.4, fontweight="bold", color=INK)
    ax1.set_ylim(0, 0.78)
    ax1.set_ylabel("Validation PR-AUC (C_no_balance_clean)")
    ax1.set_title("A. 4 Model Families × Imbalance Regimes (Untouched Valid)", loc="left", pad=8)
    ax1.grid(axis="y", alpha=0.25, linestyle="--")
    ax1.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white", edgecolor=RULE, ncol=2)

    # Panel B: BASE-9 vs C-15 Ablation
    ab = summary["ablation_champion"]
    b_map = bench.set_index("exp_id")["pr_auc"].to_dict()
    cats = ["LR Full\n(Valid)", "RF Full\n(Valid)", "XGB Full\n(Valid)", "Champion XGB\n(Valid)", "Champion XGB\n(TEST)"]
    base_v = [b_map["LR_full_balanced_BASE9"], b_map["RF_full_unweighted_BASE9"],
              b_map["XGB_full_unweighted_BASE9"], ab["valid_base9_pr_auc"], ab["test_base9_pr_auc"]]
    full_v = [b_map["LR_full_balanced_C15"], b_map["RF_full_unweighted_C15"],
              b_map["XGB_full_unweighted_C15"], ab["valid_c15_pr_auc"], ab["test_c15_pr_auc"]]
    y2 = np.arange(len(cats))
    h = 0.34
    b1 = ax2.barh(y2 + h / 2, base_v, height=h, color=BLUE, alpha=0.88, label="BASE-9 (Real PaySim only)")
    b2 = ax2.barh(y2 - h / 2, full_v, height=h, color=PURPLE, alpha=0.86, label="C-15 (9 Real + 6 Synthetic)")
    for bar, v in zip(b1, base_v):
        ax2.text(v + 0.012, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.5, color=BLUE, fontweight="bold")
    for bar, v, bv in zip(b2, full_v, base_v):
        ax2.text(v + 0.012, bar.get_y() + bar.get_height() / 2, f"{v:.3f} (+{v-bv:.3f})", va="center", fontsize=8.5, color=PURPLE, fontweight="bold")

    ax2.set_yticks(y2)
    ax2.set_yticklabels(cats, fontsize=8.9, fontweight="bold", color=INK)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 0.96)
    ax2.set_xlabel("PR-AUC")
    ax2.set_title("B. No-Synthetic Ablation (95.8% Signal Is Real)", loc="left", pad=8)
    ax2.grid(axis="x", alpha=0.25, linestyle="--")
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", edgecolor=RULE)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "s4_benchmark_ablation.png", dpi=220, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Slide 5: Minimal Calibration Reliability Diagram (5-Fold OOF on Valid)
# ---------------------------------------------------------------------------
def make_s5_calibration(summary: dict) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.9))
    cal = summary["calibration"]["valid_oof_comparison"]

    ax.plot([0, 1], [0, 1], color=MUTED, linestyle="--", lw=1.3, label="Perfect calibration (y = x)")
    specs = [
        ("Raw", "Raw under10 (ECE=0.0307, Brier=0.00972)", RED, "o", "--", 2.0),
        ("Prior_Odds_Bayes", "Prior-Odds Bayes (ECE=0.0020, Brier=0.00386)", AMBER, "s", "-.", 1.9),
        ("Platt_Sigmoid_OOF", "Platt Sigmoid [Selected] (ECE=0.0015, Brier=0.00345)", GREEN, "D", "-", 2.6),
        ("Isotonic_OOF", "Isotonic OOF (ECE=0.0003, Brier=0.00331)", BLUE, "^", ":", 1.8),
    ]
    for k, lbl, col, mk, ls, lw in specs:
        rel = cal[k]["reliability"]
        ax.plot(rel["mean_pred"], rel["frac_pos"], color=col, marker=mk, markersize=6.0, linestyle=ls, lw=lw, label=lbl)

    ax.annotate(
        "Raw under10 predicts ~55%\nwhere actual fraud is ~7%\n(6× over-prediction!)",
        xy=(0.55, 0.068), xytext=(0.06, 0.28),
        fontsize=8.3, fontweight="bold", color=RED,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#FEF2F2", edgecolor="#FCA5A5"),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.3),
    )

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Mean Predicted Fraud Probability (10 Bins)")
    ax.set_ylabel("Observed Fraud Fraction (Actual Rate)")
    ax.set_title("5-Fold OOF Calibration Reliability Diagram (Validation)", loc="left", pad=8)
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", edgecolor=RULE)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "s5_calibration_reliability.png", dpi=220, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Slide 6: Binary Cost Sensitivity (alpha=2/5/10%) + 3-Tier Split
# ---------------------------------------------------------------------------
def make_s6_cost_tiers(summary: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.15), gridspec_kw={"width_ratios": [1.12, 1.0]})

    sw = pd.DataFrame(summary["binary_sweep_valid"])
    t_vals = sw["threshold"].to_numpy()
    t_guard_min = float(t_vals[sw["within_151_guardrail"].to_numpy()].min())

    ax1.axvspan(t_guard_min, 0.95, color="#ECFDF5", alpha=0.60, label=f"EDA Guardrail Feasible (FPR ≤ 1.51%, T ≥ {t_guard_min:.2f})")
    ax1.axvline(t_guard_min, color=GREEN, linestyle=":", lw=1.5)

    for a_pct, col, ls, lw in [(2, BLUE, "--", 1.7), (5, INK, "-", 2.5), (10, RED, "-.", 1.7)]:
        c_m = sw[f"cost_alpha_{a_pct}"].to_numpy() / 1e6
        ax1.plot(t_vals, c_m, color=col, linestyle=ls, lw=lw, label=f"Binary Cost (α = {a_pct}%)")

    b5 = summary["binary_best_valid"]["0.05"]["guarded"]
    t3_va_m = summary["tier3_valid"]["total_business_cost"] / 1e6
    ax1.scatter([b5["threshold"]], [b5["total_business_cost"] / 1e6], s=70, color=INK, zorder=6, edgecolor="white", lw=1.2)
    ax1.axhline(t3_va_m, color=PURPLE, linestyle="--", lw=1.8, label=f"3-Tier Valid Cost (\\${t3_va_m:.1f}M, −94.9%)")

    ax1.annotate(
        f"Binary T* = {b5['threshold']:.2f}\nCost = \\${b5['total_business_cost']/1e6:.1f}M",
        xy=(b5["threshold"], b5["total_business_cost"] / 1e6), xytext=(0.47, 540),
        fontsize=8.3, fontweight="bold", color=INK,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=RULE),
        arrowprops=dict(arrowstyle="->", color=INK, lw=1.3),
    )

    ax1.set_xlim(0.0, 0.95)
    ax1.set_ylim(0, 1400)
    ax1.set_xlabel("Calibrated Threshold (p)")
    ax1.set_ylabel("Validation Business Cost (\\$M)")
    ax1.set_title("A. Binary Cost Sensitivity (α ∈ {2%, 5%, 10%}) vs 3-Tier", loc="left", pad=8)
    ax1.grid(alpha=0.25, linestyle="--")
    ax1.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", edgecolor=RULE)

    # Panel B: 3-Tier Volume vs Fraud Dollar Share (Valid & Test side-by-side cleanly)
    t3_va = summary["tier3_valid"]["tiers"]
    t3_te = summary["test_tier3_frozen"]["tiers"]

    def shares(t):
        tn = t["approve"]["count"] + t["manual_review"]["count"] + t["auto_block"]["count"]
        tf = t["approve"]["fraud_value"] + t["manual_review"]["fraud_value"] + t["auto_block"]["fraud_value"]
        return (
            [100 * t["approve"]["count"] / tn, 100 * t["manual_review"]["count"] / tn, 100 * t["auto_block"]["count"] / tn],
            [100 * t["approve"]["fraud_value"] / tf, 100 * t["manual_review"]["fraud_value"] / tf, 100 * t["auto_block"]["fraud_value"] / tf],
        )

    va_v, va_f = shares(t3_va)
    te_v, te_f = shares(t3_te)
    rows_lbl = ["Valid · All Txs\n(208.9k)", "Valid · Fraud \\$\n(\\$1.67B)", "Test · All Txs\n(89.7k)", "Test · Fraud \\$\n(\\$2.26B)"]
    data_rows = np.array([va_v, va_f, te_v, te_f])
    y2 = np.arange(4)

    t_cols = [GREEN, "#D97706", RED]
    t_names = ["APPROVE (< 0.010)", "MANUAL REVIEW (0.010–0.340)", "AUTO-BLOCK (≥ 0.340)"]
    lefts = np.zeros(4)
    for k in range(3):
        vals = data_rows[:, k]
        ax2.barh(y2, vals, left=lefts, height=0.52, color=t_cols[k], alpha=0.90, edgecolor="white", label=t_names[k])
        for ri, v in enumerate(vals):
            if v >= 6.5:
                ax2.text(lefts[ri] + v / 2, y2[ri], f"{v:.1f}%", ha="center", va="center",
                         fontsize=8.8, fontweight="bold", color="white")
        lefts += vals

    ax2.set_yticks(y2)
    ax2.set_yticklabels(rows_lbl, fontsize=8.6, fontweight="bold", color=INK)
    ax2.set_ylim(3.6, -1.15)
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Share (%)")
    ax2.set_title("B. 3-Tier Split: Frictionless Volume vs. Fraud Dollar Capture", loc="left", pad=8)
    ax2.legend(loc="upper center", ncol=3, fontsize=7.3, frameon=True, facecolor="white", edgecolor=RULE)
    ax2.grid(axis="x", alpha=0.25, linestyle="--")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "s6_cost_and_tiers.png", dpi=220, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Slide 7: Held-Out Test Cost vs EDA Baselines + Global SHAP Top 10
# ---------------------------------------------------------------------------
def make_s7_test_shap(summary: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.35), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # Left: Held-Out Test Total Cost vs EDA Baselines
    eda_t = summary["eda_baselines_test"]
    amt_k = [k for k in eda_t if k.startswith("Amount-Only")][0]
    labels = [
        "Do Nothing\n(Approve All)",
        "EDA Rule\n(TRANSFER > 200k)",
        "EDA Amount-Only\n(Valid 1.51% rule)",
        "Champion Binary\n(Frozen T*=0.30)",
        "Champion 3-Tier\n(Frozen 0.01/0.34)",
    ]
    costs = [
        eda_t["Do Nothing (Approve All)"]["total_business_cost"] / 1e6,
        eda_t["Documented Rule (TRANSFER > 200k)"]["total_business_cost"] / 1e6,
        eda_t[amt_k]["total_business_cost"] / 1e6,
        summary["test_binary_frozen"]["total_business_cost"] / 1e6,
        summary["test_tier3_frozen"]["total_business_cost"] / 1e6,
    ]
    cols = ["#CBD5E1", "#94A3B8", "#64748B", BLUE, GREEN]
    y = np.arange(len(labels))
    bars = ax1.barh(y, costs, height=0.54, color=cols, alpha=0.92, edgecolor="none")
    for idx, (bar, v) in enumerate(zip(bars, costs)):
        extra = "  (−96.6%!)" if idx == 4 else ("  (−90.8%)" if idx == 3 else "")
        ax1.text(v + 35, bar.get_y() + bar.get_height() / 2, f"\\${v:,.0f}M{extra}",
                 va="center", fontsize=8.8, fontweight="bold", color=GREEN if idx == 4 else INK)

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.8, fontweight="bold", color=INK)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 2750)
    ax1.set_xlabel("Held-Out Test Total Business Cost (\\$M, Lower Is Better)")
    ax1.set_title("A. Frozen Held-Out Test Cost vs. EDA [Q4] Baselines", loc="left", pad=8)
    ax1.grid(axis="x", alpha=0.25, linestyle="--")

    # Right: Global SHAP Top 10 (Real PaySim vs Synthetic)
    shap_df = pd.DataFrame(summary["shap_top_features"]).head(10)
    y2 = np.arange(len(shap_df))
    s_cols = [BLUE if g == "Real PaySim" else PURPLE for g in shap_df["group"]]
    bars2 = ax2.barh(y2, shap_df["mean_abs_shap"], height=0.60, color=s_cols, alpha=0.90, edgecolor="none")
    for bar, v in zip(bars2, shap_df["mean_abs_shap"]):
        ax2.text(v + 0.012, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.4, fontweight="bold", color=INK)

    p1 = patches.Patch(color=BLUE, label="Real PaySim Features (Top 8!)")
    p2 = patches.Patch(color=PURPLE, label="Synthetic Telemetry (#9)")
    ax2.legend(handles=[p1, p2], loc="lower right", fontsize=8.2, frameon=True, facecolor="white", edgecolor=RULE)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(shap_df["feature"], fontsize=8.8, fontweight="bold", color=INK)
    ax2.invert_yaxis()
    ax2.set_xlim(0, shap_df["mean_abs_shap"].max() * 1.20)
    ax2.set_xlabel("Mean |SHAP Value| (Impact on Fraud Log-Odds)")
    ax2.set_title("B. Global SHAP Explainability (Top 10 Drivers)", loc="left", pad=8)
    ax2.grid(axis="x", alpha=0.25, linestyle="--")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "s7_test_and_shap.png", dpi=220, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Slide 11: Held-Out Test Cost vs EDA Baselines + 3-Tier Action Matrix
# ---------------------------------------------------------------------------
def make_s11_test_results(summary: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.45), gridspec_kw={"width_ratios": [1.12, 1.0]})

    eda_t = summary["eda_baselines_test"]
    amt_k = [k for k in eda_t if k.startswith("Amount-Only")][0]
    labels = [
        "Do Nothing\n(Approve All)",
        "EDA Rule\n(TRANSFER > 200k)",
        "EDA Amount-Only\n(Valid 1.51% rule)",
        "Champion Binary\n(Frozen T*=0.30)",
        "Champion 3-Tier\n(Frozen 0.01/0.34)",
    ]
    costs = [
        eda_t["Do Nothing (Approve All)"]["total_business_cost"] / 1e6,
        eda_t["Documented Rule (TRANSFER > 200k)"]["total_business_cost"] / 1e6,
        eda_t[amt_k]["total_business_cost"] / 1e6,
        summary["test_binary_frozen"]["total_business_cost"] / 1e6,
        summary["test_tier3_frozen"]["total_business_cost"] / 1e6,
    ]
    cols = ["#CBD5E1", "#94A3B8", "#64748B", BLUE, GREEN]
    y = np.arange(len(labels))
    bars = ax1.barh(y, costs, height=0.54, color=cols, alpha=0.92, edgecolor="none")
    for idx, (bar, v) in enumerate(zip(bars, costs)):
        extra = "  (−96.6%!)" if idx == 4 else ("  (−90.8%)" if idx == 3 else "")
        ax1.text(v + 35, bar.get_y() + bar.get_height() / 2, f"\\${v:,.0f}M{extra}",
                 va="center", fontsize=8.8, fontweight="bold", color=GREEN if idx == 4 else INK)

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.8, fontweight="bold", color=INK)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 2780)
    ax1.set_xlabel("Held-Out Test Total Business Cost (\\$M, Lower Is Better)")
    ax1.set_title("A. Held-Out Test Total Cost vs. EDA [Q4] Baselines", loc="left", pad=8)
    ax1.grid(axis="x", alpha=0.25, linestyle="--")

    # Right: Clean 3-Tier Action Matrix on Test
    t3 = summary["test_tier3_frozen"]["tiers"]
    mat = np.array([
        [t3["approve"]["legit"], t3["approve"]["fraud"]],
        [t3["manual_review"]["legit"], t3["manual_review"]["fraud"]],
        [t3["auto_block"]["legit"], t3["auto_block"]["fraud"]],
    ], dtype=float)
    col_pct = mat / mat.sum(axis=0, keepdims=True) * 100.0

    ax2.imshow(col_pct, cmap="YlGnBu", vmin=0, vmax=105, aspect="auto")
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Actual LEGITIMATE\n(88,360 rows)", "Actual FRAUD\n(1,328 rows)"], fontsize=9.0, fontweight="bold", color=INK)
    ax2.set_yticks([0, 1, 2])
    ax2.set_yticklabels(["APPROVE\n(p < 0.010)", "MANUAL REVIEW\n(0.010–0.340)", "AUTO-BLOCK\n(p ≥ 0.340)"], fontsize=8.8, fontweight="bold", color=INK)
    ax2.set_title("B. Frozen 3-Tier Action Matrix (Held-Out Test)", loc="left", pad=8)
    ax2.spines["top"].set_visible(True)
    ax2.spines["right"].set_visible(True)

    notes = [
        ["True Negatives\n(Frictionless)", "Missed Fraud (FN)\nOnly \\$35.2M (1.6% \\$)"],
        ["Light Review\n(26.0 total/step)", "Analyst Catches\n\\$171.0M (7.6% \\$)"],
        ["False Auto-Blocks\n(FPR_val = 2.52%*)", "Stopped Immediately\n\\$2,056M (90.9% \\$)"],
    ]
    for i in range(3):
        for j in range(2):
            v = int(mat[i, j])
            pct = col_pct[i, j]
            tc = "white" if pct > 55 else INK
            ax2.text(j, i, f"{v:,} ({pct:.1f}%)\n{notes[i][j]}",
                     ha="center", va="center", fontsize=8.6, fontweight="bold", color=tc, linespacing=1.32)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "s11_test_results.png", dpi=220, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Slide 12: Global SHAP Top 12 + Directional Beeswarm Top 10
# ---------------------------------------------------------------------------
def make_s12_shap(summary: dict, shap_npz: dict) -> None:
    sv = shap_npz["shap_values"]
    Xv = shap_npz["X_values"]
    fnames = [str(f) for f in shap_npz["feature_names"]]

    shap_df = pd.DataFrame(summary["shap_top_features"]).head(10)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.65), gridspec_kw={"width_ratios": [0.95, 1.15]})

    y = np.arange(len(shap_df))
    s_cols = [BLUE if g == "Real PaySim" else PURPLE for g in shap_df["group"]]
    bars = ax1.barh(y, shap_df["mean_abs_shap"], height=0.60, color=s_cols, alpha=0.90, edgecolor="none")
    for bar, v in zip(bars, shap_df["mean_abs_shap"]):
        ax1.text(v + 0.012, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.4, fontweight="bold", color=INK)

    p1 = patches.Patch(color=BLUE, label="Real PaySim (Top 8!)")
    p2 = patches.Patch(color=PURPLE, label="Synthetic (#9)")
    ax1.legend(handles=[p1, p2], loc="lower right", fontsize=8.2, frameon=True, facecolor="white", edgecolor=RULE)
    ax1.set_yticks(y)
    ax1.set_yticklabels(shap_df["feature"], fontsize=8.9, fontweight="bold", color=INK)
    ax1.invert_yaxis()
    ax1.set_xlim(0, shap_df["mean_abs_shap"].max() * 1.18)
    ax1.set_xlabel("Mean |SHAP Value| (Impact on Log-Odds)")
    ax1.set_title("A. Global Feature Importance (Top 10)", loc="left", pad=8)
    ax1.grid(axis="x", alpha=0.25, linestyle="--")

    # Right: Directional Beeswarm
    rng = np.random.default_rng(42)
    sub_idx = rng.choice(len(sv), size=min(1400, len(sv)), replace=False)
    top10_names = shap_df["feature"].tolist()
    name_to_i = {n: i for i, n in enumerate(fnames)}
    cmap = plt.get_cmap("coolwarm")

    for row_i, fname in enumerate(top10_names):
        fi = name_to_i[fname]
        s_col = sv[sub_idx, fi]
        x_col = Xv[sub_idx, fi]
        lo, hi = np.percentile(x_col, [2, 98])
        c_norm = np.clip((x_col - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
        jitter = rng.uniform(-0.22, 0.22, size=len(s_col))
        ax2.scatter(s_col, np.full_like(s_col, row_i) + jitter, c=c_norm, cmap=cmap, s=8, alpha=0.55, edgecolors="none", rasterized=True)

    ax2.axvline(0.0, color=INK, lw=1.0, linestyle="--")
    ax2.set_yticks(np.arange(len(top10_names)))
    ax2.set_yticklabels(top10_names, fontsize=8.9, fontweight="bold", color=INK)
    ax2.invert_yaxis()
    ax2.set_xlabel("SHAP Value (← Pushes Legit  |  Pushes Fraud →)")
    ax2.set_title("B. Directional Impact (Blue = Low, Red = High Value)", loc="left", pad=8)
    ax2.grid(axis="x", alpha=0.25, linestyle="--")

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax2, fraction=0.032, pad=0.02)
    cbar.set_ticks([0.05, 0.95])
    cbar.set_ticklabels(["Low", "High"])
    cbar.set_label("Feature Value", fontsize=8.4)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "s12_shap_explainability.png", dpi=220, bbox_inches="tight")
    plt.close()


def main() -> None:
    bench, summary, shap_npz = load_data()
    make_s2_dest_drop()
    make_s2_contract()
    make_s4_benchmark(bench, summary)
    make_s5_calibration(summary)
    make_s6_cost_tiers(summary)
    make_s7_test_shap(summary)
    make_s11_test_results(summary)
    make_s12_shap(summary, shap_npz)
    print(f"All slide figures saved to {FIG_DIR}")


if __name__ == "__main__":
    main()
