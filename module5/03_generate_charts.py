"""
Module 5 — Stage 3: Generate 5 Publication-Grade Visual Charts for docs/MODULE_5_MODEL_REPORT.md
and Module_5_Model_Development.ipynb directly from verified Stage 1 & Stage 2 artifacts.

Charts written to docs/figs/:
  1. m5_01_benchmark_and_ablation.png     (4 models x imbalance strategies + BASE-9 vs C-15 ablation)
  2. m5_02_pr_roc_and_calibration.png     (Tuned PR curves + 5-fold OOF Calibration reliability)
  3. m5_03_cost_curve_and_sensitivity.png (Cost curve alpha=2/5/10% + 3-Tier Test breakdown)
  4. m5_04_policy_comparison_and_cm.png   (EDA Baselines vs Champion Cost + 3-Tier Test matrix)
  5. m5_05_shap_explainability.png        (Global SHAP real vs synthetic + directional beeswarm)

Usage:
  uv run --with pandas --with numpy --with matplotlib python3 module5/03_generate_charts.py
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
FIG_DIR = ROOT / "docs" / "figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

C_BLUE = "#2563EB"
C_RED = "#DC2626"
C_AMBER = "#D97706"
C_GREEN = "#059669"
C_PURPLE = "#7C3AED"
C_DARK = "#0F172A"
C_SLATE = "#475569"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#CBD5E1",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.sans-serif": ["DejaVu Sans", "Arial", "sans-serif"],
    "axes.titleweight": "bold",
    "axes.titlesize": 11.8,
    "axes.labelsize": 10.2,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
})


def load_artifacts() -> tuple[pd.DataFrame, dict, dict]:
    bench = pd.read_csv(ART_DIR / "benchmark_results.csv")
    summary = json.loads((ART_DIR / "module5_summary.json").read_text(encoding="utf-8"))
    shap_npz = dict(np.load(ART_DIR / "shap_sample.npz", allow_pickle=True))
    return bench, summary, shap_npz


# ---------------------------------------------------------------------------
# CHART 1: Benchmark Matrix (4 Models x Imbalance) + No-Synthetic Ablation
# ---------------------------------------------------------------------------
def make_chart_01(bench: pd.DataFrame, summary: dict) -> None:
    print("Generating m5_01_benchmark_and_ablation.png ...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.4), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.suptitle(
        "Module 5 Benchmark: 4 Classifiers × Imbalance Regimes & No-Synthetic Ablation (Valid PR-AUC)",
        fontsize=14.2, fontweight="bold", color=C_DARK, y=0.98,
    )
    fig.text(
        0.5, 0.925,
        "XGBoost & LightGBM dominate linear LR (+0.25 PR-AUC) • SMOTENC slightly hurts all 4 models • ~94–96% of PR-AUC comes from real PaySim features",
        ha="center", fontsize=10.0, color=C_SLATE,
    )

    # Panel A: Grouped bar chart across 4 model families x 4 key regimes (on C_no_balance_clean)
    b_c = bench[bench["feature_set"] == "C_no_balance_clean"].set_index("exp_id")["pr_auc"].to_dict()
    fams = ["LogisticRegression", "RandomForest", "LightGBM", "XGBoost"]
    fam_labels = ["Logistic\nRegression", "Random\nForest", "LightGBM", "XGBoost"]
    regimes = [
        ("under_10to1 (61.8k)", ["LR_under10_C15", "RF_under10_C15", "LGBM_under10_C15", "XGB_under10_C15"], C_BLUE),
        ("under + SMOTENC", ["LR_smotenc_C15", "RF_smotenc_C15", "LGBM_smotenc_C15", "XGB_smotenc_C15"], C_AMBER),
        ("train_full (unweighted)", ["LR_full_unweighted_C15", "RF_full_unweighted_C15", "LGBM_full_unweighted_C15", "XGB_full_unweighted_C15"], "#0EA5E9"),
        ("train_full (weighted / spw)", ["LR_full_balanced_C15", "RF_full_balanced_C15", "LGBM_full_spw_full_C15", "XGB_full_spw10_C15"], C_RED),
        ("Optuna Tuned (Best)", [
            summary["tuned_candidates_valid"]["LogisticRegression_Tuned"]["pr_auc"],
            summary["tuned_candidates_valid"]["RandomForest_Tuned"]["pr_auc"],
            summary["tuned_candidates_valid"]["LightGBM_Tuned_under10"]["pr_auc"],
            summary["tuned_candidates_valid"]["XGBoost_Tuned_under10"]["pr_auc"],
        ], C_GREEN),
    ]

    x = np.arange(len(fams))
    w = 0.155
    offsets = np.linspace(-2 * w, 2 * w, len(regimes))

    for (label, vals_or_keys, col), off in zip(regimes, offsets):
        vals = [v if isinstance(v, float) else b_c[v] for v in vals_or_keys]
        bars = ax1.bar(x + off, vals, width=w * 0.92, color=col, alpha=0.90, label=label, edgecolor="white")
        for idx_b, (bar, v) in enumerate(zip(bars, vals)):
            if label == "Optuna Tuned (Best)" or (idx_b == 2 and label.startswith("train_full (weighted")):
                ax1.text(
                    bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=8.1, fontweight="bold",
                    color="#065F46" if col == C_GREEN else C_RED,
                )

    ax1.annotate(
        "LGBM full spw=1078 collapses (0.034)!\nRescued to 0.603 via max_delta_step",
        xy=(2 + offsets[3], 0.055), xytext=(0.02, 0.50),
        fontsize=8.2, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FEF2F2", edgecolor="#FCA5A5"),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.3, connectionstyle="arc3,rad=0.12"),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(fam_labels, fontsize=9.8, fontweight="bold")
    ax1.set_ylim(0, 0.78)
    ax1.set_ylabel("Validation PR-AUC (C_no_balance_clean, 15 features)")
    ax1.set_title("A. 4 Model Families × Imbalance Strategies (Untouched Valid)", pad=10)
    ax1.grid(axis="y", alpha=0.3, linestyle="--")
    ax1.legend(loc="upper left", fontsize=8.1, frameon=True, facecolor="white", ncol=2)

    # Panel B: No-Synthetic Ablation (BASE-9 vs C-15) across untuned + Tuned Champion (Valid & Test)
    ab = summary["ablation_champion"]
    b_map = bench.set_index("exp_id")["pr_auc"].to_dict()
    cats = [
        "LR Full\n(Valid)",
        "RF Full\n(Valid)",
        "XGB Full\n(Valid)",
        "Champion XGB\nTuned (Valid)",
        "Champion XGB\nTuned (TEST)",
    ]
    base_vals = [
        b_map["LR_full_balanced_BASE9"],
        b_map["RF_full_unweighted_BASE9"],
        b_map["XGB_full_unweighted_BASE9"],
        ab["valid_base9_pr_auc"],
        ab["test_base9_pr_auc"],
    ]
    full_vals = [
        b_map["LR_full_balanced_C15"],
        b_map["RF_full_unweighted_C15"],
        b_map["XGB_full_unweighted_C15"],
        ab["valid_c15_pr_auc"],
        ab["test_c15_pr_auc"],
    ]

    y2 = np.arange(len(cats))
    h = 0.34
    b1 = ax2.barh(y2 + h / 2, base_vals, height=h, color=C_BLUE, alpha=0.88, label="BASE_only_clean (9 Real PaySim)")
    b2 = ax2.barh(y2 - h / 2, full_vals, height=h, color=C_PURPLE, alpha=0.88, label="C_no_balance_clean (9 Real + 6 Synth)")

    for bar, v in zip(b1, base_vals):
        ax2.text(v + 0.012, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.8, color=C_BLUE, fontweight="bold")
    for bar, v, bv in zip(b2, full_vals, base_vals):
        diff = v - bv
        ax2.text(v + 0.012, bar.get_y() + bar.get_height() / 2, f"{v:.3f} (+{diff:.3f})", va="center", fontsize=8.8, color=C_PURPLE, fontweight="bold")

    ax2.set_yticks(y2)
    ax2.set_yticklabels(cats, fontsize=9.3, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 0.96)
    ax2.set_xlabel("PR-AUC")
    ax2.set_title("B. Honest No-Synthetic Ablation (BASE-9 vs C-15)", pad=10)
    ax2.grid(axis="x", alpha=0.3, linestyle="--")
    ax2.legend(loc="upper right", fontsize=8.3, frameon=True, facecolor="white")

    plt.tight_layout(rect=[0, 0.02, 1, 0.89])
    plt.savefig(FIG_DIR / "m5_01_benchmark_and_ablation.png", dpi=190, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# CHART 2: PR Curves (Valid + Frozen Test) & 5-Fold OOF Calibration Diagram
# ---------------------------------------------------------------------------
def make_chart_02(summary: dict) -> None:
    print("Generating m5_02_pr_roc_and_calibration.png ...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 6.2))
    fig.suptitle(
        "Discrimination (Precision-Recall Curves) & 5-Fold OOF Probability Calibration",
        fontsize=14.2, fontweight="bold", color=C_DARK, y=0.98,
    )
    fig.text(
        0.5, 0.925,
        "Champion XGBoost generalizes even stronger out-of-time on Test (0.7215 PR-AUC) • Platt Sigmoid cuts Brier 64.5% & ECE 21× with zero PR-AUC loss",
        ha="center", fontsize=10.0, color=C_SLATE,
    )

    # Panel A: PR Curves
    curves = summary["curves"]
    plot_specs = [
        ("Champion_Test_C15", "Champion XGBoost — TEST C-15", C_GREEN, "-", 2.8),
        ("Champion_Test_BASE9", "Champion XGBoost — TEST BASE-9", "#10B981", "--", 2.0),
        ("XGBoost_Tuned_under10", "Champion XGBoost — Valid C-15", C_BLUE, "-", 2.4),
        ("LightGBM_Tuned_under10", "LightGBM Tuned — Valid C-15", C_PURPLE, "-.", 1.9),
        ("RandomForest_Tuned", "Random Forest Tuned — Valid C-15", C_AMBER, ":", 2.0),
        ("LogisticRegression_Tuned", "Logistic Regression — Valid C-15", C_RED, ":", 1.9),
    ]
    for key, label, col, ls, lw in plot_specs:
        c = curves[key]
        ap = c.get("pr_auc", c.get("valid_pr_auc"))
        ax1.plot(c["pr_recall"], c["pr_precision"], color=col, linestyle=ls, lw=lw, label=f"{label} (AP={ap:.3f})")

    ax1.axhline(0.00605, color="#94A3B8", linestyle="--", lw=1.0, label="No-skill Valid baseline (0.61%)")
    ax1.set_xlim(0, 1.0)
    ax1.set_ylim(0, 1.03)
    ax1.set_xlabel("Recall (Fraction of Fraud Cases Caught)")
    ax1.set_ylabel("Precision (Fraction of Alerts That Are True Fraud)")
    ax1.set_title("A. Precision-Recall Curves (Valid Models + Frozen Test)", pad=10)
    ax1.grid(alpha=0.3, linestyle="--")
    ax1.legend(loc="lower left", fontsize=8.3, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # Panel B: Reliability Diagram (5-Fold OOF on Validation)
    cal = summary["calibration"]["valid_oof_comparison"]
    ax2.plot([0, 1], [0, 1], color="#64748B", linestyle="--", lw=1.4, label="Perfect Calibration (y = x)")

    cal_specs = [
        ("Raw", "Raw under10 (ECE=0.0307, Brier=0.00972)", C_RED, "o", "--"),
        ("Prior_Odds_Bayes", "Prior-Odds Bayes (ECE=0.0020, Brier=0.00386)", C_AMBER, "s", "-."),
        ("Platt_Sigmoid_OOF", "Platt Sigmoid OOF [SELECTED] (ECE=0.0015, Brier=0.00345)", C_GREEN, "D", "-"),
        ("Isotonic_OOF", "Isotonic OOF (ECE=0.0003, Brier=0.00331)", C_BLUE, "^", ":"),
    ]
    for key, lbl, col, mk, ls in cal_specs:
        rel = cal[key]["reliability"]
        ax2.plot(rel["mean_pred"], rel["frac_pos"], color=col, marker=mk, markersize=6.5, linestyle=ls, lw=2.2, label=lbl)

    ax2.text(
        0.02, 0.97,
        "Platt Sigmoid (2 params) vs Raw:\n"
        "• Raw under10 over-predicts 6× (3.67% vs 0.61%)\n"
        "• Platt hits true prior (0.604% vs 0.605%) & stays smooth for Mod 6 API",
        transform=ax2.transAxes, ha="left", va="top", fontsize=8.2, color="#065F46",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#ECFDF5", edgecolor="#6EE7B7", lw=1.1),
    )

    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(-0.02, 1.24)
    ax2.set_xlabel("Mean Predicted Fraud Probability (Bin Average)")
    ax2.set_ylabel("Observed Fraud Fraction (Actual Rate)")
    ax2.set_title("B. Calibration Reliability Diagram (5-Fold OOF on Valid)", pad=10)
    ax2.grid(alpha=0.3, linestyle="--")
    ax2.legend(loc="lower right", fontsize=8.1, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    plt.tight_layout(rect=[0, 0.02, 1, 0.89])
    plt.savefig(FIG_DIR / "m5_02_pr_roc_and_calibration.png", dpi=190, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# CHART 3: Binary Cost Sensitivity (alpha=2/5/10%) + 3-Tier Test Breakdown
# ---------------------------------------------------------------------------
def make_chart_03(summary: dict) -> None:
    print("Generating m5_03_cost_curve_and_sensitivity.png ...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.8), gridspec_kw={"width_ratios": [1.08, 1.0]})
    fig.suptitle(
        "Business Cost Threshold Optimization (Valid Sensitivity) & Frozen 3-Tier Policy Impact (Test)",
        fontsize=14.2, fontweight="bold", color=C_DARK, y=0.98,
    )
    fig.text(
        0.5, 0.925,
        "Optimal binary cutoff T*=0.30 minimizes dollar loss inside EDA's 1.51% FPR guardrail • Adding Manual Review cuts total cost another 3×",
        ha="center", fontsize=10.0, color=C_SLATE,
    )

    # Panel A: Binary Cost Curve across alpha = 2%, 5%, 10%
    sw = pd.DataFrame(summary["binary_sweep_valid"])
    t_vals = sw["threshold"].to_numpy()
    guarded_mask = sw["within_151_guardrail"].to_numpy()
    t_guard_min = float(t_vals[guarded_mask].min())

    # Shade feasible EDA guardrail region
    ax1.axvspan(t_guard_min, 0.95, color="#ECFDF5", alpha=0.55, label=f"EDA Guardrail Feasible (FPR_val ≤ 1.51%, T ≥ {t_guard_min:.2f})")
    ax1.axvline(t_guard_min, color=C_GREEN, linestyle=":", lw=1.6)

    for a_pct, col, ls, lw in [(2, C_BLUE, "--", 1.9), (5, C_DARK, "-", 2.8), (10, C_RED, "-.", 1.9)]:
        c_m = sw[f"cost_alpha_{a_pct}"].to_numpy() / 1e6
        ax1.plot(t_vals, c_m, color=col, linestyle=ls, lw=lw, label=f"Total Cost (α = {a_pct}% false-block friction)")
        best_g = summary["binary_best_valid"][str(a_pct / 100.0)]["guarded"]
        ax1.scatter([best_g["threshold"]], [best_g["total_business_cost"] / 1e6], s=75, color=col, zorder=6, edgecolor="white", lw=1.2)

    # Highlight primary alpha=5% optimum + 3-tier cost benchmark line
    b5 = summary["binary_best_valid"]["0.05"]["guarded"]
    t3_va_cost = summary["tier3_valid"]["total_business_cost"] / 1e6
    ax1.axhline(t3_va_cost, color=C_PURPLE, linestyle="--", lw=1.8, label=f"3-Tier Policy Cost on Valid (\\${t3_va_cost:.1f}M!)")

    ax1.annotate(
        f"Binary Optimum (α=5%)\nT* = {b5['threshold']:.2f} | Cost = \\${b5['total_business_cost']/1e6:.1f}M\n(VDR={b5['vdr_pct']:.1f}%, FPR={b5['fpr_value_pct']:.2f}%)",
        xy=(b5["threshold"], b5["total_business_cost"] / 1e6),
        xytext=(0.45, 520),
        fontsize=8.6, fontweight="bold", color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#94A3B8", lw=1.1),
        arrowprops=dict(arrowstyle="->", color=C_DARK, lw=1.5),
    )

    ax1.set_xlim(0.0, 0.95)
    ax1.set_ylim(0, 1450)
    ax1.set_xlabel("Candidate Probability Threshold (Calibrated p)")
    ax1.set_ylabel("Total Validation Business Cost (\\$ Millions)")
    ax1.set_title("A. Binary Cost Sensitivity (α ∈ {2%, 5%, 10%}) on Validation", pad=10)
    ax1.grid(alpha=0.3, linestyle="--")
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # Panel B: Frozen 3-Tier Policy Breakdown on Held-Out Test (Volume vs Fraud Value)
    t3 = summary["test_tier3_frozen"]
    tiers = t3["tiers"]
    tot_n = tiers["approve"]["count"] + tiers["manual_review"]["count"] + tiers["auto_block"]["count"]
    tot_fv = tiers["approve"]["fraud_value"] + tiers["manual_review"]["fraud_value"] + tiers["auto_block"]["fraud_value"]

    vol_pcts = [
        100.0 * tiers["approve"]["count"] / tot_n,
        100.0 * tiers["manual_review"]["count"] / tot_n,
        100.0 * tiers["auto_block"]["count"] / tot_n,
    ]
    fv_pcts = [
        100.0 * tiers["approve"]["fraud_value"] / tot_fv,
        100.0 * tiers["manual_review"]["fraud_value"] / tot_fv,
        100.0 * tiers["auto_block"]["fraud_value"] / tot_fv,
    ]

    bar_labels = ["Share of ALL\nTransactions\n(89,688 rows)", "Share of ALL\nFraud Dollars\n(\\$2.26B total)"]
    y_pos = np.array([0, 1])
    tier_colors = [C_GREEN, C_AMBER, C_RED]
    tier_names = [
        f"APPROVE (p < {t3['t_review']:.3f})",
        f"MANUAL REVIEW ({t3['t_review']:.3f} ≤ p < {t3['t_block']:.2f})",
        f"AUTO-BLOCK (p ≥ {t3['t_block']:.2f})",
    ]

    lefts = np.zeros(2)
    for k in range(3):
        vals = np.array([vol_pcts[k], fv_pcts[k]])
        ax2.barh(y_pos, vals, left=lefts, height=0.44, color=tier_colors[k], alpha=0.90, edgecolor="white", label=tier_names[k])
        for row_i, v in enumerate(vals):
            if v >= 6.0:
                ax2.text(lefts[row_i] + v / 2, y_pos[row_i], f"{v:.1f}%", ha="center", va="center",
                         fontsize=10.2, fontweight="bold", color="white")
        lefts += vals

    # Explicit crisp summary cards below stacked bars (plenty of vertical spacing, zero overlap!)
    card_txt = (
        f"HELD-OUT TEST RESULTS (Frozen Thresholds from Valid — Zero Re-Tuning):\n"
        f"• AUTO-BLOCK:  {tiers['auto_block']['count']:,} txs ({tiers['auto_block']['per_step']:.1f}/step) | "
        f"{tiers['auto_block']['precision_pct']:.1f}% prec | Stops \\${tiers['auto_block']['fraud_value']/1e6:,.1f}M (90.9% fraud \\$)\n"
        f"• MANUAL REVIEW: {tiers['manual_review']['count']:,} txs ({tiers['manual_review']['per_step']:.1f}/step, ≤50 cap) | "
        f"Catches {tiers['manual_review']['fraud']:,} more frauds (\\${tiers['manual_review']['fraud_value']/1e6:,.1f}M)\n"
        f"• AUTO-APPROVE: {tiers['approve']['count']:,} txs (95.5% frictionless!) | Only \\${tiers['approve']['fraud_value']/1e6:,.1f}M (1.6%) missed\n"
        f"• EFFECTIVE VDR = {t3['effective_vdr_pct']:.2f}%  |  NET SAVED = \\${t3['net_loss_avoided']/1e9:.2f}B  |  COST CUT = −{t3['cost_reduction_vs_do_nothing_pct']:.1f}%"
    )
    ax2.text(
        0.5, -0.22, card_txt, transform=ax2.transAxes, ha="center", va="top", fontsize=8.2, color=C_DARK,
        linespacing=1.40,
        bbox=dict(boxstyle="round,pad=0.42", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.1),
    )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(bar_labels, fontsize=9.8, fontweight="bold")
    ax2.set_ylim(1.55, -0.85)
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Percentage (%)")
    ax2.set_title("B. Frozen 3-Tier Policy Split on Held-Out Test", pad=10)
    ax2.legend(loc="upper center", ncol=1, fontsize=8.4, frameon=True, facecolor="white", edgecolor="#E2E8F0")
    ax2.grid(axis="x", alpha=0.25, linestyle="--")

    plt.tight_layout(rect=[0, 0.16, 1, 0.89])
    plt.savefig(FIG_DIR / "m5_03_cost_curve_and_sensitivity.png", dpi=190, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# CHART 4: EDA Baselines vs Champion Policies + 3-Tier Action Matrix (Test)
# ---------------------------------------------------------------------------
def make_chart_04(summary: dict) -> None:
    print("Generating m5_04_policy_comparison_and_cm.png ...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.4), gridspec_kw={"width_ratios": [1.22, 1.0]})
    fig.suptitle(
        "Head-to-Head Business Impact vs. EDA Baselines & Held-Out Test Confusion Matrix",
        fontsize=14.2, fontweight="bold", color=C_DARK, y=0.98,
    )
    fig.text(
        0.5, 0.925,
        "Champion 3-Tier policy slashes total dollar loss by 94.9% (Valid) and 96.6% (Test) — crushing every rule-based baseline from EDA [Q4]",
        ha="center", fontsize=10.0, color=C_SLATE,
    )

    # Panel A: Total Business Cost comparison across EDA baselines + Champion Binary + Champion 3-Tier
    eda_v = summary["eda_baselines_valid"]
    eda_t = summary["eda_baselines_test"]
    amt_key = [k for k in eda_v if k.startswith("Amount-Only")][0]

    pol_labels = [
        "Do Nothing\n(Approve All)",
        "EDA Rule\n(TRANSFER > 200k)",
        "EDA Amount-Only\n(1.51% FPR Rule)",
        "Champion Binary\n(Frozen T*=0.30)",
        "Champion 3-Tier\n(Frozen 0.01/0.34)",
    ]
    valid_costs = [
        eda_v["Do Nothing (Approve All)"]["total_business_cost"] / 1e6,
        eda_v["Documented Rule (TRANSFER > 200k)"]["total_business_cost"] / 1e6,
        eda_v[amt_key]["total_business_cost"] / 1e6,
        summary["binary_best_valid"]["0.05"]["guarded"]["total_business_cost"] / 1e6,
        summary["tier3_valid"]["total_business_cost"] / 1e6,
    ]
    test_costs = [
        eda_t["Do Nothing (Approve All)"]["total_business_cost"] / 1e6,
        eda_t["Documented Rule (TRANSFER > 200k)"]["total_business_cost"] / 1e6,
        eda_t[amt_key]["total_business_cost"] / 1e6,
        summary["test_binary_frozen"]["total_business_cost"] / 1e6,
        summary["test_tier3_frozen"]["total_business_cost"] / 1e6,
    ]

    y = np.arange(len(pol_labels))
    h = 0.35
    b1 = ax1.barh(y - h / 2, valid_costs, height=h, color=C_BLUE, alpha=0.86, label="Validation Cost (\\$M, 120 steps)")
    b2 = ax1.barh(y + h / 2, test_costs, height=h, color=C_AMBER, alpha=0.90, label="Held-Out Test Cost (\\$M, 119 steps)")

    for bar, v in zip(b1, valid_costs):
        ax1.text(v + 30, bar.get_y() + bar.get_height() / 2, f"\\${v:,.0f}M", va="center", fontsize=8.8, color=C_BLUE, fontweight="bold")
    for bar, v in zip(b2, test_costs):
        ax1.text(v + 30, bar.get_y() + bar.get_height() / 2, f"\\${v:,.0f}M", va="center", fontsize=8.8, color="#B45309", fontweight="bold")

    ax1.set_yticks(y)
    ax1.set_yticklabels(pol_labels, fontsize=9.4, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0, 2700)
    ax1.set_xlabel("Total Business Cost = Missed Fraud + False-Block & Review Cost (\\$ Millions, LOWER IS BETTER)")
    ax1.set_title("A. Total Business Cost: EDA Baselines vs. Champion Model", pad=10)
    ax1.grid(axis="x", alpha=0.3, linestyle="--")
    ax1.legend(loc="lower right", fontsize=8.6, frameon=True, facecolor="white")

    # Panel B: Held-Out Test 3-Tier Decision Matrix (3 Actions x 2 Actual Labels)
    t3 = summary["test_tier3_frozen"]["tiers"]
    mat = np.array([
        [t3["approve"]["legit"], t3["approve"]["fraud"]],
        [t3["manual_review"]["legit"], t3["manual_review"]["fraud"]],
        [t3["auto_block"]["legit"], t3["auto_block"]["fraud"]],
    ], dtype=float)
    col_pct = mat / mat.sum(axis=0, keepdims=True) * 100.0

    im = ax2.imshow(col_pct, cmap="YlGnBu", vmin=0, vmax=105, aspect="auto")
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Actual LEGITIMATE\n(88,360 rows)", "Actual FRAUD\n(1,328 rows)"], fontsize=9.8, fontweight="bold")
    ax2.set_yticks([0, 1, 2])
    ax2.set_yticklabels([
        "APPROVE\n(p < 0.010)",
        "MANUAL REVIEW\n(0.010–0.340)",
        "AUTO-BLOCK\n(p ≥ 0.340)",
    ], fontsize=9.6, fontweight="bold")
    ax2.set_title("B. Held-Out Test 3-Tier Action Matrix (Count & % of Class)", pad=10)
    ax2.spines["top"].set_visible(True)
    ax2.spines["right"].set_visible(True)

    cell_notes = [
        ["True Negatives\n(Frictionless)", "Missed Fraud (FN)\nOnly \\$35.2M (1.6% \\$)"],
        ["Light Review\n(26.0 total/step)", "Analyst Catches\n\\$171.0M (7.6% \\$)"],
        ["False Auto-Blocks\n(FPR_val=2.52%*)", "Stopped Immediately\n\\$2,056M (90.9% \\$)"],
    ]
    for i in range(3):
        for j in range(2):
            v = int(mat[i, j])
            pct = col_pct[i, j]
            tc = "white" if pct > 55 else C_DARK
            ax2.text(j, i, f"{v:,}  ({pct:.1f}%)\n{cell_notes[i][j]}",
                     ha="center", va="center", fontsize=9.2, fontweight="bold", color=tc, linespacing=1.35)

    ax2.text(
        0.5, -0.18,
        "*Monitoring Finding for Module 7: Auto-Block FPR_val drifted from 1.21% (Valid) → 2.52% (Test)\n"
        "due to tail-of-month volume drop — motivates Module 7 rolling FPR drift trigger!",
        transform=ax2.transAxes, ha="center", va="top", fontsize=8.5, color="#92400E",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#FFFBEB", edgecolor="#FCD34D", lw=1.1),
    )

    plt.tight_layout(rect=[0, 0.06, 1, 0.89])
    plt.savefig(FIG_DIR / "m5_04_policy_comparison_and_cm.png", dpi=190, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# CHART 5: SHAP Global Feature Importance + Directional Beeswarm
# ---------------------------------------------------------------------------
def make_chart_05(summary: dict, shap_npz: dict) -> None:
    print("Generating m5_05_shap_explainability.png ...")
    sv = shap_npz["shap_values"]
    Xv = shap_npz["X_values"]
    fnames = [str(f) for f in shap_npz["feature_names"]]

    shap_df = pd.DataFrame(summary["shap_top_features"])
    top12 = shap_df.head(12)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.4), gridspec_kw={"width_ratios": [1.0, 1.15]})
    fig.suptitle(
        "Champion Model Explainability (SHAP TreeExplainer on Held-Out Test Sample)",
        fontsize=14.2, fontweight="bold", color=C_DARK, y=0.98,
    )
    fig.text(
        0.5, 0.925,
        "Top 8 drivers are 100% REAL PaySim features (type, destination history, hour, amount) — synthetic risk flags act only as a secondary tie-breaker (#9)",
        ha="center", fontsize=10.0, color=C_SLATE,
    )

    # Panel A: Global Mean |SHAP| bar chart colored by Real PaySim vs Synthetic
    y = np.arange(len(top12))
    bar_cols = [C_BLUE if g == "Real PaySim" else C_PURPLE for g in top12["group"]]
    bars = ax1.barh(y, top12["mean_abs_shap"], height=0.62, color=bar_cols, alpha=0.90, edgecolor="white")
    for bar, v in zip(bars, top12["mean_abs_shap"]):
        ax1.text(v + 0.012, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.9, fontweight="bold", color=C_DARK)

    # Custom legend patches
    p_real = patches.Patch(color=C_BLUE, label="Real PaySim Features (Top 8!)")
    p_syn = patches.Patch(color=C_PURPLE, label="Synthetic Telemetry Features")
    ax1.legend(handles=[p_real, p_syn], loc="lower right", fontsize=8.8, frameon=True, facecolor="white")

    ax1.set_yticks(y)
    ax1.set_yticklabels(top12["feature"], fontsize=9.5, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0, top12["mean_abs_shap"].max() * 1.18)
    ax1.set_xlabel("Mean |SHAP Value| (Impact on Log-Odds of Fraud)")
    ax1.set_title("A. Global Feature Importance (Top 12 Features)", pad=10)
    ax1.grid(axis="x", alpha=0.3, linestyle="--")

    # Panel B: Clean Directional Beeswarm (Top 10 features, subsampled to 1,500 pts for crisp dots)
    rng = np.random.default_rng(42)
    sub_idx = rng.choice(len(sv), size=min(1500, len(sv)), replace=False)
    top10_names = top12["feature"].head(10).tolist()
    name_to_i = {n: i for i, n in enumerate(fnames)}

    cmap = plt.get_cmap("coolwarm")
    for row_i, fname in enumerate(top10_names):
        fi = name_to_i[fname]
        s_col = sv[sub_idx, fi]
        x_col = Xv[sub_idx, fi]
        # Rank-normalize feature value to [0, 1] for color mapping (handles heavy tails cleanly)
        lo, hi = np.percentile(x_col, [2, 98])
        c_norm = np.clip((x_col - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
        jitter = rng.uniform(-0.24, 0.24, size=len(s_col))
        ax2.scatter(s_col, np.full_like(s_col, row_i) + jitter, c=c_norm, cmap=cmap, s=9, alpha=0.55, edgecolors="none", rasterized=True)

    ax2.axvline(0.0, color=C_DARK, lw=1.1, linestyle="--")
    ax2.set_yticks(np.arange(len(top10_names)))
    ax2.set_yticklabels(top10_names, fontsize=9.5, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlabel("SHAP Value (← Pushes Toward Legit  |  Pushes Toward Fraud →)")
    ax2.set_title("B. Directional Impact (Blue = Low Value, Red = High Value)", pad=10)
    ax2.grid(axis="x", alpha=0.3, linestyle="--")

    # Compact colorbar on right
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax2, fraction=0.035, pad=0.02)
    cbar.set_ticks([0.05, 0.95])
    cbar.set_ticklabels(["Low", "High"])
    cbar.set_label("Feature Value", fontsize=9.0)

    plt.tight_layout(rect=[0, 0.02, 1, 0.89])
    plt.savefig(FIG_DIR / "m5_05_shap_explainability.png", dpi=190, bbox_inches="tight")
    plt.close()


def main() -> None:
    bench, summary, shap_npz = load_artifacts()
    make_chart_01(bench, summary)
    make_chart_02(summary)
    make_chart_03(summary)
    make_chart_04(summary)
    make_chart_05(summary, shap_npz)
    print(f"All 5 Module 5 charts saved to {FIG_DIR}")


if __name__ == "__main__":
    main()
