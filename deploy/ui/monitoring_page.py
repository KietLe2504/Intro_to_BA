"""Streamlit screen for Module 7: drift, rolling performance, retraining triggers."""
import sys
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from monitoring import core, evidently_report, scenarios
from ui import theme
from ui.theme import panel

GREEN, AMBER, RED, BLUE, GREY = theme.GREEN, theme.AMBER, theme.RED, theme.BLUE, theme.GREY
EMO = {0: "🟢", 1: "🟡", 2: "🔴"}
TRG, POL = core.TRG, core.POL
REAL_OK = (core.DATA / "valid_sample.parquet").exists() and (core.DATA / "test_sample.parquet").exists()


@st.cache_data(show_spinner=False)
def _synthetic(seed, per_step, n_steps):
    return core.load_synthetic(seed=int(seed), per_step=int(per_step), ref_steps=8, total_steps=8 + int(n_steps))

@st.cache_data(show_spinner=False)
def _real():
    return core.load("valid"), core.load("test")

def load_data(is_real, seed, per_step, n_steps):
    return _real() if is_real else _synthetic(seed, per_step, n_steps)


def config_controls(is_real, seed, per_step, n_steps) -> dict:
    """Monitoring part of the global ⚙️ Config panel (rendered by streamlit_app inside the sidebar expander).
    Returns the settings dict that render() consumes."""
    ss = st.session_state
    ref, cur0 = load_data(is_real, seed, per_step, n_steps)
    steps = sorted(cur0.step.unique()); smin, smax = int(steps[0]), int(steps[-1])
    tag = f"{'real' if is_real else 'syn'}_{smin}_{smax}"
    st.markdown("**Monitoring**")
    scen = st.selectbox("Inject drift (demo)", list(scenarios.SCENARIOS), key="mon_scen",
                        help="Modifies the production stream from the chosen step on, then re-scores it with the real model.")
    start = st.slider("Drift starts at step", smin, smax, min(smin + (smax - smin) * 2 // 3, smax), key=f"mon_start_{tag}",
                      disabled=scenarios.SCENARIOS[scen] is None)
    window = st.slider("Window size (steps)", 1, 36, 24 if is_real else 4, key=f"mon_win_{'real' if is_real else 'syn'}",
                       help="Real data: 24 steps = 1 day")
    delay = st.slider("Label delay (steps)", 0, 6, 1, key="mon_delay",
                      help="Fraud is only confirmed after this many steps (chargebacks, investigations)")
    now = st.slider("Replay stream up to step", smin, smax, smax, key=f"mon_now_{tag}")
    ss.setdefault("mon_tblk", float(POL["t_block"]))
    tb = st.number_input("T_block (what-if)", 0.05, 0.99, step=0.01, key="mon_tblk",
                         help=f"Deployed value: {POL['t_block']} (model_config.json)")
    tr = st.number_input("T_review (what-if)", 0.001, 0.5, float(POL["t_review"]), 0.001, format="%.3f", key="mon_trev",
                         help=f"Deployed value: {POL['t_review']} (model_config.json)")
    source_key = ('paysim',) if is_real else ('synthetic', seed, per_step, n_steps)
    return dict(is_real=is_real, ref=ref, cur0=cur0, scen=scen, start=start, window=window, delay=delay, now=now, tb=tb, tr=tr,
                report_key=(source_key, scen, start, now))


ICONS = {"Drifted features": "🧬", "Score PSI": "📊", "Effective VDR": "🛡️", "Auto-block FPR (value)": "⚖️",
         "Calibration (pred / actual)": "🎚️", "Awaiting labels": "⏳"}

def kpi(label, value, sub, color):
    theme.kpi_card(label, value, sub, color, ICONS.get(label, "•"))

def chart(c, h=260):
    theme.chart(c, h)

def rule(y, color=RED, dash=(6, 4)):
    return alt.Chart(pd.DataFrame({"y": [y]})).mark_rule(color=color, strokeDash=list(dash), strokeWidth=2).encode(y="y:Q")

def col(ev, name):
    return ev[name] if name in ev else pd.Series(np.nan, index=ev.index)

def pct(x, d=1):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.{d}f}%"


def render(cfg: dict):
    ss = st.session_state
    real, ref, cur0 = cfg["is_real"], cfg["ref"], cfg["cur0"]
    scen, start, window, delay, now, tb, tr = (cfg[k] for k in ("scen", "start", "window", "delay", "now", "tb", "tr"))
    theme.page_header("Monitoring", "Is the deployed model still behaving like the one we validated?",
                      [("PaySim test split" if real else "Synthetic stream", "info"),
                       (f"Drift: {scen.split(' (')[0]}" if scenarios.SCENARIOS[scen] else "No drift injected", "grey"),
                       (f"Window {window} steps · label delay {delay}", "grey"), ("Settings: ⚙️ Config (sidebar)", "grey")])
    if real:
        st.info(f"Full PaySim validation (reference) and test (replay) splits: {len(ref):,} and {len(cur0):,} rows. "
                f"Transaction volume per step is very uneven in PaySim, so use ~24-step windows (1 day); windows under {TRG['min_rows_per_window']} rows are skipped (⚪).", icon="ℹ️")

    cur = scenarios.apply(cur0, scen, start)
    ev = core.evaluate(ref, cur, window, delay, now, t_block=tb, t_review=tr)
    base = core.baseline(ref, tb, tr)
    if ev.empty:
        st.info("No complete window yet. Raise 'Replay stream up to step' or reduce the window size in ⚙️ Config.")
        return
    use = ev[~ev.thin.fillna(False)]
    if use.empty:
        st.info("All windows are too thin to analyse. Increase the window size in ⚙️ Config.")
        return

    # ------------------------------------------------------------ status banner
    cs = core.current_status(ev)
    theme.banner(cs["worst"], ["All clear", "Warning", "Action required"][cs["worst"]], f"window {cs['label']} · {cs['action']}")

    lab = use[use.labeled.fillna(False)]
    last, lastl = use.iloc[-1], (lab.iloc[-1] if len(lab) else None)
    k = st.columns(5)
    with k[0]:
        s = last.drift_share; kpi("Drifted features", pct(s, 0), f"window {last.label} · warn ≥{TRG['drift_share_warn']:.0%}", RED if s >= TRG["drift_share_act"] else AMBER if s >= TRG["drift_share_warn"] else GREEN)
    with k[1]:
        s = last.score_psi; kpi("Score PSI", f"{s:.3f}", f"drift ≥ {TRG['psi_drift']}", RED if s >= TRG["psi_drift"] else AMBER if s >= TRG["psi_warn"] else GREEN)
    if lastl is not None:
        with k[2]:
            d = (base["eff_vdr"] - lastl.eff_vdr) * 100
            kpi("Effective VDR", pct(lastl.eff_vdr), f"baseline {pct(base['eff_vdr'])} · Δ {-d:+.1f} pts", RED if d >= TRG["vdr_drop_act_pts"] else AMBER if d >= TRG["vdr_drop_warn_pts"] else GREEN)
        with k[3]:
            f = lastl.fpr_value; kpi("Auto-block FPR (value)", pct(f, 2), f"guardrail {pct(TRG['fpr_guardrail'], 2)}", RED if f > TRG["fpr_guardrail"] else GREEN)
        with k[4]:
            r = lastl.calib_ratio; rb = r / base["calib_ratio"] if base["calib_ratio"] else np.nan
            ok = TRG["calibration_ratio_low"] <= rb <= TRG["calibration_ratio_high"] if not np.isnan(rb) else True
            kpi("Calibration (pred / actual)", f"{r:.2f}", f"baseline {base['calib_ratio']:.2f} · ok within ×{TRG['calibration_ratio_high']:.0f}", GREEN if ok else RED)
    else:
        for i in (2, 3, 4):
            with k[i]: kpi("Awaiting labels", "…", f"labels arrive {delay} step(s) after a window ends", GREY)
    st.write("")

    xs = alt.X("label:N", sort=list(ev.label), title="Window (steps)")
    leg = alt.Legend(orient="bottom", title=None)
    ok_ev = ev[~ev.thin.fillna(False)]

    # ------------------------------------------------------------ data drift
    st.subheader("Data drift")
    win_steps = core.make_windows(cur, window)[int(use.iloc[-1].window)]
    w_last = cur[cur.step.isin(win_steps)]
    dt = core.drift_table(ref, w_last).sort_values("psi", ascending=False)
    a, b = st.columns(2)
    with a:
        panel(f"Feature drift (PSI) · reference vs window {last.label}")
        dt["Level"] = dt.level.map({"ok": "Stable", "warn": "Moderate", "drift": "Drifted"})
        chart(alt.Chart(dt).mark_bar(cornerRadiusEnd=3).encode(
            y=alt.Y("feature:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False, labelLimit=170)), x=alt.X("psi:Q", title="PSI", scale=alt.Scale(type="symlog")),
            color=alt.Color("Level:N", scale=alt.Scale(domain=["Stable", "Moderate", "Drifted"], range=[GREEN, AMBER, RED]), legend=leg),
            tooltip=["feature", alt.Tooltip("psi:Q", format=".3f"), alt.Tooltip("ks_p:Q", format=".3g", title="KS p-value"), "kind"]), 430)
        st.caption("PSI < 0.10 stable · 0.10–0.25 moderate · ≥ 0.25 drifted. Five risk features and `n_risk_flags` are synthetic by design.")
    with b:
        panel(f"Risk-score distribution · reference vs window {last.label}")
        edges = np.linspace(0, 1, 26)
        hist = pd.concat([pd.DataFrame({"score": edges[:-1], "share": np.histogram(d.cal_prob, edges)[0] / max(len(d), 1), "Data": n})
                          for d, n in [(ref, "Reference"), (w_last, f"Window {last.label}")]])
        chart(alt.Chart(hist).mark_bar(opacity=.6, binSpacing=0).encode(
            x=alt.X("score:Q", title="calibrated fraud probability"), y=alt.Y("share:Q", title="share of transactions", scale=alt.Scale(type="sqrt"), stack=None),
            color=alt.Color("Data:N", scale=alt.Scale(range=[BLUE, RED]), legend=leg), tooltip=["Data", "score", alt.Tooltip("share:Q", format=".3%")]), 430)
    d1, d2 = st.columns(2)
    with d1:
        panel("Share of drifted features per window")
        chart(alt.Chart(ok_ev).mark_bar(color=BLUE).encode(x=xs, y=alt.Y("drift_share:Q", title="share", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
              tooltip=["label", alt.Tooltip("drift_share:Q", format=".0%"), "drifted"]) + rule(TRG["drift_share_warn"], AMBER) + rule(TRG["drift_share_act"]))
    with d2:
        panel("Score drift (PSI) per window")
        chart(alt.Chart(ok_ev).mark_line(point=True, strokeWidth=3, color=BLUE).encode(x=xs, y=alt.Y("score_psi:Q", title="PSI"),
              tooltip=["label", alt.Tooltip("score_psi:Q", format=".3f")]) + rule(TRG["psi_drift"]))

    # ------------------------------------------------------------ performance
    st.subheader("Model performance (rolling windows, needs labels)")
    lv = ok_ev[ok_ev.labeled.fillna(False)]
    if lv.empty:
        st.info("No window has labels yet. Increase the replay step or reduce the label delay.")
    else:
        p1, p2 = st.columns(2)
        with p1:
            panel("Effective value detection rate (VDR) per window")
            chart(alt.Chart(lv).mark_line(point=True, strokeWidth=3, color=GREEN).encode(x=xs, y=alt.Y("eff_vdr:Q", title="VDR", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                  tooltip=["label", alt.Tooltip("eff_vdr:Q", format=".1%"), "n_fraud"]) + rule(base["eff_vdr"], GREEN, (2, 2))
                  + rule(base["eff_vdr"] - TRG["vdr_drop_warn_pts"] / 100, AMBER) + rule(base["eff_vdr"] - TRG["vdr_drop_act_pts"] / 100))
            st.caption("Green dotted = baseline · amber = −5 pts (warn) · red = −10 pts (retrain).")
        with p2:
            panel("Auto-block false-positive rate by value")
            chart(alt.Chart(lv).mark_bar(color=BLUE).encode(x=xs, y=alt.Y("fpr_value:Q", title="FPR (value)", axis=alt.Axis(format=".1%")),
                  tooltip=["label", alt.Tooltip("fpr_value:Q", format=".2%")]) + rule(TRG["fpr_guardrail"]))
            st.caption(f"Red = {pct(TRG['fpr_guardrail'], 2)} guardrail from the EDA.")
        p3, p4 = st.columns(2)
        with p3:
            panel("Precision / recall of auto-block, PR-AUC")
            m = lv.melt("label", ["block_precision", "block_recall", "pr_auc"], var_name="metric", value_name="v").dropna()
            m["metric"] = m.metric.map({"block_precision": "Block precision", "block_recall": "Block recall", "pr_auc": "PR-AUC"})
            chart(alt.Chart(m).mark_line(point=True, strokeWidth=3).encode(x=xs, y=alt.Y("v:Q", title=None, scale=alt.Scale(domain=[0, 1])),
                  color=alt.Color("metric:N", scale=alt.Scale(range=[BLUE, AMBER, GREEN]), legend=leg), tooltip=["label", "metric", alt.Tooltip("v:Q", format=".2f")]))
        with p4:
            panel("Calibration: mean predicted vs actual fraud rate")
            m = lv.melt("label", ["mean_pred", "fraud_rate"], var_name="s", value_name="v")
            m["s"] = m.s.map({"mean_pred": "Predicted", "fraud_rate": "Actual"})
            chart(alt.Chart(m).mark_line(point=True, strokeWidth=3).encode(x=xs, y=alt.Y("v:Q", title="rate", axis=alt.Axis(format=".1%")),
                  color=alt.Color("s:N", scale=alt.Scale(domain=["Predicted", "Actual"], range=[BLUE, RED]), legend=leg), tooltip=["label", "s", alt.Tooltip("v:Q", format=".2%")]))
        p5, p6 = st.columns(2)
        with p5:
            panel("Review load per step (analyst workload)")
            chart(alt.Chart(lv).mark_bar(color=AMBER).encode(x=xs, y=alt.Y("review_per_step:Q", title="cases / step"),
                  tooltip=["label", alt.Tooltip("review_per_step:Q", format=".1f")]) + rule(TRG["review_cap_per_step"]))
        with p6:
            panel("Business cost per window ($M) vs doing nothing")
            m = lv.assign(**{"3-tier policy": lv.cost / 1e6, "Do nothing": lv.cost_do_nothing / 1e6}).melt("label", ["Do nothing", "3-tier policy"], var_name="Policy", value_name="v")
            chart(alt.Chart(m).mark_bar().encode(x=xs, xOffset="Policy:N", y=alt.Y("v:Q", title="$M"),
                  color=alt.Color("Policy:N", scale=alt.Scale(domain=["Do nothing", "3-tier policy"], range=[RED, GREEN]), legend=leg), tooltip=["label", "Policy", alt.Tooltip("v:Q", format=",.2f")]))

    # ------------------------------------------------------------ triggers
    st.subheader("Retraining & re-thresholding triggers")
    show = ev.copy()
    names = {"drift": "Data drift", "fpr": "FPR guardrail", "vdr": "Detection drop", "calibration": "Calibration", "review_load": "Review load"}
    tbl = pd.DataFrame({"Window": show.label, "Rows": show.n})
    for r_, n in names.items():
        tbl[n] = ["⚪" if t else EMO[int(v)] for t, v in zip(show.thin.fillna(False), show[f"s_{r_}"])]
    tbl["Recommended action"] = show.action
    st.dataframe(tbl, hide_index=True, width="stretch", column_config={"Recommended action": st.column_config.TextColumn(width="large")})
    with st.expander("Trigger rules (from triggers.json)"):
        st.markdown(f"""
| Signal | 🟡 Warn | 🔴 Act |
|---|---|---|
| **Data drift** (labels not needed) | drifted features ≥ {TRG['drift_share_warn']:.0%} or score PSI ≥ {TRG['psi_drift']} | drifted features ≥ {TRG['drift_share_act']:.0%} **and** score PSI ≥ {TRG['psi_drift']} → **retrain** |
| **FPR guardrail** (auto-block, by value) | > {TRG['fpr_guardrail']:.2%} in a window | {TRG['consecutive_windows']} windows in a row → **re-threshold T_block** |
| **Detection drop** (effective VDR vs baseline) | −{TRG['vdr_drop_warn_pts']} pts | −{TRG['vdr_drop_act_pts']} pts → **retrain** |
| **Calibration** (predicted ÷ actual rate vs baseline) | outside ×{TRG['calibration_ratio_low']}–×{TRG['calibration_ratio_high']} | {TRG['consecutive_windows']} windows in a row → **re-calibrate (Platt)** |
| **Review load** | > {TRG['review_cap_per_step']} cases/step | {TRG['consecutive_windows']} windows in a row → **raise T_review / add capacity** |

Windows with fewer than {TRG['min_rows_per_window']} rows are skipped (⚪). Windows whose labels have not arrived yet only use the drift signal.""")

    # ------------------------------------------------------------ re-threshold suggestion
    if len(lv):
        recent = cur[cur.step.isin(sum([core.make_windows(cur, window)[int(i)] for i in lv.tail(2).window], []))]
        sg = core.suggest_t_block(recent)
        st.markdown("**Re-threshold suggestion** (last 2 labelled windows, keeps auto-block FPR within the guardrail)")
        s1, s2, s3, s4 = st.columns([1, 1, 1, 1.4])
        s1.metric("Current T_block", f"{tb:.2f}"); s2.metric("Suggested T_block", f"{sg['t_block']:.2f}")
        s3.metric("Expected FPR", pct(sg["fpr_value"], 2), f"auto-block VDR {pct(sg['autoblock_vdr'])}", delta_color="off")
        s4.button("Apply suggestion to the charts above", disabled=abs(sg["t_block"] - tb) < 1e-9,
                  on_click=lambda v=sg["t_block"]: ss.__setitem__("mon_tblk", v))
        st.caption("Dashboard what-if only. To deploy, edit `policy.t_block` in `artifacts/model_config.json` after human sign-off.")

    # ------------------------------------------------------------ Evidently
    st.subheader("Evidently report")
    seen = cur[cur.step <= now]
    st.caption(f"Full reference-vs-production drift report on all {len(seen):,} replayed transactions (all features + risk score).")
    # The Space has a read-only app directory. Keep the download private to this session.
    if ss.get("ev_key") != cfg["report_key"]:
        ss.pop("ev_res", None)
    if st.button("Generate Evidently report"):
        with st.spinner("Running Evidently..."), TemporaryDirectory() as tmp:
            path = Path(tmp) / "drift_report.html"
            res = evidently_report.build(ref, seen, path)
            if res:
                res.pop("path", None)
                res["html"] = path.read_text(encoding="utf-8")
            ss["ev_res"] = res or {"error": "Evidently is not installed."}
            ss["ev_key"] = cfg["report_key"]
    res = ss.get("ev_res")
    if res and "error" in res:
        st.error(res["error"])
    elif res:
        html = res["html"]
        st.success(f"{res['drifted_columns']} columns drifted ({res['drift_share']:.0%}) · report ready to download")
        st.download_button("⬇ Download HTML report", html, file_name="drift_report.html", mime="text/html")
        if st.checkbox("Show report here"):
            import streamlit.components.v1 as components
            components.html(html, height=800, scrolling=True)
    st.caption(f"Last computed {datetime.now():%H:%M:%S}")