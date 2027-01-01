import html, json, os, re, sys, time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from app.synth import generate
from ui import theme
from ui.theme import AMBER, BLUE, GREEN, GREY, ORANGE, PURPLE, RED, TEAL, chart, kpi_card, panel, pill

st.set_page_config(page_title="FraudShield Console", page_icon="🛡️", layout="wide")
theme.inject()
st.logo(str(ROOT / "ui" / "assets" / "logo.svg"), size="large")

API_URL = os.environ.get("API_URL", "").rstrip("/")
ART = Path(os.environ.get("ARTIFACT_DIR", ROOT / "artifacts"))
DECISION_LOG = Path(os.environ.get("DECISION_LOG", ROOT / "logs" / "analyst_decisions.jsonl"))
CFG = json.loads((ART / "model_config.json").read_text(encoding="utf-8"))
POL, CA, MED = CFG["policy"], CFG["policy"]["cost_assumptions"], CFG["amount_median_by_type"]
T_REV, T_BLK, T_BIN = POL["t_review"], POL["t_block"], POL["t_binary_guarded"]
GUARD = CA["fpr_value_guardrail"]
FIELDS = ["type", "amount", "step", "hour_of_day", "nameDest", "dest_prior_tx_count", "account_age",
          "device_status", "failed_attempts", "addr_mismatch", "ip_billing_dist"]
ss = st.session_state


# ------------------------------------------------------------------ scoring
@st.cache_resource
def engine():
    from app.engine import get_engine
    return get_engine()

def _score(recs, explain):
    if API_URL:
        try:
            import httpx
            out = []
            for i in range(0, len(recs), 1000):
                r = httpx.post(f"{API_URL}/score_batch?explain={'true' if explain else 'false'}",
                               json={"transactions": recs[i:i + 1000]}, timeout=300)
                r.raise_for_status(); out += r.json()["results"]
            return out
        except Exception as e:       # API down / outdated / rejected a batch: keep the app usable
            st.warning(f"Scoring API call failed ({type(e).__name__}: {str(e)[:120]}). Scored in-process instead; "
                       "restart the API (uvicorn) to use it again.", icon="⚠️")
    return engine().score_many(recs, explain=explain, update_state=False)

def score_df(df: pd.DataFrame) -> pd.DataFrame:
    """Bulk scoring without SHAP; SHAP reasons only for MANUAL_REVIEW rows (the ones an analyst sees)."""
    recs = df[FIELDS].to_dict("records")
    out = _score(recs, False)
    df = df.copy()
    df["cal_prob"] = [o["cal_prob"] for o in out]
    df["action"] = [o["action"] for o in out]
    df["reasons"] = ""
    m = (df.action == "MANUAL_REVIEW").to_numpy()
    if m.any():
        ex = _score([r for r, k in zip(recs, m) if k], True)
        df.loc[m, "reasons"] = [", ".join(f"{r['feature']}({r['shap']:+.2f})" for r in o.get("top_reasons", [])) for o in ex]
    return df

REAL = ROOT / "data" / "test_sample.parquet"

@st.cache_data
def load_real() -> pd.DataFrame:
    """Held-out Test sample: decode ordinal codes back to raw categories so rows go through the real scoring path."""
    x = pd.read_parquet(REAL)
    out = pd.DataFrame({"orig_step": x.step.astype(int), "type": x["type"].astype(str), "amount": x.amount.astype(float),
                        "hour_of_day": x.hour_of_day.astype(int), "nameDest": "—",
                        "dest_prior_tx_count": x.dest_prior_tx_count.astype(int), "is_fraud": x.isFraud.astype(int)})
    for c, order in CFG["ordinal_order"].items():
        out[c] = [order[int(i)] for i in x[c + "_ord"]]
    ranks = {v: i for i, v in enumerate(sorted(out.orig_step.unique()))}
    out["step"] = out.orig_step.map(ranks)
    return out.reset_index(drop=True)


# ------------------------------------------------------------------ navigation (pages are defined below)
def _overview(): page_overview()
def _review(): page_review()
def _business(): page_business()
def _monitoring():
    from ui.monitoring_page import render
    render(mon)

pg = st.navigation([
    st.Page(_overview, title="Overview", icon=":material/dashboard:", default=True),
    st.Page(_review, title="Human review", icon=":material/fact_check:", url_path="review"),
    st.Page(_business, title="Business cost", icon=":material/payments:", url_path="cost"),
    st.Page(_monitoring, title="Monitoring", icon=":material/monitoring:", url_path="monitoring"),
])

# ------------------------------------------------------------------ sidebar: stream clock + simulation settings
sources = ["Synthetic stream"] + (["Real PaySim test split"] if REAL.exists() else [])
with st.sidebar.expander("⚙️ Config"):
    st.markdown("**Data**")
    source = st.radio("Data source", sources, help="Real = full Module 5 validation and test splits. Used by every screen.")
    is_real = source.startswith("Real")
    if is_real:
        n_steps = int(load_real().step.nunique())
        seed, per_step = 0, int(load_real().groupby("step").size().mean())
        st.caption(f"{len(load_real()):,} real transactions · {n_steps} steps (Test steps "
                   f"{int(load_real().orig_step.min())}–{int(load_real().orig_step.max())})")
    else:
        seed = st.number_input("Seed", 0, 9999, 7)
        per_step = st.slider("Transactions / step", 200, 2000, 500, 100)
        n_steps = st.slider("Steps in session", 6, 48, 24)
    st.markdown("**Cost model**")
    alpha = st.slider("α: false auto-block cost", 0.01, 0.15, 0.05, 0.01)
    cap = st.slider("Review cap / step", 5, 100, int(CA["review_max_per_step"]), 5)
    from ui.monitoring_page import config_controls
    mon = config_controls(is_real, seed, per_step, n_steps)
    reset = st.button("Reset simulation", width="stretch")
sig = (source, seed, per_step, n_steps)
if reset or ss.get("sig") != sig:
    with st.spinner("Scoring transactions..."):
        raw = load_real() if is_real else generate(per_step, 0, n_steps, seed=int(seed))
        df0 = score_df(raw)
    ss.update(sig=sig, df=df0, step=max(1, n_steps // 3), decisions={}, review_active=False, feedback=None, last_tick=0.0)
df = ss.df

st.sidebar.markdown("**Stream clock**")
st.sidebar.progress(ss.step / n_steps, text=f"Step {ss.step}/{n_steps} · 1 step = 1 simulated hour")
b1, b2 = st.sidebar.columns(2)
if b1.button("+1 step", disabled=ss.step >= n_steps, width="stretch"):
    ss.step += 1; st.rerun()
if b2.button("Run to end", disabled=ss.step >= n_steps, width="stretch"):
    ss.step = n_steps; st.rerun()
st.sidebar.caption("PaySim test split: true PaySim labels (risk signals are synthetic by design)." if is_real
                   else "Synthetic data: labels are simulated, numbers are illustrative.")


# ------------------------------------------------------------------ economics (vectorised)
def review_cap_mask(frame: pd.DataFrame, cap_: int) -> pd.Series:
    """True for MANUAL_REVIEW rows that fit in the per-step analyst capacity (highest risk x value first)."""
    r = frame[frame.action == "MANUAL_REVIEW"].assign(rank=lambda x: x.cal_prob * x.amount)
    r = r.sort_values(["step", "rank"], ascending=[True, False])
    mask = pd.Series(False, index=frame.index)
    mask.loc[r.index] = (r.groupby("step").cumcount() < cap_).to_numpy()
    return mask

def econ(frame: pd.DataFrame, dec: dict) -> pd.DataFrame:
    d = frame.copy()
    d["in_cap"] = review_cap_mask(d, cap)
    amt = d.amount.to_numpy(); fr = d.is_fraud.to_numpy() == 1; lg = ~fr
    act = d.action.to_numpy(); blk, apr, rev = act == "AUTO_BLOCK", act == "APPROVE", act == "MANUAL_REVIEW"
    dsr = pd.Series(d.index.map(dec), index=d.index)
    decd = dsr.notna().to_numpy(); dfr = (dsr == "fraud").to_numpy(); dap = (dsr == "approve").to_numpy()
    incap = d.in_cap.to_numpy(); und = rev & ~decd & incap          # undecided: simulated analyst (expected value)
    catch = CA["review_fraud_catch_rate"]
    d["caught"] = np.where(blk & fr, amt, 0) + np.where(rev & decd & fr & dfr, amt, 0) + np.where(und & fr, catch * amt, 0)
    d["caught_auto"] = np.where(blk & fr, amt, 0)
    d["c_missed"] = np.where(apr & fr, amt, 0) + np.where(rev & ~incap & fr, amt, 0)
    d["c_slip"] = np.where(rev & decd & fr & dap, amt, 0) + np.where(und & fr, (1 - catch) * amt, 0)
    d["c_ops"] = np.where(rev & (decd | und), CA["review_fixed_cost"] + np.where(lg, CA["review_legit_friction"] * amt, 0), 0)
    d["c_fblock"] = np.where(blk & lg, alpha * amt, 0) + np.where(rev & decd & lg & dfr, alpha * amt, 0)
    d["cost3"] = d.c_missed + d.c_slip + d.c_ops + d.c_fblock
    bb = d.cal_prob.to_numpy() >= T_BIN
    d["cost_bin"] = np.where(bb & lg, alpha * amt, 0) + np.where(~bb & fr, amt, 0)
    d["cost_none"] = np.where(fr, amt, 0)
    d["fraud_amt"] = d.cost_none
    d["legit_amt"] = np.where(lg, amt, 0)
    d["fp_block_amt"] = np.where(blk & lg, amt, 0)
    d["n_block"], d["n_block_fraud"] = blk.astype(int), (blk & fr).astype(int)
    d["n_review"] = (rev & incap).astype(int)
    return d


# ------------------------------------------------------------------ shared case helpers
ANALYSTS = ["Analyst 1", "Analyst 2", "Analyst 3", "Analyst 4"]
SEV_COL = {"Critical": RED, "High": ORANGE, "Medium": AMBER}
SEV_PILL = {"Critical": "crit", "High": "high", "Medium": "med"}

def risk_index(p: float) -> int:
    """0-100 view of the calibrated probability: 100 = the auto-block threshold."""
    return int(round(min(p / T_BLK, 1) * 100))

def severity(p: float) -> str:
    return "Critical" if p >= 0.70 * T_BLK else "High" if p >= 0.35 * T_BLK else "Medium"

def pending_queue(frame, decisions):
    inc = review_cap_mask(frame, cap)
    q = frame[inc & (frame.step < ss.step) & ~frame.index.isin(list(decisions))].copy()
    q["rank"] = q.cal_prob * q.amount
    return q.sort_values(["step", "rank"], ascending=[True, False])

def header_chips():
    return [("PaySim test split" if is_real else "Synthetic stream", "info"), (f"Step {ss.step}/{n_steps}", "grey"), ("Demo", "grey")]


# ------------------------------------------------------------------ OVERVIEW
def page_overview():
    theme.page_header("Overview", "Alerts, review queue and analyst workload for the traffic seen so far", header_chips())
    seen = df[df.step < ss.step]
    inc = review_cap_mask(seen, cap)
    rev = seen[seen.action == "MANUAL_REVIEW"]
    rev_in = rev[inc.loc[rev.index]]
    done = rev_in.index.isin(list(ss.decisions))
    open_cases = rev_in[~done]
    n_open, n_res = len(open_cases), int(done.sum())
    n_unrev = len(rev) - len(rev_in)
    blocked = seen[seen.action == "AUTO_BLOCK"]
    flagged = seen[seen.action != "APPROVE"]
    sev_open = open_cases.cal_prob.map(severity).value_counts()
    theme.hero("Hello, analyst 👋", f"{n_open} case{'s' if n_open != 1 else ''} are waiting for review · "
               f"{len(blocked)} transactions were auto-blocked so far.")

    k = st.columns(4)
    with k[0]:
        kpi_card("Flagged transactions", f"{len(flagged):,}", f"${flagged.amount.sum() / 1e6:,.1f}M value · {len(flagged) / max(len(seen), 1) * 100:.1f}% of traffic",
                 BLUE, "🚩")
    with k[1]:
        crit = int(sev_open.get("Critical", 0))
        kpi_card("Open cases", "", "awaiting an analyst decision", AMBER, "📂",
                 value_html=f'{n_open} <span style="color:{RED};font-size:1rem;font-weight:700">· {crit} Critical</span>')
    with k[2]:
        ri = int(round(flagged.cal_prob.map(risk_index).mean())) if len(flagged) else 0
        kpi_card("Avg risk index", f"{ri}", "0–100 · 100 = auto-block line", ORANGE if ri >= 50 else TEAL, "🎯",
                 delta="Higher is riskier", delta_kind="flat")
    with k[3]:
        rate = n_res / max(n_res + n_open, 1)
        kpi_card("Case resolution rate", f"{rate * 100:.1f}%", f"{n_res} resolved of {n_res + n_open} review cases", GREEN, "✅", bar=rate)
    st.write("")

    r2 = st.columns([1.15, 1.5, 1.05])
    with r2[0]:
        panel("Alerts by transaction type", "Flagged transactions so far")
        t = flagged["type"].value_counts().rename_axis("Type").reset_index(name="n")
        pal = dict(zip(["CASH_OUT", "TRANSFER", "PAYMENT", "CASH_IN", "DEBIT"], [BLUE, PURPLE, ORANGE, TEAL, GREY]))
        theme.donut(t, "Type", "n", {k_: pal[k_] for k_ in t.Type}, f"{len(flagged):,}", "alerts")
    with r2[1]:
        panel("Alert volume trend", "Flagged transactions per step")
        tr = flagged.groupby(["step", "action"]).size().rename("n").reset_index()
        tr["Alert"] = tr.action.map({"AUTO_BLOCK": "Auto-blocked", "MANUAL_REVIEW": "Manual review"})
        chart(alt.Chart(tr).mark_area(opacity=.75, line=True).encode(
            x=alt.X("step:Q", title="Step (simulated hour)"), y=alt.Y("n:Q", title="alerts", stack=True),
            color=alt.Color("Alert:N", scale=alt.Scale(domain=["Auto-blocked", "Manual review"], range=[RED, BLUE]), legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["step", "Alert", "n"]), 210)
    with r2[2]:
        panel("Open cases by severity", "Critical = close to the block line")
        sv = pd.DataFrame({"Severity": ["Medium", "High", "Critical"], "Cases": [int(sev_open.get(s, 0)) for s in ["Medium", "High", "Critical"]]})
        chart(alt.Chart(sv).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=46).encode(
            x=alt.X("Severity:N", sort=["Medium", "High", "Critical"], title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("Cases:Q", title=None),
            color=alt.Color("Severity:N", scale=alt.Scale(domain=list(SEV_COL), range=list(SEV_COL.values())), legend=None),
            tooltip=["Severity", "Cases"]), 210)

    r3 = st.columns([2.3, 1.15, 1.15])
    with r3[0]:
        panel("Needs attention", "Open cases ranked by risk")
        top = open_cases.sort_values("cal_prob", ascending=False).head(6)
        if top.empty:
            st.info("No open cases. Advance the stream clock or review is up to date.")
        else:
            rows = []
            for idx, r in top.iterrows():
                s = severity(r.cal_prob)
                rows.append([theme.badge(risk_index(r.cal_prob), SEV_COL[s]),
                             f'<b>{html.escape(r["type"])}</b> · #{idx}<div class="sub">step {int(r.step)} · hour {int(r.hour_of_day):02d}:00</div>',
                             f"${r.amount:,.0f}", pill(s, SEV_PILL[s]), ANALYSTS[idx % 4]])
            theme.table(["Risk", "Case", "Amount", "Severity", "Assigned"], rows)
    with r3[1]:
        panel("Cases by status", "All flagged transactions")
        stt = pd.DataFrame({"Status": ["Open", "Resolved", "Auto-blocked", "Not reviewed"], "n": [n_open, n_res, len(blocked), n_unrev]})
        theme.donut(stt, "Status", "n", {"Open": AMBER, "Resolved": GREEN, "Auto-blocked": RED, "Not reviewed": GREY}, f"{int(stt.n.sum()):,}", "cases")
    with r3[2]:
        panel("Analyst workload", "Active cases per analyst (simulated round-robin)")
        act = open_cases.index.to_series().mod(4).value_counts()
        res = pd.Series(list(ss.decisions)).mod(4).value_counts() if ss.decisions else pd.Series(dtype=int)
        mx = max(int(act.max()) if len(act) else 0, 1)
        for i, a in enumerate(ANALYSTS):
            n_a, n_r = int(act.get(i, 0)), int(res.get(i, 0))
            st.markdown(f'<div style="display:flex;justify-content:space-between;font-size:.88rem;margin-top:8px"><b>{a}</b>'
                        f'<span>{n_a} active · {n_r} done</span></div><div class="bar" style="--a:{PURPLE}"><div style="width:{n_a / mx * 100:.0f}%"></div></div>',
                        unsafe_allow_html=True)


# ------------------------------------------------------------------ HUMAN REVIEW
FEAT_NAME = {"log_amount": "Amount", "amount_to_type_median": "Amount vs typical", "is_amount_outlier": "Amount outlier",
             "hour_of_day": "Hour of day", "dest_prior_tx_count": "Recipient history", "account_age_ord": "Account age",
             "device_status_ord": "Device", "failed_attempts_ord": "Failed attempts", "addr_mismatch_ord": "Address",
             "ip_billing_dist_ord": "IP location", "n_risk_flags": "Risk flags", "type_CASH_IN": "Type CASH_IN",
             "type_CASH_OUT": "Type CASH_OUT", "type_PAYMENT": "Type PAYMENT", "type_TRANSFER": "Type TRANSFER"}
SEV = {"device_status": {"known": "ok", "new": "warn", "suspicious": "bad"},
       "account_age": {">1y": "ok", "180-365d": "ok", "30-180d": "warn", "<30d": "bad"},
       "failed_attempts": {"0": "ok", "1": "ok", "2-3": "warn", "4+": "bad"},
       "addr_mismatch": {"match": "ok", "mismatch": "bad"},
       "ip_billing_dist": {"same_city": "ok", "same_country": "ok", "foreign_near": "warn", "foreign_far": "bad"}}
LABEL = {"device_status": "Device", "account_age": "Account age", "failed_attempts": "Failed attempts",
         "addr_mismatch": "Address vs billing", "ip_billing_dist": "IP vs billing"}

def tile(label, value, sub="", sev="neu", extra="", h=118):
    st.markdown(f'<div class="tile {sev}" style="min-height:{h}px;margin-bottom:10px"><div class="l">{html.escape(label)}</div>'
                f'<div class="v">{html.escape(str(value))}</div><div class="s">{html.escape(sub)}</div>{extra}</div>',
                unsafe_allow_html=True)

def record(idx, choice):
    row = ss.df.loc[idx]; fraud = int(row.is_fraud) == 1
    ss.decisions[idx] = choice
    correct = (choice == "fraud") == fraud
    if correct:
        msg = ("Correct — confirmed fraud, ${:,.0f} stopped.".format(row.amount) if fraud else "Correct — legitimate transaction approved.")
    else:
        msg = ("Wrong — fraud approved, ${:,.0f} lost.".format(row.amount) if fraud else "Wrong — legitimate customer blocked (false alarm).")
    ss.feedback = (correct, msg)
    try:
        DECISION_LOG.parent.mkdir(parents=True, exist_ok=True)
        with DECISION_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": datetime.now().isoformat(), "tx_id": int(idx), "step": int(row.step),
                                "cal_prob": float(row.cal_prob), "amount": float(row.amount),
                                "decision": choice, "is_fraud": int(fraud)}) + "\n")
    except OSError:
        # Read-only hosting: the decision still counts for this review session.
        ss.decision_log_unavailable = True

def show_case(idx, r):
    s = severity(r.cal_prob)
    st.markdown(f'<div style="display:flex;align-items:center;gap:.7rem;margin-bottom:.6rem">{theme.badge(risk_index(r.cal_prob), SEV_COL[s])}'
                f'<div><div style="font-weight:800;font-size:1.15rem">Case #{idx}</div><div class="sub">step {int(r.step)} · assigned to {ANALYSTS[idx % 4]}</div></div>'
                f'<div style="margin-left:auto">{pill(s, SEV_PILL[s])}</div></div>', unsafe_allow_html=True)
    k = st.columns(4)
    with k[0]: tile("Type", r["type"], f"to {r.nameDest}" if r.nameDest != "—" else "")
    with k[1]:
        x = r.amount / MED[r["type"]]
        tile("Amount", f"${r.amount:,.0f}", f"{x:.1f}× typical {r['type']}", "bad" if x >= 5 else "warn" if x >= 2 else "ok")
    with k[2]:
        pct = min(r.cal_prob / T_BLK, 1) * 100
        tile("Risk score", f"{r.cal_prob:.3f}", f"review band {T_REV:.3f}–{T_BLK:.2f}",
             "bad" if r.cal_prob >= 0.2 else "warn", f'<div class="riskbar"><div style="width:{pct:.0f}%"></div></div>')
    with k[3]:
        h = int(r.hour_of_day); tile("Hour of day", f"{h:02d}:00", "night-time" if h < 6 else "daytime", "warn" if h < 6 else "ok")
    k2 = st.columns(6)
    for col, f in zip(k2[:5], SEV):
        with col: tile(LABEL[f], str(r[f]).replace("_", " "), sev=SEV[f][r[f]], h=84)
    with k2[5]:
        n = int(r.dest_prior_tx_count); tile("Recipient history", f"{n} prior tx", "new recipient" if n == 0 else "known recipient", "warn" if n == 0 else "ok", h=84)
    chips = "".join(
        f'<span class="chip {"up" if float(v) > 0 else "down"}">{"▲" if float(v) > 0 else "▼"} {html.escape(FEAT_NAME.get(f, f))} {float(v):+.2f}</span>'
        for f, v in re.findall(r"(\w+)\(([+-][\d.]+)\)", r.reasons))
    st.markdown(f"**Why the model flagged it** <span class='sub'>SHAP · red raises risk, green lowers it</span><br>{chips}", unsafe_allow_html=True)
    a, b, _ = st.columns([1, 1, 3])
    a.button("✅ Approve", key=f"a{idx}", type="secondary", width="stretch", on_click=record, args=(idx, "approve"))
    b.button("🚫 Confirm fraud", key=f"f{idx}", type="primary", width="stretch", on_click=record, args=(idx, "fraud"))

def review_stats():
    st.markdown("### Analyst performance")
    if not ss.decisions:
        st.info("No decisions yet. Start a session and review some cases.")
        return
    ids = list(ss.decisions)
    d = df.loc[ids].assign(dec=[ss.decisions[i] for i in ids])
    fr = d.is_fraud == 1
    tp, fn = int(((d.dec == "fraud") & fr).sum()), int(((d.dec == "approve") & fr).sum())
    fp, tn = int(((d.dec == "fraud") & ~fr).sum()), int(((d.dec == "approve") & ~fr).sum())
    ok, bad = tp + tn, fp + fn
    m = st.columns(4)
    with m[0]: kpi_card("Cases reviewed", f"{len(d)}", "decisions this simulation", BLUE, "🗂️")
    with m[1]: kpi_card("Correct decisions", f"{ok}", f"{tp} fraud caught · {tn} legit approved", GREEN, "✅")
    with m[2]: kpi_card("Wrong decisions", f"{bad}", f"{fn} fraud missed · {fp} false alarms", RED, "❌")
    with m[3]: kpi_card("Accuracy", f"{ok / len(d) * 100:.1f}%", "correct ÷ reviewed", TEAL, "🎯", bar=ok / len(d))
    st.write("")
    left, right = st.columns([3, 2])
    out = pd.DataFrame({"Outcome": ["Fraud caught", "Legit approved", "False alarm", "Fraud missed"],
                        "Cases": [tp, tn, fp, fn], "Right?": ["Correct", "Correct", "Wrong", "Wrong"]})
    with left:
        panel("Decision outcomes", "What the analyst did vs the true label")
        chart(alt.Chart(out).mark_bar(cornerRadiusEnd=6).encode(
            y=alt.Y("Outcome:N", sort=list(out.Outcome), title=None, axis=alt.Axis(labelOverlap=False, labelLimit=140)), x=alt.X("Cases:Q", axis=alt.Axis(tickMinStep=1, format="d")),
            color=alt.Color("Right?:N", scale=alt.Scale(domain=["Correct", "Wrong"], range=[GREEN, RED]), legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Outcome", "Cases"]), 220)
    with right:
        panel("Money impact", "Value of fraud in reviewed cases")
        c = st.columns(2)
        stopped, through = d.loc[fr & (d.dec == "fraud"), "amount"].sum(), d.loc[fr & (d.dec == "approve"), "amount"].sum()
        with c[0]: kpi_card("Value stopped", f"${stopped / 1e6:,.2f}M", "fraud blocked by you", GREEN, "🛡️")
        with c[1]: kpi_card("Let through", f"${through / 1e6:,.2f}M", "fraud you approved", RED, "⚠️")
        st.caption(f"Fraud found {tp}/{tp + fn} ({tp / max(tp + fn, 1) * 100:.0f}% of fraud in reviewed cases) · "
                   f"false alarms {fp}/{fp + tn} of legitimate cases.")
        if st.session_state.get("decision_log_unavailable"):
            st.caption("Decisions are kept in this session only.")
        else:
            st.caption(f"Decisions are logged to `{DECISION_LOG.name}` on this instance.")

def page_review():
    theme.page_header("Human review", "Only transactions inside the manual-review band reach the analyst; "
                      "lower scores are auto-approved, higher scores auto-blocked", header_chips())
    pend = pending_queue(df, ss.decisions)
    with st.container(border=True):
        top = st.columns([1.3, 3])
        if not ss.review_active:
            if top[0].button("▶ Start review session", type="primary", width="stretch"):
                ss.review_active, ss.feedback = True, None; st.rerun()
        elif top[0].button("⏹ Stop session", width="stretch"):
            ss.review_active = False; st.rerun()
        if ss.review_active:
            while pend.empty and ss.step < n_steps:          # analyst waits for the next hour of traffic
                ss.step += 1; pend = pending_queue(df, ss.decisions)
            top[1].markdown(f"{pill('Session running', 'ok')} &nbsp; step **{ss.step}/{n_steps}** · **{len(pend)}** cases waiting",
                            unsafe_allow_html=True)
        else:
            top[1].markdown(f"{pill('Session stopped', 'grey')} &nbsp; <span class='sub'>press start to receive cases</span>", unsafe_allow_html=True)
    if ss.feedback:
        theme.banner(0 if ss.feedback[0] else 2, "Correct" if ss.feedback[0] else "Wrong", ss.feedback[1].split("— ", 1)[-1])
    if ss.review_active:
        if pend.empty:
            theme.banner(0, "All done", "every review case in this simulation has been handled")
            ss.review_active = False
        else:
            with st.container(border=True):
                show_case(pend.index[0], pend.iloc[0])
    else:
        st.info("Press **Start review session** to receive cases. Each decision is checked against the true label and counted below.")
    with st.expander("Demo tools"):
        if st.button("🤖 Auto-resolve all waiting cases as a simulated analyst (90% catch rate)", disabled=pend.empty):
            rng = np.random.default_rng(0)
            for idx, r in pend.iterrows():
                catch = rng.random() < 0.9
                ss.decisions[idx] = "fraud" if (r.is_fraud and catch) or (not r.is_fraud and rng.random() < 0.02) else "approve"
            st.rerun()
    review_stats()


# ------------------------------------------------------------------ BUSINESS COST
def dashboard():
    seen = df[df.step < ss.step]
    if seen.empty:
        st.info("Nothing has happened yet. Use **+1 step** / **Run to end** in the sidebar, or turn on live updates.")
        return
    E = econ(seen, ss.decisions)
    tot = E[["fraud_amt", "caught", "caught_auto", "cost_none", "cost_bin", "cost3", "c_missed", "c_slip", "c_ops",
             "c_fblock", "legit_amt", "fp_block_amt", "n_block", "n_block_fraud"]].sum()
    avoided = tot.cost_none - tot.cost3
    vdr = tot.caught / max(tot.fraud_amt, 1)
    block_prec = tot.n_block_fraud / max(tot.n_block, 1)
    fpr = tot.fp_block_amt / max(tot.legit_amt, 1)
    k = st.columns(5)
    with k[0]: kpi_card("Fraud that occurred", f"${tot.fraud_amt / 1e6:,.1f}M", f"{int(E.is_fraud.sum()):,} fraudulent transactions", RED, "⚠️")
    with k[1]: kpi_card("Fraud value stopped", f"{vdr * 100:.1f}%", f"${tot.caught / 1e6:,.1f}M caught (block + review)", GREEN, "🛡️", bar=vdr)
    with k[2]: kpi_card("Loss avoided", f"${avoided / 1e6:,.1f}M", f"{avoided / max(tot.cost_none, 1) * 100:.1f}% less than doing nothing", TEAL, "💵")
    with k[3]: kpi_card("Block precision", f"{block_prec * 100:.1f}%", f"{int(tot.n_block_fraud)} of {int(tot.n_block)} auto-blocks were real fraud", BLUE, "🎯", bar=block_prec)
    with k[4]:
        ok = fpr <= GUARD
        kpi_card("Auto-block FPR (value)", f"{fpr * 100:.2f}%", f"guardrail {GUARD * 100:.2f}%", GREEN if ok else RED, "⚖️",
                 delta="Within guardrail" if ok else "Breach", delta_kind="up" if ok else "down")
    st.write("")

    g = E.groupby("step").sum(numeric_only=True)
    cum = g.cumsum()
    M = 1e6
    CCOL = alt.Scale(domain=["Do nothing", "Binary (T=0.30)", "3-tier policy"], range=[RED, AMBER, GREEN])
    leg = alt.Legend(orient="bottom", title=None)
    xs = alt.X("step:Q", title="Step (simulated hour)")

    long = pd.concat([pd.DataFrame({"step": cum.index, "cost": cum[c] / M, "Policy": n})
                      for c, n in [("cost_none", "Do nothing"), ("cost_bin", "Binary (T=0.30)"), ("cost3", "3-tier policy")]])
    r1 = st.columns(2)
    with r1[0]:
        panel("Cumulative business cost ($M)", "Lower is better")
        chart(alt.Chart(long).mark_line(strokeWidth=3).encode(x=xs, y=alt.Y("cost:Q", title="$M"),
              color=alt.Color("Policy:N", scale=CCOL, legend=leg), tooltip=["step", "Policy", alt.Tooltip("cost:Q", format=",.2f")]))
    with r1[1]:
        panel("Cumulative loss avoided vs doing nothing ($M)", "Higher is better")
        av = pd.DataFrame({"step": cum.index, "3-tier policy": (cum.cost_none - cum.cost3) / M,
                           "Binary (T=0.30)": (cum.cost_none - cum.cost_bin) / M}).melt("step", var_name="Policy", value_name="avoided")
        chart(alt.Chart(av).mark_area(opacity=.4, line=True).encode(x=xs, y=alt.Y("avoided:Q", title="$M", stack=None),
              color=alt.Color("Policy:N", scale=alt.Scale(domain=["Binary (T=0.30)", "3-tier policy"], range=[AMBER, GREEN]), legend=leg),
              tooltip=["step", "Policy", alt.Tooltip("avoided:Q", format=",.2f")]))

    r2 = st.columns(2)
    with r2[0]:
        panel("Fraud value detection rate (cumulative %)", "Share of fraud money stopped")
        dr = pd.DataFrame({"step": cum.index,
                           "Total (block + review)": cum.caught / cum.fraud_amt.clip(lower=1) * 100,
                           "Auto-block only": cum.caught_auto / cum.fraud_amt.clip(lower=1) * 100}).melt("step", var_name="Series", value_name="pct")
        chart(alt.Chart(dr).mark_line(strokeWidth=3).encode(x=xs, y=alt.Y("pct:Q", title="% of fraud value", scale=alt.Scale(domain=[0, 100])),
              color=alt.Color("Series:N", scale=alt.Scale(range=[GREEN, BLUE]), legend=leg), tooltip=["step", "Series", alt.Tooltip("pct:Q", format=".1f")]))
    with r2[1]:
        panel("Fraud value per step: stopped vs lost ($M)")
        pv = pd.DataFrame({"step": g.index, "Stopped": g.caught / M, "Lost": (g.fraud_amt - g.caught) / M}).melt("step", var_name="Outcome", value_name="v")
        chart(alt.Chart(pv).mark_bar().encode(x=alt.X("step:O", title="Step", axis=alt.Axis(labelOverlap=True)), y=alt.Y("v:Q", title="$M"),
              color=alt.Color("Outcome:N", scale=alt.Scale(domain=["Stopped", "Lost"], range=[GREEN, RED]), legend=leg),
              tooltip=["step", "Outcome", alt.Tooltip("v:Q", format=",.2f")]))

    r3 = st.columns(2)
    with r3[0]:
        panel("Where the remaining cost comes from", "3-tier policy, $M")
        comp = {"Fraud approved (missed)": tot.c_missed / M, "Fraud slipped past review": tot.c_slip / M,
                "Review ops + friction": tot.c_ops / M, "False auto-blocks": tot.c_fblock / M}
        bd = pd.DataFrame({"Component": list(comp), "v": [round(x, 3) for x in comp.values()]})
        theme.donut(bd, "Component", "v", dict(zip(comp, [RED, ORANGE, BLUE, AMBER])), f"${sum(comp.values()):,.1f}M", "total cost", 230)
    with r3[1]:
        panel("Auto-block false-positive rate by value", f"Cumulative %, guardrail {GUARD * 100:.2f}%")
        f = pd.DataFrame({"step": cum.index, "fpr": cum.fp_block_amt / cum.legit_amt.clip(lower=1) * 100})
        base = alt.Chart(f).mark_line(strokeWidth=3, color=BLUE).encode(x=xs, y=alt.Y("fpr:Q", title="% of legit value"), tooltip=["step", alt.Tooltip("fpr:Q", format=".2f")])
        rule = alt.Chart(pd.DataFrame({"y": [GUARD * 100]})).mark_rule(color=RED, strokeDash=[6, 4], strokeWidth=2).encode(y="y:Q")
        chart(base + rule, 230)

    r4 = st.columns(2)
    with r4[0]:
        panel("Review load per step", f"Cases sent to analysts · capacity {cap}/step")
        rl = pd.DataFrame({"step": g.index, "cases": g.n_review})
        bars = alt.Chart(rl).mark_bar(color=BLUE, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("step:O", title="Step", axis=alt.Axis(labelOverlap=True)), y=alt.Y("cases:Q", title="Cases"), tooltip=["step", "cases"])
        capl = alt.Chart(pd.DataFrame({"y": [cap]})).mark_rule(color=RED, strokeDash=[6, 4], strokeWidth=2).encode(y="y:Q")
        chart(bars + capl, 230)
    with r4[1]:
        panel("Auto-block outcomes", "Real fraud vs legitimate customers blocked")
        nb = int(tot.n_block); nf = int(tot.n_block_fraud)
        ab = pd.DataFrame({"Outcome": ["Real fraud blocked", "Legit customer blocked"], "n": [nf, nb - nf]})
        theme.donut(ab, "Outcome", "n", {"Real fraud blocked": GREEN, "Legit customer blocked": RED}, f"{block_prec * 100:.0f}%", "precision", 230)

    st.caption("Review-tier cost uses the analyst's real decisions from the Human review screen where they exist; "
               f"otherwise a simulated analyst with a {CA['review_fraud_catch_rate'] * 100:.0f}% fraud catch rate (expected value). "
               "Review cases above the per-step cap are treated as approved.")

def page_business():
    theme.page_header("Business cost", "What the fraud policy saves and what it still costs, in dollars", header_chips())
    with st.container(border=True):
        c = st.columns([1.2, 1.6, 3])
        live = c[0].toggle("Live updates", value=False, help="Advance the stream clock by 1 step on every refresh")
        options = {"10 minutes": 600, "1 minute": 60, "10 seconds (demo)": 10}
        label = c[1].selectbox("Refresh every", list(options), label_visibility="collapsed")
        interval = options[label]
        c[2].caption("Each refresh moves the simulated clock forward one hour of traffic and recomputes every chart. "
                     "Pick *10 seconds* for a quick demo.")

    @st.fragment(run_every=interval if live else None)
    def view():
        if live and ss.step < n_steps and time.time() - ss.last_tick >= interval * 0.9:
            ss.step += 1; ss.last_tick = time.time()
            st.rerun()                                        # refresh sidebar clock too
        now = datetime.now()
        st.caption(f"Last updated {now:%H:%M:%S}" + (f" · next refresh ≈ {now + timedelta(seconds=interval):%H:%M:%S}"
                   if live and ss.step < n_steps else " · stream finished" if ss.step >= n_steps else ""))
        dashboard()
    if live and ss.last_tick == 0.0:
        ss.last_tick = time.time()
    view()


pg.run()