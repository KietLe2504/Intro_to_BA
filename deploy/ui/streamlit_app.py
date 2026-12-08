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

st.set_page_config(page_title="Fraud Analyst Console", page_icon="🛡️", layout="wide")

API_URL = os.environ.get("API_URL", "").rstrip("/")
ART = Path(os.environ.get("ARTIFACT_DIR", ROOT / "artifacts"))
DECISION_LOG = Path(os.environ.get("DECISION_LOG", ROOT / "logs" / "analyst_decisions.jsonl"))
CFG = json.loads((ART / "model_config.json").read_text(encoding="utf-8"))
POL, CA, MED = CFG["policy"], CFG["policy"]["cost_assumptions"], CFG["amount_median_by_type"]
T_REV, T_BLK, T_BIN = POL["t_review"], POL["t_block"], POL["t_binary_guarded"]
GUARD = CA["fpr_value_guardrail"]
FIELDS = ["type", "amount", "step", "hour_of_day", "nameDest", "dest_prior_tx_count", "account_age",
          "device_status", "failed_attempts", "addr_mismatch", "ip_billing_dist"]
GREEN, AMBER, RED, BLUE = "#2e9e5b", "#e0a100", "#d64545", "#3b82c4"

st.markdown("""
<style>
.tile{border:1px solid rgba(128,128,128,.35);border-left:6px solid var(--c,#6b7a90);border-radius:12px;
      padding:12px 16px;background:rgba(128,128,128,.09);min-height:128px;box-sizing:border-box}
.tile .l{font-size:.70rem;letter-spacing:.07em;text-transform:uppercase;opacity:.7}
.tile .v{font-size:1.4rem;font-weight:700;line-height:1.35;word-break:break-word}
.tile .s{font-size:.78rem;opacity:.75}
.ok{--c:#2e9e5b}.warn{--c:#e0a100}.bad{--c:#d64545}.neu{--c:#6b7a90}
.chip{display:inline-block;padding:4px 12px;border-radius:999px;font-size:.82rem;margin:3px 6px 3px 0;border:1px solid}
.chip.up{background:rgba(214,69,69,.15);border-color:#d64545}
.chip.down{background:rgba(46,158,91,.15);border-color:#2e9e5b}
.riskbar{height:12px;border-radius:6px;background:rgba(128,128,128,.28);overflow:hidden;margin-top:6px}
.riskbar>div{height:100%;background:linear-gradient(90deg,#e0a100,#d64545)}
.stat{border-radius:12px;padding:14px 16px;border:1px solid rgba(128,128,128,.3);background:rgba(128,128,128,.07)}
.stat .n{font-size:1.9rem;font-weight:700}.stat .t{font-size:.8rem;opacity:.75}
</style>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ scoring
@st.cache_resource
def engine():
    from app.engine import get_engine
    return get_engine()

def _score(recs, explain):
    if API_URL:
        import httpx
        out = []
        for i in range(0, len(recs), 1000):
            r = httpx.post(f"{API_URL}/score_batch?explain={'true' if explain else 'false'}",
                           json={"transactions": recs[i:i + 1000]}, timeout=300)
            r.raise_for_status(); out += r.json()["results"]
        return out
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

# ------------------------------------------------------------------ sidebar / state
ss = st.session_state
st.sidebar.title("🛡️ Fraud Console")
page = st.sidebar.radio("Screen", ["🧑‍💼 Human review", "💰 Business cost"], label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.subheader("Simulation")
seed = st.sidebar.number_input("Seed", 0, 9999, 7)
per_step = st.sidebar.slider("Transactions / step", 200, 2000, 500, 100)
n_steps = st.sidebar.slider("Steps in session", 6, 48, 24)
alpha = st.sidebar.slider("α: false auto-block cost", 0.01, 0.15, 0.05, 0.01)
cap = st.sidebar.slider("Review cap / step", 5, 100, int(CA["review_max_per_step"]), 5)
sig = (seed, per_step, n_steps)
if st.sidebar.button("Reset simulation") or ss.get("sig") != sig:
    with st.spinner(f"Scoring {per_step * n_steps:,} synthetic transactions..."):
        df0 = score_df(generate(per_step, 0, n_steps, seed=int(seed)))
    ss.update(sig=sig, df=df0, step=0, decisions={}, review_active=False, feedback=None, last_tick=0.0)
df = ss.df
st.sidebar.divider()
st.sidebar.subheader("Stream clock")
st.sidebar.progress(ss.step / n_steps, text=f"Step {ss.step}/{n_steps}  (1 step = 1 simulated hour)")
b1, b2 = st.sidebar.columns(2)
if b1.button("+1 step", disabled=ss.step >= n_steps, width="stretch"):
    ss.step += 1; st.rerun()
if b2.button("Run to end", disabled=ss.step >= n_steps, width="stretch"):
    ss.step = n_steps; st.rerun()
st.sidebar.caption("Synthetic data: labels are simulated, numbers are illustrative.")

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

def chart(c, h=280):
    st.altair_chart(c.properties(height=h), width="stretch")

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

def tile(label, value, sub="", sev="neu", extra="", h=128):
    st.markdown(f'<div class="tile {sev}" style="min-height:{h}px;margin-bottom:10px"><div class="l">{html.escape(label)}</div>'
                f'<div class="v">{html.escape(str(value))}</div><div class="s">{html.escape(sub)}</div>{extra}</div>',
                unsafe_allow_html=True)

def pending_queue(frame, decisions):
    inc = review_cap_mask(frame, cap)
    q = frame[inc & (frame.step < ss.step) & ~frame.index.isin(list(decisions))].copy()
    q["rank"] = q.cal_prob * q.amount
    return q.sort_values(["step", "rank"], ascending=[True, False])

def record(idx, choice):
    row = ss.df.loc[idx]; fraud = int(row.is_fraud) == 1
    ss.decisions[idx] = choice
    correct = (choice == "fraud") == fraud
    if correct:
        msg = ("✅ Correct — confirmed fraud, ${:,.0f} stopped.".format(row.amount) if fraud
               else "✅ Correct — legitimate transaction approved.")
    else:
        msg = ("❌ Wrong — fraud approved, ${:,.0f} lost.".format(row.amount) if fraud
               else "❌ Wrong — legitimate customer blocked (false alarm).")
    ss.feedback = (correct, msg)
    try:
        DECISION_LOG.parent.mkdir(parents=True, exist_ok=True)
        with DECISION_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": datetime.now().isoformat(), "tx_id": int(idx), "step": int(row.step),
                                "cal_prob": float(row.cal_prob), "amount": float(row.amount),
                                "decision": choice, "is_fraud": int(fraud)}) + "\n")
    except OSError:
        pass

def show_case(idx, r):
    st.markdown(f"#### Case #{idx} · step {int(r.step)}")
    k = st.columns(4)
    with k[0]: tile("Type", r["type"], f"to {r.nameDest}")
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
    st.markdown(f"**Why the model flagged it** (SHAP · red raises risk, green lowers it)<br>{chips}", unsafe_allow_html=True)
    a, b, _ = st.columns([1, 1, 3])
    a.button("✅ Approve", key=f"a{idx}", type="secondary", width="stretch", on_click=record, args=(idx, "approve"))
    b.button("🚫 Confirm fraud", key=f"f{idx}", type="primary", width="stretch", on_click=record, args=(idx, "fraud"))

def stat_block(n, t, sev):
    st.markdown(f'<div class="stat" style="border-left:6px solid {sev}"><div class="n">{n}</div><div class="t">{t}</div></div>',
                unsafe_allow_html=True)

def review_stats():
    st.subheader("Analyst performance")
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
    with m[0]: stat_block(len(d), "Cases reviewed", BLUE)
    with m[1]: stat_block(ok, "Correct decisions", GREEN)
    with m[2]: stat_block(bad, "Wrong decisions", RED)
    with m[3]: stat_block(f"{ok / len(d) * 100:.1f}%", "Accuracy", BLUE)
    left, right = st.columns([3, 2])
    out = pd.DataFrame({"Outcome": ["Fraud caught", "Legit approved", "False alarm", "Fraud missed"],
                        "Cases": [tp, tn, fp, fn], "Right?": ["Correct", "Correct", "Wrong", "Wrong"]})
    with left:
        chart(alt.Chart(out).mark_bar(cornerRadiusEnd=4).encode(
            y=alt.Y("Outcome:N", sort=list(out.Outcome), title=None), x=alt.X("Cases:Q"),
            color=alt.Color("Right?:N", scale=alt.Scale(domain=["Correct", "Wrong"], range=[GREEN, RED]), legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Outcome", "Cases"]), 230)
    with right:
        c = st.columns(2)
        with c[0]: stat_block(f"${d.loc[fr & (d.dec == 'fraud'), 'amount'].sum() / 1e6:,.2f}M", "Fraud value stopped", GREEN)
        with c[1]: stat_block(f"${d.loc[fr & (d.dec == 'approve'), 'amount'].sum() / 1e6:,.2f}M", "Fraud value let through", RED)
        st.caption(f"Fraud found {tp}/{tp + fn} ({tp / max(tp + fn, 1) * 100:.0f}% of fraud in reviewed cases) · "
                   f"false alarms {fp}/{fp + tn} of legitimate cases. Decisions are logged to `{DECISION_LOG.name}`.")

def page_review():
    st.title("Human review")
    st.caption("Only transactions with a risk score in the manual-review band reach the analyst; "
               "scores below it are auto-approved and scores above it are auto-blocked.")
    top = st.columns([1.3, 1, 3])
    if not ss.review_active:
        if top[0].button("▶ Start review session", type="primary", width="stretch"):
            ss.review_active, ss.feedback = True, None; st.rerun()
    elif top[0].button("⏹ Stop session", width="stretch"):
        ss.review_active = False; st.rerun()
    pend = pending_queue(df, ss.decisions)
    if ss.review_active:
        while pend.empty and ss.step < n_steps:          # analyst waits for the next hour of traffic
            ss.step += 1; pend = pending_queue(df, ss.decisions)
        top[2].markdown(f"🟢 **Session running** · step {ss.step}/{n_steps} · **{len(pend)}** cases waiting")
    else:
        top[2].markdown("⚪ Session stopped")
    if ss.feedback:
        (st.success if ss.feedback[0] else st.error)(ss.feedback[1])
    if ss.review_active:
        if pend.empty:
            st.success("🏁 All review cases for this simulation are done.")
            ss.review_active = False
        else:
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
    st.divider()
    review_stats()

# ------------------------------------------------------------------ BUSINESS COST
def kpi(label, value, sub, color):
    st.markdown(f'<div class="stat" style="border-left:6px solid {color}"><div class="t">{label}</div>'
                f'<div class="n">{value}</div><div class="t">{sub}</div></div>', unsafe_allow_html=True)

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
    with k[0]: kpi("Fraud that occurred", f"${tot.fraud_amt / 1e6:,.1f}M", f"{int(E.is_fraud.sum()):,} fraudulent transactions", RED)
    with k[1]: kpi("Fraud value stopped", f"{vdr * 100:.1f}%", f"${tot.caught / 1e6:,.1f}M caught (block + review)", GREEN)
    with k[2]: kpi("Loss avoided", f"${avoided / 1e6:,.1f}M", f"{avoided / max(tot.cost_none, 1) * 100:.1f}% less than doing nothing", GREEN)
    with k[3]: kpi("Block precision", f"{block_prec * 100:.1f}%", f"{int(tot.n_block_fraud)} of {int(tot.n_block)} auto-blocks were real fraud", BLUE)
    with k[4]: kpi("Auto-block FPR (value)", f"{fpr * 100:.2f}%", f"guardrail {GUARD * 100:.2f}% · " + ("OK" if fpr <= GUARD else "BREACH"), GREEN if fpr <= GUARD else RED)
    st.write("")

    g = E.groupby("step").sum(numeric_only=True)
    cum = g.cumsum()
    M = 1e6
    CCOL = alt.Scale(domain=["Do nothing", "Binary (T=0.30)", "3-tier policy"], range=[RED, AMBER, GREEN])
    leg = alt.Legend(orient="bottom", title=None)
    xs = alt.X("step:Q", title="Step (simulated hour)")

    # 1 cumulative cost, 2 loss avoided
    long = pd.concat([pd.DataFrame({"step": cum.index, "cost": cum[c] / M, "Policy": n})
                      for c, n in [("cost_none", "Do nothing"), ("cost_bin", "Binary (T=0.30)"), ("cost3", "3-tier policy")]])
    r1 = st.columns(2)
    with r1[0]:
        st.markdown("**Cumulative business cost ($M)**")
        chart(alt.Chart(long).mark_line(strokeWidth=3).encode(x=xs, y=alt.Y("cost:Q", title="$M"),
              color=alt.Color("Policy:N", scale=CCOL, legend=leg), tooltip=["step", "Policy", alt.Tooltip("cost:Q", format=",.2f")]))
    with r1[1]:
        st.markdown("**Cumulative loss avoided vs doing nothing ($M)**")
        av = pd.DataFrame({"step": cum.index, "3-tier policy": (cum.cost_none - cum.cost3) / M,
                           "Binary (T=0.30)": (cum.cost_none - cum.cost_bin) / M}).melt("step", var_name="Policy", value_name="avoided")
        chart(alt.Chart(av).mark_area(opacity=.45, line=True).encode(x=xs, y=alt.Y("avoided:Q", title="$M", stack=None),
              color=alt.Color("Policy:N", scale=alt.Scale(domain=["Binary (T=0.30)", "3-tier policy"], range=[AMBER, GREEN]), legend=leg),
              tooltip=["step", "Policy", alt.Tooltip("avoided:Q", format=",.2f")]))

    # 3 detection rate over time, 4 fraud caught vs missed per step
    r2 = st.columns(2)
    with r2[0]:
        st.markdown("**Fraud value detection rate (cumulative %)**")
        dr = pd.DataFrame({"step": cum.index,
                           "Total (block + review)": cum.caught / cum.fraud_amt.clip(lower=1) * 100,
                           "Auto-block only": cum.caught_auto / cum.fraud_amt.clip(lower=1) * 100}).melt("step", var_name="Series", value_name="pct")
        chart(alt.Chart(dr).mark_line(strokeWidth=3).encode(x=xs, y=alt.Y("pct:Q", title="% of fraud value", scale=alt.Scale(domain=[0, 100])),
              color=alt.Color("Series:N", scale=alt.Scale(range=[GREEN, BLUE]), legend=leg), tooltip=["step", "Series", alt.Tooltip("pct:Q", format=".1f")]))
    with r2[1]:
        st.markdown("**Fraud value per step: stopped vs lost ($M)**")
        pv = pd.DataFrame({"step": g.index, "Stopped": g.caught / M, "Lost": (g.fraud_amt - g.caught) / M}).melt("step", var_name="Outcome", value_name="v")
        chart(alt.Chart(pv).mark_bar().encode(x=alt.X("step:O", title="Step"), y=alt.Y("v:Q", title="$M"),
              color=alt.Color("Outcome:N", scale=alt.Scale(domain=["Stopped", "Lost"], range=[GREEN, RED]), legend=leg),
              tooltip=["step", "Outcome", alt.Tooltip("v:Q", format=",.2f")]))

    # 5 cost breakdown, 6 FPR vs guardrail
    r3 = st.columns(2)
    with r3[0]:
        st.markdown("**Where the remaining cost comes from ($M, 3-tier)**")
        bd = pd.DataFrame({"Component": ["Fraud approved (missed)", "Fraud slipped past review", "Review ops + friction", "False auto-blocks"],
                           "v": [tot.c_missed / M, tot.c_slip / M, tot.c_ops / M, tot.c_fblock / M]})
        chart(alt.Chart(bd).mark_bar(cornerRadiusEnd=4, color=AMBER).encode(y=alt.Y("Component:N", sort="-x", title=None),
              x=alt.X("v:Q", title="$M"), tooltip=["Component", alt.Tooltip("v:Q", format=",.2f")]))
    with r3[1]:
        st.markdown("**Auto-block false-positive rate by value (cumulative %)**")
        f = pd.DataFrame({"step": cum.index, "fpr": cum.fp_block_amt / cum.legit_amt.clip(lower=1) * 100})
        base = alt.Chart(f).mark_line(strokeWidth=3, color=BLUE).encode(x=xs, y=alt.Y("fpr:Q", title="% of legit value"), tooltip=["step", alt.Tooltip("fpr:Q", format=".2f")])
        rule = alt.Chart(pd.DataFrame({"y": [GUARD * 100]})).mark_rule(color=RED, strokeDash=[6, 4], strokeWidth=2).encode(y="y:Q")
        chart(base + rule)
        st.caption(f"Red line = {GUARD * 100:.2f}% guardrail from the EDA.")

    # 7 review load, 8 block outcome
    r4 = st.columns(2)
    with r4[0]:
        st.markdown("**Review load per step (cases sent to analysts)**")
        rl = pd.DataFrame({"step": g.index, "cases": g.n_review})
        bars = alt.Chart(rl).mark_bar(color=BLUE).encode(x=alt.X("step:O", title="Step"), y=alt.Y("cases:Q", title="Cases"), tooltip=["step", "cases"])
        capl = alt.Chart(pd.DataFrame({"y": [cap]})).mark_rule(color=RED, strokeDash=[6, 4], strokeWidth=2).encode(y="y:Q")
        chart(bars + capl)
        st.caption(f"Red line = analyst capacity ({cap} cases/step). Anything above is auto-approved.")
    with r4[1]:
        st.markdown("**Auto-block outcomes (transactions)**")
        nb = int(tot.n_block); nf = int(tot.n_block_fraud)
        ab = pd.DataFrame({"Outcome": ["Real fraud blocked", "Legit customer blocked"], "n": [nf, nb - nf]})
        chart(alt.Chart(ab).mark_arc(innerRadius=60).encode(theta="n:Q",
              color=alt.Color("Outcome:N", scale=alt.Scale(domain=list(ab.Outcome), range=[GREEN, RED]), legend=leg),
              tooltip=["Outcome", "n"]))

    st.caption("Review-tier cost uses the analyst's real decisions from the Human review screen where they exist; "
               f"otherwise a simulated analyst with a {CA['review_fraud_catch_rate'] * 100:.0f}% fraud catch rate (expected value). "
               "Review cases above the per-step cap are treated as approved.")

def page_business():
    st.title("Business cost")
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
            if ss.step >= 1: st.rerun()      # refresh sidebar clock too
        now = datetime.now()
        st.caption(f"Last updated {now:%H:%M:%S}" + (f" · next refresh ≈ {now + timedelta(seconds=interval):%H:%M:%S}"
                   if live and ss.step < n_steps else " · stream finished" if ss.step >= n_steps else ""))
        dashboard()
    if live and ss.last_tick == 0.0:
        ss.last_tick = time.time()
    view()

(page_review if page.startswith("🧑") else page_business)()
