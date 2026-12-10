"""Shared look & feel: light SaaS-dashboard theme, cards, KPI tiles, pills, donut/table helpers."""
import html as _h
import altair as alt
import pandas as pd
import streamlit as st

GREEN, TEAL, BLUE, AMBER = "#10b981", "#0d9488", "#2563eb", "#f59e0b"
ORANGE, RED, PURPLE, PINK, GREY, NAVY = "#f97316", "#dc2626", "#7c3aed", "#ec4899", "#94a3b8", "#0b1b3a"
LINE = "#e6eaf2"

CSS = f"""
<style>
.block-container{{padding-top:1.6rem;padding-bottom:3rem;max-width:1480px}}
header[data-testid="stHeader"]{{background:transparent}}
.stAppDeployButton{{display:none}}
h1,h2,h3{{letter-spacing:-.01em;color:#0f172a}}
h3{{font-size:1.15rem!important;font-weight:700!important;margin-top:.6rem}}

/* sidebar */
section[data-testid="stSidebar"]{{background:#fff;border-right:1px solid {LINE}}}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a{{border-radius:10px;padding:.45rem .7rem;margin:2px 0}}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a[aria-current="page"]{{background:#e8f0ff;color:{BLUE};font-weight:700}}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a[aria-current="page"] *{{color:{BLUE}!important}}

/* cards: bordered containers and "panel" blocks */
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stVerticalBlock"]),
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .pm){{
  background:#fff;border:1px solid {LINE};border-radius:16px;padding:16px 20px;box-shadow:0 1px 2px rgba(16,24,40,.04)}}
div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .pm){{
  border:none;box-shadow:none;padding:0}}
.pm{{display:none}}
.ph{{margin-bottom:.35rem}} .pt{{font-weight:700;font-size:1rem;color:#0f172a}} .ps{{font-size:.8rem;color:#64748b}}

/* page header + hero */
.pgh{{display:flex;justify-content:space-between;align-items:flex-end;gap:1rem;margin-bottom:1rem;flex-wrap:wrap}}
.pgh .t{{font-size:1.7rem;font-weight:800;color:#0f172a;line-height:1.2}} .pgh .s{{color:#64748b;font-size:.92rem}}
.pgh .chips{{display:flex;gap:.45rem;flex-wrap:wrap}}
.hero{{background:linear-gradient(120deg,{NAVY} 0%,#12326b 100%);border-radius:16px;padding:20px 26px;color:#fff;margin-bottom:1rem}}
.hero .h{{font-size:1.25rem;font-weight:700}} .hero .p{{opacity:.8;font-size:.92rem;margin-top:2px}}

/* pills / badges */
.pill{{display:inline-block;padding:2px 11px;border-radius:999px;font-size:.74rem;font-weight:700;white-space:nowrap}}
.pill.crit{{background:#fee2e2;color:#b91c1c}} .pill.high{{background:#ffedd5;color:#c2410c}}
.pill.med{{background:#fef3c7;color:#b45309}} .pill.ok{{background:#d1fae5;color:#047857}}
.pill.info{{background:#dbeafe;color:#1d4ed8}} .pill.grey{{background:#eef2f7;color:#475569}}
.badge{{display:inline-flex;align-items:center;justify-content:center;width:34px;height:34px;border-radius:50%;color:#fff;font-weight:700;font-size:.85rem}}

/* KPI card */
.kpi{{background:#fff;border:1px solid {LINE};border-radius:16px;padding:16px 18px;box-shadow:0 1px 2px rgba(16,24,40,.04);height:100%;position:relative;overflow:hidden}}
.kpi:before{{content:"";position:absolute;left:0;top:0;bottom:0;width:4px;background:var(--a,{BLUE})}}
.kpi .top{{display:flex;justify-content:space-between;align-items:center}}
.kpi .l{{font-size:.82rem;color:#64748b;font-weight:600}}
.kpi .ic{{width:32px;height:32px;border-radius:10px;display:flex;align-items:center;justify-content:center;background:color-mix(in srgb,var(--a,{BLUE}) 14%,#fff);font-size:1rem}}
.kpi .v{{font-size:1.9rem;font-weight:800;line-height:1.25;color:#0f172a;margin-top:4px}}
.kpi .s{{font-size:.78rem;color:#64748b;margin-top:2px}}
.kpi .d{{display:inline-block;font-size:.72rem;font-weight:700;padding:1px 8px;border-radius:999px;margin-left:6px;vertical-align:middle}}
.kpi .d.up{{background:#d1fae5;color:#047857}} .kpi .d.down{{background:#fee2e2;color:#b91c1c}} .kpi .d.flat{{background:#eef2f7;color:#475569}}
.bar{{height:8px;border-radius:6px;background:#eef2f7;overflow:hidden;margin-top:8px}} .bar>div{{height:100%;border-radius:6px;background:var(--a,{BLUE})}}

/* tables */
table.t{{width:100%;border-collapse:collapse;font-size:.88rem}}
table.t th{{text-align:left;font-size:.72rem;letter-spacing:.05em;text-transform:uppercase;color:#64748b;font-weight:700;padding:6px 8px;border-bottom:1px solid {LINE}}}
table.t td{{padding:10px 8px;border-bottom:1px solid #f1f4f9;vertical-align:middle}}
table.t tr:last-child td{{border-bottom:none}}
.sub{{color:#64748b;font-size:.78rem}}

/* status banner */
.banner{{border-radius:14px;padding:14px 18px;margin:.4rem 0 1rem;border:1px solid var(--c);background:color-mix(in srgb,var(--c) 9%,#fff);border-left:6px solid var(--c)}}
.banner .b{{font-weight:800;color:var(--c)}} .banner .m{{color:#334155}}

/* info tiles used in the case workspace */
.tile{{border:1px solid {LINE};border-left:5px solid var(--c,#94a3b8);border-radius:12px;padding:12px 16px;background:#fff;box-sizing:border-box}}
.tile .l{{font-size:.70rem;letter-spacing:.07em;text-transform:uppercase;color:#64748b}}
.tile .v{{font-size:1.35rem;font-weight:700;line-height:1.35;word-break:break-word;color:#0f172a}}
.tile .s{{font-size:.78rem;color:#64748b}}
.ok{{--c:#10b981}}.warn{{--c:#f59e0b}}.bad{{--c:#dc2626}}.neu{{--c:#94a3b8}}
.chip{{display:inline-block;padding:4px 12px;border-radius:999px;font-size:.82rem;margin:3px 6px 3px 0;border:1px solid}}
.chip.up{{background:#fee2e2;border-color:#fca5a5;color:#991b1b}} .chip.down{{background:#d1fae5;border-color:#6ee7b7;color:#065f46}}
.riskbar{{height:10px;border-radius:6px;background:#eef2f7;overflow:hidden;margin-top:6px}}
.riskbar>div{{height:100%;background:linear-gradient(90deg,#f59e0b,#dc2626)}}
</style>
"""

def inject():
    st.markdown(CSS, unsafe_allow_html=True)

def esc(x) -> str:
    return _h.escape(str(x))

def panel(title: str, sub: str = ""):
    """Start a card in the current layout block (everything after it in the same block lives in the card)."""
    st.markdown(f'<span class="pm"></span><div class="ph"><div class="pt">{esc(title)}</div>'
                + (f'<div class="ps">{esc(sub)}</div>' if sub else "") + "</div>", unsafe_allow_html=True)

def page_header(title: str, subtitle: str = "", chips=()):
    c = "".join(f'<span class="pill {k}">{esc(t)}</span>' for t, k in chips)
    st.markdown(f'<div class="pgh"><div><div class="t">{esc(title)}</div><div class="s">{esc(subtitle)}</div></div>'
                f'<div class="chips">{c}</div></div>', unsafe_allow_html=True)

def hero(title: str, text: str):
    st.markdown(f'<div class="hero"><div class="h">{esc(title)}</div><div class="p">{esc(text)}</div></div>', unsafe_allow_html=True)

def kpi_card(label, value, sub="", accent=BLUE, icon="", delta=None, delta_kind="flat", value_html=None, bar=None):
    d = f'<span class="d {delta_kind}">{esc(delta)}</span>' if delta else ""
    v = value_html if value_html is not None else esc(value)
    b = f'<div class="bar"><div style="width:{max(0, min(bar, 1)) * 100:.0f}%"></div></div>' if bar is not None else ""
    st.markdown(f'<div class="kpi" style="--a:{accent}"><div class="top"><span class="l">{esc(label)}</span>'
                f'<span class="ic">{icon}</span></div><div class="v">{v}{d}</div>{b}<div class="s">{esc(sub)}</div></div>',
                unsafe_allow_html=True)

def banner(level: int, title: str, msg: str):
    c = [GREEN, AMBER, RED][level]
    st.markdown(f'<div class="banner" style="--c:{c}"><span class="b">{esc(title)}</span> <span class="m">· {esc(msg)}</span></div>',
                unsafe_allow_html=True)

def pill(text, kind="grey") -> str:
    return f'<span class="pill {kind}">{esc(text)}</span>'

def badge(text, color) -> str:
    return f'<span class="badge" style="background:{color}">{esc(text)}</span>'

def table(headers, rows, aligns=None):
    th = "".join(f"<th>{esc(h)}</th>" for h in headers)
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    st.markdown(f'<table class="t"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>', unsafe_allow_html=True)

def style(c, h=260):
    return (c.properties(height=h, background="transparent")
             .configure_view(stroke=None, fill="transparent")
             .configure_axis(gridColor="#eef1f6", domainColor="#e6eaf2", tickColor="#e6eaf2", labelColor="#64748b",
                             titleColor="#64748b", labelFontSize=11, titleFontSize=11, titleFontWeight=600)
             .configure_legend(labelColor="#475569", labelFontSize=11, symbolType="circle"))

def chart(c, h=260):
    st.altair_chart(style(c, h), width="stretch")

def donut(df: pd.DataFrame, cat: str, val: str, colors: dict, center: str, caption: str = "", h=250):
    d = df[df[val] > 0] if df[val].sum() > 0 else df
    arc = alt.Chart(d).mark_arc(innerRadius=58, outerRadius=88, cornerRadius=3).encode(
        theta=alt.Theta(f"{val}:Q", stack=True),
        color=alt.Color(f"{cat}:N", scale=alt.Scale(domain=list(colors), range=list(colors.values())),
                        legend=alt.Legend(orient="bottom", title=None, columns=2, labelLimit=150)),
        tooltip=[cat, val])
    big = alt.Chart(pd.DataFrame({"t": [center]})).mark_text(fontSize=24, fontWeight=800, color="#0f172a", dy=-4).encode(text="t:N")
    small = alt.Chart(pd.DataFrame({"t": [caption]})).mark_text(fontSize=10, color="#64748b", dy=14).encode(text="t:N")
    chart(arc + big + small, h)
