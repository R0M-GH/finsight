"""
FinSight — Financial Document Analyst Agent
============================================
Streamlit UI — three-state machine:
  landing   → hero page with ticker input
  analyzing → single-column step tracker with live output beneath each step
  done      → results page: verdict hero, bull/bear split, trace at bottom

Run with:  streamlit run main.py
"""

import json
import re
import time
import traceback

import streamlit as st
from dotenv import load_dotenv

load_dotenv()


# ── Helpers ───────────────────────────────────────────────────────────────────

def _md(text: str) -> str:
    return text.replace("$", r"\$")

def _strip_md_bold(s: str) -> str:
    return re.sub(r"\*\*(.+?)\*\*", r"\1", s).strip()

def _format_num(val, is_pct: bool = False) -> str:
    if val is None:
        return "—"
    if is_pct:
        return f"{val:.1f}%"
    if abs(val) >= 1_000:
        return f"&#36;{val / 1_000:.1f}B"
    return f"&#36;{val:,.0f}M"

def _typing_brief(text: str) -> str:
    """Typewriter animation for loading-state step text, followed by blinking cursor."""
    chars = max(20, len(text))
    # inline-flex keeps cursor vertically centered with text (fixes vertical-align drift)
    return (
        f'<style>@keyframes _fstype{{from{{max-width:0}}to{{max-width:900px}}}}'
        f'@keyframes _fsblink{{0%,100%{{opacity:1}}50%{{opacity:0}}}}</style>'
        f'<span style="display:inline-flex;align-items:center;gap:5px">'
        f'<span style="overflow:hidden;white-space:nowrap;'
        f'animation:_fstype 0.9s steps({chars},end) both">{text}</span>'
        f'<span style="display:inline-block;width:6px;height:0.8em;background:#a5b4fc;'
        f'border-radius:1px;flex-shrink:0;'
        f'animation:_fsblink 0.8s step-end infinite"></span>'
        f'</span>'
    )


def _bullets_to_html(text: str, accent: str = "#9ca3af") -> str:
    if not text:
        return "<p style='color:#6b7280;font-style:italic;font-size:0.93rem'>None extracted.</p>"
    lines = text.strip().split("\n")
    parts = []
    in_list = False
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if s.startswith("- ") or s.startswith("* "):
            if not in_list:
                parts.append("<ul style='margin:0;padding-left:0;list-style:none'>")
                in_list = True
            item = s[2:].strip()
            item = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", item)
            item = item.replace("$", "&#36;")
            parts.append(
                f"<li style='margin-bottom:11px;display:flex;gap:9px;line-height:1.6;"
                f"font-size:0.93rem;color:#d1d5db'>"
                f"<span style='color:{accent};margin-top:2px;flex-shrink:0'>▸</span>"
                f"<span>{item}</span></li>"
            )
        else:
            if in_list:
                parts.append("</ul>")
                in_list = False
            s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
            s = s.replace("$", "&#36;")
            parts.append(f"<p style='font-size:0.93rem;color:#d1d5db;margin:4px 0'>{s}</p>")
    if in_list:
        parts.append("</ul>")
    return "".join(parts)


# ── Page config ────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="FinSight",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── CSS ───────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
/* ── Hide Streamlit chrome ── */
header[data-testid="stHeader"]  { height:0 !important; min-height:0 !important; visibility:hidden; }
[data-testid="stToolbar"]        { display:none !important; }
[data-testid="stDecoration"]     { display:none !important; }
[data-testid="stStatusWidget"]   { display:none !important; }
#MainMenu, footer                { display:none !important; }

/* ── Prevent grayed-out form during rerun ── */
[data-testid="stForm"] input:disabled,
[data-testid="stForm"] button:disabled,
[data-testid="stForm"] * { opacity: 1 !important; }

/* ── Container ── */
.block-container {
    padding-top: 1.6rem !important;
    padding-bottom: 3rem !important;
    max-width: 1440px !important;
}

/* ── Topbar ── */
.topbar-logo { font-weight: 800; font-size: 1.3rem; letter-spacing: -0.5px; }

/* ── Primary button (Analyze) — site green ── */
[data-testid="stBaseButton-primary"] {
    background: #76b900 !important;
    border-color: #76b900 !important;
    color: #0d0d0d !important;
    font-weight: 700 !important;
}
[data-testid="stBaseButton-primary"]:hover {
    background: #89d400 !important;
    border-color: #89d400 !important;
}

/* ── Compact secondary buttons (info / new analysis) ── */
[data-testid="stBaseButton-secondary"] {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    color: #6b7280 !important;
    font-size: 0.82rem !important;
    border-radius: 6px !important;
    padding: 4px 12px !important;
    white-space: nowrap !important;
    min-height: 0 !important;
    line-height: 1.5 !important;
}
[data-testid="stBaseButton-secondary"]:hover {
    border-color: rgba(255,255,255,0.22) !important;
    color: #9ca3af !important;
    background: rgba(255,255,255,0.07) !important;
}

/* ── Tag chips ── */
.tag {
    font-size: 0.75rem; font-weight: 700; letter-spacing: 1px;
    text-transform: uppercase; padding: 3px 11px; border-radius: 20px;
    display: inline-block;
}
.tag-green { background: rgba(118,185,0,0.18); color: #76b900; }
.tag-gray  { background: rgba(255,255,255,0.06); color: #6b7280; }
.tag-blue  { background: rgba(165,180,252,0.12); color: #a5b4fc; }

/* ── Landing ── */
.hero { text-align: center; padding: 4rem 1rem 2rem; }
.hero-eyebrow {
    font-size: 0.76rem; font-weight: 800; letter-spacing: 4px;
    text-transform: uppercase; color: #76b900; margin-bottom: 1.2rem; display: block;
}
.hero-title {
    font-size: 3.2rem; font-weight: 900; line-height: 1.1;
    color: #ffffff; margin: 0 0 1rem; display: block;
}
.hero-sub {
    color: #6b7280; font-size: 1.07rem;
    max-width: 480px; margin: 0 auto 0; line-height: 1.72; display: block;
}
.hero-tags {
    display: flex; gap: 7px; justify-content: center;
    flex-wrap: wrap; margin-top: 1.6rem;
}

/* ── Analyzing — step rows ── */
.step-row {
    display: flex; align-items: center; gap: 11px;
    padding: 9px 4px; margin-bottom: 0;
    font-size: 1.03rem;
}
.step-done   { color: #4ade80; }
.step-active { color: #a5b4fc; font-weight: 600; }
.step-wait   { color: #2d3748; }
.step-error  { color: #f87171; }

/* ── Pulsing active icon ── */
@keyframes iconPulse { 0%,100%{opacity:1} 50%{opacity:0.3} }
.icon-pulse { animation: iconPulse 1.1s ease-in-out infinite; display:inline-block; }

/* ── Done checkmark bounce ── */
@keyframes checkBounce {
    0%   { transform: scale(1); }
    40%  { transform: scale(1.4); }
    70%  { transform: scale(0.9); }
    100% { transform: scale(1); }
}
.icon-bounce { animation: checkBounce 0.4s ease; display: inline-block; }

/* ── Step output (below each completed step) ── */
@keyframes revealOut {
    from { opacity: 0; transform: translateY(-3px); }
    to   { opacity: 1; transform: translateY(0); }
}
.step-out {
    animation: revealOut 0.4s ease-out forwards;
    margin: 0 0 10px 26px;
    padding: 7px 0 7px 12px;
    border-left: 2px solid rgba(74,222,128,0.2);
    font-size: 0.91rem; color: #9ca3af; line-height: 1.65;
    word-break: break-word;
}
.step-out-reactor {
    border-left-color: rgba(165,180,252,0.25);
}

/* ── Expand button on step outputs ── */
.xp-btn {
    background: none;
    border: 1px solid rgba(165,180,252,0.22);
    color: #4b5563;
    font-size: 0.68rem;
    padding: 2px 8px;
    border-radius: 4px;
    cursor: pointer;
    margin-left: 10px;
    vertical-align: middle;
    transition: color 0.15s, border-color 0.15s;
    font-family: inherit;
    white-space: nowrap;
}
.xp-btn:hover { color: #a5b4fc; border-color: rgba(165,180,252,0.45); }

/* ── Blinking cursor ── */
@keyframes blink { 0%,100%{opacity:1} 50%{opacity:0} }

/* ── Typing text reveal ── */
@keyframes typing { from { max-width: 0; } to { max-width: 800px; } }

/* ── Verdict hero card ── */
.verdict-card { border-radius: 14px; padding: 24px 28px; margin-bottom: 1.2rem; }
.verdict-buy  { background: rgba(34,197,94,0.06);  border: 1px solid rgba(34,197,94,0.18); }
.verdict-sell { background: rgba(239,68,68,0.06);  border: 1px solid rgba(239,68,68,0.18); }
.verdict-hold { background: rgba(245,158,11,0.06); border: 1px solid rgba(245,158,11,0.18); }

/* ── KPI cards ── */
.kpi-row { display: flex; gap: 9px; margin-bottom: 1.4rem; flex-wrap: nowrap; }
.kpi-card {
    flex: 1; background: rgba(255,255,255,0.035);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 10px; padding: 14px 16px; min-width: 0;
}
.kpi-lbl  { font-size: 0.73rem; color: #6b7280; text-transform: uppercase; letter-spacing: 1px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.kpi-val  { font-size: 1.44rem; font-weight: 700; margin-top: 4px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.kpi-dlt  { font-size: 0.81rem; margin-top: 3px; }

/* ── Bull / Bear boxes ── */
.section-eyebrow { font-size: 0.74rem; font-weight: 800; text-transform: uppercase; letter-spacing: 2px; margin-bottom: 13px; }
.bull-eyebrow { color: #4ade80; }
.bear-eyebrow { color: #f87171; }
.bull-box { background: rgba(34,197,94,0.04); border: 1px solid rgba(34,197,94,0.11); border-radius: 10px; padding: 20px 22px; }
.bear-box { background: rgba(239,68,68,0.04); border: 1px solid rgba(239,68,68,0.11); border-radius: 10px; padding: 20px 22px; }

/* ── Exec summary ── */
.exec-summary {
    background: rgba(255,255,255,0.025); border-radius: 8px;
    padding: 16px 20px; color: #c9d0db; line-height: 1.72; font-size: 1.01rem;
    border-left: 3px solid rgba(118,185,0,0.35);
    margin-top: 1.2rem; margin-bottom: 1.4rem;
}

/* ── Metrics table ── */
.mt { width:100%; border-collapse:collapse; }
.mt th { font-size:0.73rem; text-transform:uppercase; letter-spacing:1px; color:#4b5563; padding:0 14px 9px 0; text-align:left; border-bottom:1px solid rgba(255,255,255,0.07); }
.mt td { padding:9px 14px 9px 0; font-size:0.94rem; border-bottom:1px solid rgba(255,255,255,0.04); vertical-align:middle; }

/* ── Misc ── */
hr { border-color: rgba(255,255,255,0.07) !important; margin: 1.2rem 0 !important; }
.footer-text { font-size: 0.72rem; color: #2d3748; text-align: center; margin-top: 1rem; }
</style>
""", unsafe_allow_html=True)


# ── Session state ─────────────────────────────────────────────────────────────

for _k, _v in [
    ("ui_page",     "landing"),
    ("run_ticker",  ""),
    ("final_state", None),
]:
    if _k not in st.session_state:
        st.session_state[_k] = _v


# ── Pipeline step definitions ─────────────────────────────────────────────────

PIPELINE_STEPS = [
    ("retriever", "Fetching SEC Filing"),
    ("scanner",   "Reading Filing"),
    ("planner",   "Planning Investigation"),
    ("extractor", "Extracting Metrics"),
    ("news",      "Fetching News Context"),
    ("reactor",   "Running Analysis"),
    ("thesis",    "Generating Thesis"),
]
_STEP_LABELS = {k: v for k, v in PIPELINE_STEPS}
_STEP_ORDER  = [k for k, _ in PIPELINE_STEPS]


# ── Info dialog ────────────────────────────────────────────────────────────────

@st.dialog("How FinSight Works", width="large")
def _show_info_dialog():
    st.markdown("""
**FinSight** is an autonomous AI agent — not a chatbot.
After you enter a ticker it runs without any further input:

| Step | Node | What it does |
|------|------|-------------|
| 1 | **Retriever** | Fetches latest 10-K / 10-Q from SEC EDGAR |
| 2 | **Scanner** | Quick-reads the filing to extract the headline story |
| 3 | **Planner** | Creates a filing-informed investigation plan |
| 4 | **Extractor** | Pulls structured metrics via EDGAR XBRL + LLM |
| 5 | **News** | Fetches recent headlines — Yahoo Finance + Google News RSS |
| 6 | **Reactor** | Runs 5× ReAct loop — Reason → Act → Observe |
| 7 | **Thesis** | Generates BUY/SELL/HOLD thesis with quarter outlook |

**What makes it agentic:** the Reactor loop runs until *Nemotron 49B itself* decides
it has enough evidence. No follow-up questions needed.

*Data: SEC EDGAR (public domain) · Model: NVIDIA Nemotron Super 49B via OpenRouter · Framework: LangGraph*
    """)


def _render_info_button(key: str):
    if st.button("ⓘ", key=key, help="How FinSight works"):
        _show_info_dialog()


# ── Parsing helpers ───────────────────────────────────────────────────────────

def _parse_thesis(thesis: str) -> dict:
    out = {}

    m = re.search(r"\*\*(BUY|SELL|HOLD)\*\*[^\n]*Confidence:\s*(\d+)", thesis, re.IGNORECASE)
    if m:
        out["verdict"]    = m.group(1).upper()
        out["confidence"] = int(m.group(2))

    m = re.search(r"\*\*Next Quarter Outlook:\*\*\s*(.+?)(?=\n|\Z)", thesis, re.DOTALL)
    if m:
        out["outlook"] = _strip_md_bold(m.group(1).strip().split("\n")[0])

    m = re.search(r"\*\*Price Direction:\*\*\s*(.+?)(?=\n|\Z)", thesis)
    if m:
        out["price_direction"] = _strip_md_bold(m.group(1).strip())

    for key, header in [
        ("executive_summary", "EXECUTIVE SUMMARY"),
        ("bull_case",         "BULL CASE"),
        ("bear_case",         "BEAR CASE"),
        ("key_risks",         "KEY RISKS"),
        ("recommendation",    "RECOMMENDATION"),
    ]:
        m = re.search(
            rf"###\s+{header}\s*\n+(.*?)(?=\n+###|\n+---|\Z)",
            thesis, re.DOTALL | re.IGNORECASE,
        )
        if m:
            out[key] = m.group(1).strip()

    return out


def _trust_score(metrics: dict) -> int:
    keys = ["revenue", "gross_profit", "operating_income", "net_income", "operating_cash_flow"]
    filled = sum(
        1 for k in keys
        if metrics.get(k) and isinstance(metrics[k], dict)
        and metrics[k].get("current") is not None
    )
    return round(filled / len(keys) * 100)


# ── Step row helpers ──────────────────────────────────────────────────────────

def _step_html(label: str, status: str, detail: str = "") -> str:
    """Return the HTML for one step row (rendered into an st.empty)."""
    if status == "done":
        icon_html = '<span class="icon-bounce">✓</span>'
        cls = "step-done"
    elif status == "active":
        icon_html = '<span class="icon-pulse">◎</span>'
        cls = "step-active"
    elif status == "error":
        icon_html = "✗"
        cls = "step-error"
    else:
        icon_html = "○"
        cls = "step-wait"

    det = (
        f'<span style="font-size:0.76rem;opacity:0.45;margin-left:8px">{detail}</span>'
        if detail else ""
    )
    return (
        f'<div class="step-row {cls}">'
        f'<span style="width:16px;text-align:center;flex-shrink:0">{icon_html}</span>'
        f'<span>{label}</span>{det}</div>'
    )


def _set_step(container, label: str, status: str, detail: str = ""):
    container.markdown(_step_html(label, status, detail), unsafe_allow_html=True)


def _step_output_html(brief: str, full: str = None, step_id: str = "", extra_cls: str = "") -> str:
    """
    Step output with optional inline expand/collapse toggle (pure JS, no Streamlit rerun).
    brief  — always visible summary text (HTML-safe content OK)
    full   — raw text to show when expanded; will be HTML-escaped for safe embedding
    step_id — unique suffix for the toggle div id
    """
    expand_html = ""
    if full and full.strip():
        # HTML-escape the full content so it renders as plain text (prevents injection)
        full_safe = (
            full.strip()
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )
        # Use this.nextElementSibling — works inside Streamlit's iframe sandbox
        # (document.getElementById crosses frame boundary and fails)
        expand_html = (
            f'<button class="xp-btn" '
            f'onclick="var d=this.nextElementSibling;'
            f'if(d.style.display===\'none\'){{d.style.display=\'block\';this.textContent=\'↑ collapse\';}}'
            f'else{{d.style.display=\'none\';this.textContent=\'↓ expand\';}}"'
            f'>↓ expand</button>'
            f'<div style="display:none;white-space:pre-wrap;font-family:monospace;'
            f'font-size:0.80rem;color:#6b7280;margin-top:10px;padding:12px 14px;'
            f'background:rgba(0,0,0,0.25);border-radius:6px;max-height:480px;overflow-y:auto;'
            f'line-height:1.6;border:1px solid rgba(255,255,255,0.05)">'
            f'{full_safe}</div>'
        )

    return (
        f'<div class="step-out {extra_cls}">'
        f'{brief}{expand_html}'
        f'</div>'
    )


# ── ReAct step renderer (results page) ───────────────────────────────────────

def _render_react_step(step_text: str):
    tm = re.search(r"NEMOTRON_THINKING_START\n(.*?)\nNEMOTRON_THINKING_END", step_text, re.DOTALL)
    if tm:
        thinking = tm.group(1).strip()
        if thinking:
            with st.expander("🧠 Internal reasoning", expanded=False):
                st.markdown(
                    f"<div style='font-size:0.80rem;color:#4b5563;font-family:monospace;"
                    f"white-space:pre-wrap;line-height:1.5'>{thinking[:2000]}</div>",
                    unsafe_allow_html=True,
                )
        step_text = step_text[tm.end():].strip()

    section, buf = None, []

    def _flush(sec, text):
        if not text:
            return
        if sec == "thought":
            st.markdown(f"🤔 **Thought:** {_md(text)}")
        elif sec == "action":
            clean = re.sub(r"^[`\s]+|[`\s]+$", "", text).strip()
            st.code(clean, language=None)
        elif sec == "observation":
            st.markdown(f"📊 **Observation:** {_md(text)}")

    for raw in step_text.split("\n"):
        line = raw.strip()
        if not line:
            continue
        if "**Thought:**" in line or re.match(r"^Thought\s*:", line, re.IGNORECASE):
            if buf and section:
                _flush(section, " ".join(buf))
            section = "thought"
            text = re.sub(r".*?Thought:\s*\*{0,2}", "", line, 1, re.IGNORECASE)
            text = re.sub(r"^[\*`\s]+|[\*`\s]+$", "", text).strip()
            buf = [text] if text else []
        elif "**Action:**" in line or re.match(r"^Action\s*:", line, re.IGNORECASE):
            if buf and section:
                _flush(section, " ".join(buf))
            section = "action"
            text = re.sub(r".*?Action:\s*`{0,2}\*{0,2}", "", line, 1, re.IGNORECASE)
            text = re.sub(r"^[\*`\s]+|[\*`\s]+$", "", text).strip()
            buf = [text] if text else []
        elif "**Observation:**" in line or re.match(r"^Observation\s*:", line, re.IGNORECASE):
            if buf and section:
                _flush(section, " ".join(buf))
            section = "observation"
            text = re.sub(r".*?Observation:\s*\*{0,2}", "", line, 1, re.IGNORECASE)
            text = re.sub(r"^[\*`\s]+|[\*`\s]+$", "", text).strip()
            buf = [text] if text else []
        elif ("DONE" in line and "Decision" in line) or "✅ DONE" in line:
            if buf and section:
                _flush(section, " ".join(buf))
            buf, section = [], None
            st.success("Decision: DONE — sufficient evidence collected")
        elif "CONTINUE" in line and "Decision" in line:
            if buf and section:
                _flush(section, " ".join(buf))
            buf, section = [], None
        else:
            if section:
                buf.append(line)

    if buf and section:
        _flush(section, " ".join(buf))


# ── KPI cards ─────────────────────────────────────────────────────────────────

def _render_kpi_row(metrics: dict, confidence: int, trust: int):
    cards = [
        {"lbl": "Confidence",   "val": f"{confidence}%", "dlt": "", "vc": "#a5b4fc", "dc": ""},
        {"lbl": "Data Quality", "val": f"{trust}%",       "dlt": "", "vc": "#34d399", "dc": ""},
    ]
    for key, lbl, is_pct in [
        ("revenue",             "Revenue",     False),
        ("gross_margin_pct",    "Gross Margin", True),
        ("operating_income",    "Op. Income",  False),
        ("operating_cash_flow", "Cash Flow",   False),
    ]:
        v = metrics.get(key)
        if v and isinstance(v, dict):
            cur = v.get("current")
            pri = v.get("prior")
            if cur is not None:
                display = _format_num(cur, is_pct)
                if is_pct:
                    dv = (cur - pri) if pri is not None else None
                    dlt = f"{dv:+.1f}pp" if dv is not None else ""
                else:
                    dv = ((cur - pri) / abs(pri) * 100) if pri else None
                    dlt = f"{dv:+.1f}%" if dv is not None else ""
                dc = "#4ade80" if dlt.startswith("+") else "#f87171" if dlt.startswith("-") else "#6b7280"
                cards.append({"lbl": lbl, "val": display, "dlt": dlt, "vc": "#f9fafb", "dc": dc})

    if not cards:
        return

    cols = st.columns(len(cards))
    for col, c in zip(cols, cards):
        with col:
            st.markdown(
                f'<div class="kpi-card">'
                f'<div class="kpi-lbl">{c["lbl"]}</div>'
                f'<div class="kpi-val" style="color:{c["vc"]}">{c["val"]}</div>'
                f'<div class="kpi-dlt" style="color:{c["dc"]}">{c["dlt"]}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: LANDING
# ══════════════════════════════════════════════════════════════════════════════

def _render_landing():
    # Topbar: logo left, info button right
    tl, tr = st.columns([9, 1])
    with tl:
        st.markdown('<span class="topbar-logo">FinSight</span>', unsafe_allow_html=True)
    with tr:
        _render_info_button("info_landing")

    st.markdown('<hr>', unsafe_allow_html=True)

    # Hero — centered
    _, c_hero, _ = st.columns([1, 3, 1])
    with c_hero:
        st.markdown(
            '<div class="hero">'
            '<span class="hero-eyebrow">Powered by NVIDIA Nemotron Super 49B</span>'
            '<span class="hero-title">Institutional-Grade<br>Financial Analysis</span>'
            '<span class="hero-sub">'
            'Enter a ticker and get a structured BUY/SELL/HOLD thesis. '
            'The AI reads actual SEC filings, finds where management claims '
            'conflict with the numbers, and builds a cited research note — '
            'with no further input from you.'
            '</span>'
            '<div class="hero-tags">'
            '<span class="tag tag-green">SEC EDGAR Live</span>'
            '<span class="tag tag-blue">Nemotron 49B</span>'
            '<span class="tag tag-gray">LangGraph Agent</span>'
            '</div>'
            '</div>',
            unsafe_allow_html=True,
        )

    # Centered input — st.form supports Enter-key submission
    _, c, _ = st.columns([1, 2, 1])
    with c:
        with st.form("ticker_form"):
            ticker_raw = st.text_input(
                "Ticker", placeholder="Enter ticker — e.g. NVDA",
                label_visibility="collapsed",
            )
            clicked = st.form_submit_button(
                "Analyze  →", type="primary", use_container_width=True
            )
    ticker = ticker_raw.upper().strip()

    st.markdown(
        '<p class="footer-text">FinSight · NVIDIA GTC 2026 Hackathon · Data: SEC EDGAR (public domain)</p>',
        unsafe_allow_html=True,
    )

    return ticker, clicked


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: ANALYZING
# ══════════════════════════════════════════════════════════════════════════════

def _render_analyzing(ticker: str):
    from agent.graph import create_graph, get_initial_state

    # Topbar with info button (click during streaming is safe — queued until stream ends)
    tl, tr = st.columns([9, 1])
    with tl:
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:12px">'
            f'<span class="topbar-logo">FinSight</span>'
            f'<span style="color:#2d3748;font-size:0.95rem">·</span>'
            f'<span style="color:#6b7280;font-size:0.95rem">Analyzing '
            f'<strong style="color:#76b900">{ticker}</strong></span>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with tr:
        _render_info_button("info_analyzing")
    st.markdown('<hr>', unsafe_allow_html=True)

    # Very wide center column for the step tracker
    _, mc, _ = st.columns([0.3, 9, 0.3])
    with mc:
        st.markdown(
            '<p style="font-size:0.69rem;font-weight:800;text-transform:uppercase;'
            'letter-spacing:3px;color:#374151;margin-bottom:1rem">Pipeline</p>',
            unsafe_allow_html=True,
        )

        # Per-step: one row container + one output container
        step_rows:    dict = {}
        step_outputs: dict = {}
        for node_id, label in PIPELINE_STEPS:
            step_rows[node_id]    = st.empty()
            step_outputs[node_id] = st.empty()
            _set_step(step_rows[node_id], label, "wait")

        timer_el = st.empty()

    # Activate first step
    _set_step(step_rows["retriever"], _STEP_LABELS["retriever"], "active")
    step_outputs["retriever"].markdown(
        _step_output_html(_typing_brief('Connecting to EDGAR API')),
        unsafe_allow_html=True,
    )

    # ── Stream ────────────────────────────────────────────────────────────────
    graph   = create_graph()
    initial = get_initial_state(ticker)
    final   = dict(initial)
    start   = time.time()
    reactor_iter    = 0
    reactor_outputs = []
    reactor_full_steps: list[str] = []
    error_occurred  = False

    try:
        for event in graph.stream(initial, config={"recursion_limit": 50}):
            elapsed = time.time() - start
            with mc:
                timer_el.markdown(
                    f'<p style="font-size:0.76rem;color:#374151;margin:0.3rem 0 0;padding-left:4px">'
                    f'{elapsed:.0f}s elapsed</p>',
                    unsafe_allow_html=True,
                )

            for node_name, updates in event.items():
                for k, v in updates.items():
                    final[k] = v

                label = _STEP_LABELS.get(node_name, node_name)

                # ── Per-node: mark done, write output, advance next ───────────
                if node_name == "retriever":
                    if updates.get("error"):
                        _set_step(step_rows["retriever"], label, "error", "not found")
                        step_outputs["retriever"].empty()
                        with mc:
                            st.error(f"❌ Could not retrieve filing for **{ticker}**. "
                                     f"Try NVDA, AAPL, META, MSFT, or TSLA.")
                        error_occurred = True
                        break
                    company = updates.get("company_name", ticker)
                    ftype   = updates.get("filing_type", "")
                    period  = updates.get("filing_period", "")
                    src     = updates.get("data_source", "EDGAR")
                    _set_step(step_rows["retriever"], label, "done")
                    step_outputs["retriever"].markdown(
                        _step_output_html(
                            f'<strong>{company}</strong> · {ftype} · {period}'
                            f'<span style="color:#4b5563;margin-left:8px">via {src}</span>',
                        ),
                        unsafe_allow_html=True,
                    )
                    time.sleep(0.3)
                    _set_step(step_rows["scanner"], _STEP_LABELS["scanner"], "active")
                    step_outputs["scanner"].markdown(
                        _step_output_html(_typing_brief('Reading filing content')),
                        unsafe_allow_html=True,
                    )

                elif node_name == "scanner":
                    _set_step(step_rows["scanner"], label, "done")
                    s = updates.get("filing_summary", "")
                    brief = s[:300] + ("…" if len(s) > 300 else "") if s else ""
                    step_outputs["scanner"].markdown(
                        _step_output_html(
                            brief,
                            full=s if len(s) > 300 else None,
                            step_id="scanner",
                        ),
                        unsafe_allow_html=True,
                    )
                    time.sleep(0.3)
                    _set_step(step_rows["planner"], _STEP_LABELS["planner"], "active")
                    step_outputs["planner"].markdown(
                        _step_output_html(_typing_brief('Building investigation plan')),
                        unsafe_allow_html=True,
                    )

                elif node_name == "planner":
                    _set_step(step_rows["planner"], label, "done")
                    plan = updates.get("investigation_plan", "")
                    qs = re.findall(r"Q\d:.*", plan)
                    if qs:
                        plan_preview = " · ".join(q[:55] for q in qs[:2]) + (f" +{len(qs)-2} more" if len(qs) > 2 else "")
                    else:
                        plan_preview = plan[:120]
                    step_outputs["planner"].markdown(
                        _step_output_html(
                            plan_preview,
                            full=plan if plan else None,
                            step_id="planner",
                        ),
                        unsafe_allow_html=True,
                    )
                    time.sleep(0.3)
                    _set_step(step_rows["extractor"], _STEP_LABELS["extractor"], "active")
                    step_outputs["extractor"].markdown(
                        _step_output_html(_typing_brief('Fetching XBRL data + extracting metrics')),
                        unsafe_allow_html=True,
                    )

                elif node_name == "extractor":
                    ts = _trust_score(updates.get("extracted_metrics", {}))
                    _set_step(step_rows["extractor"], label, "done", f"quality {ts}%")
                    m = updates.get("extracted_metrics", {})
                    lines = []
                    for mk, ml, ip in [
                        ("revenue",          "Revenue",     False),
                        ("gross_margin_pct", "Gross Margin", True),
                        ("operating_income", "Op. Income",  False),
                    ]:
                        vv = m.get(mk)
                        if vv and isinstance(vv, dict) and vv.get("current") is not None:
                            lines.append(f"<strong>{ml}:</strong> {_format_num(vv['current'], ip)}")
                    summary_text = " &nbsp;·&nbsp; ".join(lines) if lines else f"Data quality: {ts}%"

                    step_outputs["extractor"].markdown(
                        _step_output_html(
                            summary_text,
                            full=json.dumps(m, indent=2) if m else None,
                            step_id="extractor",
                        ),
                        unsafe_allow_html=True,
                    )
                    time.sleep(0.3)
                    _set_step(step_rows["news"], _STEP_LABELS["news"], "active")
                    step_outputs["news"].markdown(
                        _step_output_html(_typing_brief('Scanning Yahoo Finance + Google News RSS')),
                        unsafe_allow_html=True,
                    )

                elif node_name == "news":
                    news_ctx = updates.get("news_context", "")
                    _set_step(step_rows["news"], label, "done")
                    if news_ctx.strip():
                        headline_count = len(re.findall(r"^\d+\.", news_ctx, re.MULTILINE))
                        first_lines = [
                            ln.strip() for ln in news_ctx.split("\n")
                            if re.match(r"^\d+\.", ln.strip())
                        ][:2]
                        brief = f'<strong>{headline_count} headlines</strong> &nbsp;·&nbsp; Yahoo Finance + Google News'
                        if first_lines:
                            brief += (
                                '<div style="margin-top:6px;font-size:0.80rem;color:#6b7280">'
                                + "<br>".join(
                                    '<span style="color:#374151">›</span> '
                                    + re.sub(r"^\d+\.\s*\[[^\]]+\]\s*(?:\[[^\]]*\]\s*)?", "", h)[:90]
                                    for h in first_lines
                                )
                                + "</div>"
                            )
                    else:
                        brief = '<span style="color:#4b5563">No headlines retrieved — continuing without news context</span>'
                    step_outputs["news"].markdown(
                        _step_output_html(brief, full=news_ctx if news_ctx.strip() else None, step_id="news"),
                        unsafe_allow_html=True,
                    )
                    time.sleep(0.3)
                    _set_step(step_rows["reactor"], _STEP_LABELS["reactor"], "active", "0/5")
                    step_outputs["reactor"].markdown(
                        _step_output_html(
                            _typing_brief('Starting ReAct reasoning loop'),
                            extra_cls="step-out-reactor",
                        ),
                        unsafe_allow_html=True,
                    )

                elif node_name == "reactor":
                    reactor_iter += 1
                    _set_step(step_rows["reactor"], label, "active", f"{reactor_iter}/5")
                    steps = updates.get("reasoning_steps", [])
                    if steps:
                        last = steps[-1]
                        reactor_full_steps.append(last)
                        thought_m = re.search(r"🤔 \*\*Thought:\*\* (.+?)(?=\n|$)", last)
                        action_m  = re.search(r"🔧 \*\*Action:\*\* `?(.+?)(?:`|\n|$)", last)
                        # First sentence only (up to first period/question mark)
                        thought_raw = thought_m.group(1) if thought_m else ""
                        thought_1st = re.split(r"[.?!]", thought_raw)[0].strip()
                        if len(thought_1st) > 110:
                            thought_1st = thought_1st[:107] + "…"
                        # Tool name + short arg
                        action_raw = re.sub(r"^[\*`\s]+|[\*`\s]+$", "",
                                            action_m.group(1)) if action_m else ""
                        tool_part, _, arg_part = action_raw.partition("|")
                        tool_label = tool_part.strip()[:30]
                        arg_label  = arg_part.strip()[:60] + ("…" if len(arg_part.strip()) > 60 else "")
                        action_txt = f"{tool_label} | {arg_label}" if arg_label else tool_label

                        row = (
                            f'<div style="display:flex;align-items:baseline;gap:8px;'
                            f'padding:4px 0;border-bottom:1px solid rgba(255,255,255,0.04)">'
                            f'<span style="color:#4b5563;font-size:0.72rem;font-weight:700;'
                            f'text-transform:uppercase;letter-spacing:1px;white-space:nowrap">'
                            f'Step {reactor_iter}</span>'
                            f'<span style="color:#9ca3af;font-size:0.83rem;flex:1;min-width:0;'
                            f'white-space:nowrap;overflow:hidden;text-overflow:ellipsis">'
                            f'{thought_1st}</span>'
                            f'<span style="font-family:monospace;font-size:0.76rem;color:#76b900;'
                            f'background:rgba(118,185,0,0.07);padding:2px 7px;border-radius:3px;'
                            f'white-space:nowrap;flex-shrink:0">{action_txt}</span>'
                            f'</div>'
                        )
                        reactor_outputs.append(row)
                        combined_brief = (
                            '<div style="display:flex;flex-direction:column;gap:2px">'
                            + "".join(reactor_outputs)
                            + "</div>"
                        )
                        combined_full = "\n\n---\n\n".join(reactor_full_steps)
                        step_outputs["reactor"].markdown(
                            _step_output_html(
                                combined_brief,
                                full=combined_full,
                                step_id="reactor",
                                extra_cls="step-out-reactor",
                            ),
                            unsafe_allow_html=True,
                        )

                elif node_name == "thesis":
                    _set_step(step_rows["reactor"], _STEP_LABELS["reactor"], "done",
                               f"{reactor_iter} steps")
                    _set_step(step_rows["thesis"], label, "done")
                    thesis_text = updates.get("thesis", "")
                    vm = re.search(r"\*\*(BUY|SELL|HOLD)\*\*", thesis_text, re.IGNORECASE)
                    verdict_preview = vm.group(1) if vm else "Complete"
                    vc = {"BUY": "#4ade80", "SELL": "#f87171", "HOLD": "#fbbf24"}.get(
                        verdict_preview.upper(), "#9ca3af"
                    )
                    step_outputs["thesis"].markdown(
                        _step_output_html(
                            f'Recommendation: <strong style="color:{vc}">{verdict_preview}</strong>',
                            full=thesis_text if thesis_text else None,
                            step_id="thesis",
                        ),
                        unsafe_allow_html=True,
                    )

            if error_occurred:
                break

    except Exception as e:
        with mc:
            st.error(f"Analysis error: {e}")
            with st.expander("Full traceback"):
                st.code(traceback.format_exc())

    if error_occurred:
        time.sleep(1.5)
        st.session_state.ui_page = "landing"
        st.rerun()
        return

    elapsed = time.time() - start
    with mc:
        timer_el.markdown(
            f'<p style="font-size:0.80rem;color:#4ade80;margin:0.5rem 0 0;padding-left:4px">'
            f'✓ Done in {elapsed:.0f}s</p>',
            unsafe_allow_html=True,
        )

    time.sleep(0.5)
    st.session_state.final_state = final
    st.session_state.ui_page = "done"
    st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: RESULTS
# ══════════════════════════════════════════════════════════════════════════════

def _render_results(final: dict, ticker: str):
    thesis      = final.get("thesis", "")
    metrics     = final.get("extracted_metrics", {})
    company     = final.get("company_name", ticker)
    filing_type = final.get("filing_type", "10-K")
    period      = final.get("filing_period", "")
    steps       = final.get("reasoning_steps", [])
    flags       = final.get("flags", [])
    plan        = final.get("investigation_plan", "")
    summary     = final.get("filing_summary", "")

    parsed       = _parse_thesis(thesis)
    verdict      = parsed.get("verdict", "HOLD")
    confidence   = parsed.get("confidence", 0)
    outlook      = parsed.get("outlook", "")
    price_dir    = parsed.get("price_direction", "")
    exec_summary = parsed.get("executive_summary", "")
    bull_case    = parsed.get("bull_case", "")
    bear_case    = parsed.get("bear_case", "")
    key_risks    = parsed.get("key_risks", "")
    ts           = _trust_score(metrics)

    v_css   = {"BUY": "verdict-buy",  "SELL": "verdict-sell",  "HOLD": "verdict-hold"}.get(verdict, "verdict-hold")
    v_color = {"BUY": "#4ade80",      "SELL": "#f87171",       "HOLD": "#fbbf24"}.get(verdict, "#fbbf24")
    v_arrow = {"BUY": "↑",            "SELL": "↓",             "HOLD": "→"}.get(verdict, "→")

    # ── Topbar ────────────────────────────────────────────────────────────────
    tl, tr1, tr2 = st.columns([8, 1, 1])
    with tl:
        st.markdown(
            f'<span class="topbar-logo">FinSight</span>'
            f'<span style="color:#2d3748;margin:0 8px">·</span>'
            f'<span style="color:#6b7280;font-size:0.9rem">'
            f'{company} · {filing_type} · {period}</span>',
            unsafe_allow_html=True,
        )
    with tr1:
        _render_info_button("info_results")
    with tr2:
        if st.button("← New", key="nav_new"):
            st.session_state.ui_page = "landing"
            st.session_state.final_state = None
            st.rerun()

    st.markdown('<hr>', unsafe_allow_html=True)

    # ── Verdict hero ──────────────────────────────────────────────────────────
    bottom_row = ""
    if outlook or price_dir:
        od_html = (
            f'<div style="flex:1">'
            f'<div style="font-size:0.65rem;font-weight:800;text-transform:uppercase;'
            f'letter-spacing:2px;color:#4b5563;margin-bottom:4px">Next Quarter Outlook</div>'
            f'<div style="font-size:0.93rem;color:#d1d5db;line-height:1.55">'
            f'{outlook.replace("$","&#36;")}</div></div>'
        ) if outlook else ""
        pd_html = (
            f'<div style="flex-shrink:0;max-width:280px">'
            f'<div style="font-size:0.65rem;font-weight:800;text-transform:uppercase;'
            f'letter-spacing:2px;color:#4b5563;margin-bottom:4px">Price Direction</div>'
            f'<div style="font-size:0.93rem;color:{v_color};line-height:1.45">'
            f'{price_dir.replace("$","&#36;")}</div></div>'
        ) if price_dir else ""
        bottom_row = (
            f'<div style="display:flex;gap:24px;align-items:flex-start;flex-wrap:wrap;'
            f'margin-top:16px;padding-top:16px;border-top:1px solid rgba(255,255,255,0.06)">'
            f'{od_html}{pd_html}</div>'
        )

    st.markdown(
        f'<div class="verdict-card {v_css}">'
        f'  <div style="display:flex;align-items:center;gap:20px;flex-wrap:wrap">'
        f'    <div style="display:flex;align-items:center;gap:16px;flex:1;min-width:200px">'
        f'      <div style="width:56px;height:56px;border-radius:50%;flex-shrink:0;'
        f'           background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.08);'
        f'           display:flex;align-items:center;justify-content:center;'
        f'           font-size:1.55rem;font-weight:900;color:{v_color}">{v_arrow}</div>'
        f'      <div style="min-width:0">'
        f'        <div style="font-size:0.65rem;font-weight:800;text-transform:uppercase;'
        f'             letter-spacing:2.5px;color:#4b5563;margin-bottom:3px">Recommendation</div>'
        f'        <div style="font-size:2.2rem;font-weight:900;color:{v_color};'
        f'             line-height:1;letter-spacing:1px;white-space:nowrap">{verdict}</div>'
        f'      </div>'
        f'    </div>'
        f'    <div style="flex-shrink:0;text-align:right">'
        f'      <div style="font-size:0.65rem;font-weight:800;text-transform:uppercase;'
        f'           letter-spacing:2.5px;color:#4b5563;margin-bottom:3px">Confidence</div>'
        f'      <div style="font-size:2.2rem;font-weight:800;line-height:1;white-space:nowrap">{confidence}%</div>'
        f'    </div>'
        f'  </div>'
        f'  {bottom_row}'
        f'</div>',
        unsafe_allow_html=True,
    )

    # ── KPI cards ─────────────────────────────────────────────────────────────
    _render_kpi_row(metrics, confidence, ts)

    # ── Executive Summary ─────────────────────────────────────────────────────
    if exec_summary:
        st.markdown(
            f'<div class="exec-summary">{exec_summary.replace("$","&#36;")}</div>',
            unsafe_allow_html=True,
        )

    # ── Bull / Bear side by side ──────────────────────────────────────────────
    bull_col, bear_col = st.columns(2, gap="medium")
    with bull_col:
        st.markdown(
            f'<div class="bull-box">'
            f'<div class="section-eyebrow bull-eyebrow">▲ Bull Case</div>'
            f'{_bullets_to_html(bull_case, "#4ade80")}'
            f'</div>',
            unsafe_allow_html=True,
        )
    with bear_col:
        st.markdown(
            f'<div class="bear-box">'
            f'<div class="section-eyebrow bear-eyebrow">▼ Bear Case</div>'
            f'{_bullets_to_html(bear_case, "#f87171")}'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("")

    # ── Flags + Risks row ─────────────────────────────────────────────────────
    r1, r2 = st.columns(2, gap="medium")
    with r1:
        label = f"🚩 {len(flags)} Signals Flagged" if flags else "🚩 Signals"
        with st.expander(label, expanded=False):
            if flags:
                for flag in flags:
                    fl = flag.lower()
                    if any(w in fl for w in ["🚨", "red flag", "warning", "risk", "decline", "pressure", "tension", "bear"]):
                        st.error(_md(flag))
                    elif any(w in fl for w in ["✅", "positive", "growth", "strong", "beat", "record", "aligned"]):
                        st.success(_md(flag))
                    else:
                        st.warning(_md(flag))
            else:
                st.caption("No anomalies flagged during analysis.")
    with r2:
        if key_risks:
            with st.expander("⚠️ Key Risks", expanded=False):
                st.markdown(_md(key_risks))

    with st.expander("📊 Full Financial Metrics", expanded=False):
        _render_metrics_detail(metrics)

    col_dl, _ = st.columns([1, 3])
    with col_dl:
        st.download_button(
            "⬇ Download Thesis (.md)",
            data=thesis,
            file_name=f"finsight_{ticker.lower()}_thesis.md",
            mime="text/markdown",
        )

    # ── Agent trace ───────────────────────────────────────────────────────────
    st.markdown('<hr>', unsafe_allow_html=True)
    st.markdown(
        '<p style="font-size:0.69rem;font-weight:800;text-transform:uppercase;'
        'letter-spacing:2.5px;color:#2d3748;margin-bottom:0.3rem">Agent Investigation Trace</p>'
        '<p style="font-size:0.84rem;color:#374151;margin-bottom:1rem">'
        'Full step-by-step reasoning chain from the investigation.</p>',
        unsafe_allow_html=True,
    )

    if summary:
        with st.expander("📰 Filing Headline (Scanner)", expanded=False):
            st.info(_md(summary))
    news_ctx = final.get("news_context", "")
    if news_ctx:
        headline_count = len(re.findall(r"^\d+\.", news_ctx, re.MULTILINE))
        with st.expander(f"📡 News Context ({headline_count} headlines)", expanded=False):
            st.markdown(_md(news_ctx))
    if plan:
        with st.expander("📋 Investigation Plan (Planner)", expanded=False):
            st.markdown(_md(plan))

    for i, step_text in enumerate(steps):
        action_m = re.search(r"🔧 \*\*Action:\*\* `?([^`\n]{5,60})", step_text)
        step_label = action_m.group(1)[:55] + "…" if action_m else f"ReAct Step {i + 1}"
        with st.expander(f"Step {i + 1} — {step_label}", expanded=False):
            _render_react_step(step_text)

    st.markdown(
        f'<p class="footer-text">FinSight · NVIDIA GTC 2026 Hackathon · '
        f'Nemotron Super 49B via OpenRouter · Data: SEC EDGAR · '
        f'{len(steps)} ReAct steps · Framework: LangGraph</p>',
        unsafe_allow_html=True,
    )


def _render_metrics_detail(metrics: dict):
    if not metrics or metrics.get("parse_error"):
        st.caption("Metrics unavailable — XBRL may not yet be published for this filing.")
        return

    num_fields = [
        ("revenue",              "Revenue"),
        ("gross_profit",         "Gross Profit"),
        ("gross_margin_pct",     "Gross Margin %"),
        ("operating_income",     "Operating Income"),
        ("operating_margin_pct", "Operating Margin %"),
        ("net_income",           "Net Income"),
        ("operating_cash_flow",  "Operating Cash Flow"),
        ("capex",                "Capex"),
    ]
    rows = ""
    for key, label in num_fields:
        val = metrics.get(key)
        if val and isinstance(val, dict) and val.get("current") is not None:
            cur    = val["current"]
            pri    = val.get("prior")
            is_pct = "pct" in key
            cf     = _format_num(cur, is_pct)
            pf     = _format_num(pri, is_pct) if pri is not None else "—"
            if pri and pri != 0:
                delta = f"{cur - pri:+.1f}pp" if is_pct else f"{(cur - pri) / abs(pri) * 100:+.1f}%"
            else:
                delta = ""
            dc = "#4ade80" if delta.startswith("+") else "#f87171" if delta.startswith("-") else "#6b7280"
            rows += (
                f'<tr>'
                f'<td style="color:#9ca3af">{label}</td>'
                f'<td style="font-weight:600;padding-left:16px">{cf}</td>'
                f'<td style="color:#6b7280;padding-left:16px">{pf}</td>'
                f'<td style="color:{dc};padding-left:16px">{delta}</td>'
                f'</tr>'
            )

    if rows:
        st.markdown(
            f'<table class="mt">'
            f'<thead><tr>'
            f'<th>Metric</th><th style="padding-left:16px">Current</th>'
            f'<th style="padding-left:16px">Prior Year</th><th style="padding-left:16px">YoY</th>'
            f'</tr></thead><tbody>{rows}</tbody></table>',
            unsafe_allow_html=True,
        )
    else:
        st.caption("No numeric metrics extracted.")

    for key, label in [
        ("forward_guidance",          "Forward Guidance"),
        ("management_bullish_claims", "Management Claims"),
        ("key_risk_factors",          "Risk Factors"),
    ]:
        items = metrics.get(key, [])
        if items:
            st.markdown(f"**{label}**")
            for item in items[:4]:
                st.markdown(f"- {_md(str(item))}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN ROUTER
# ══════════════════════════════════════════════════════════════════════════════

page = st.session_state.ui_page

if page == "landing":
    # Wrap landing in a container so we can clear it instantly on submit
    _page = st.empty()
    with _page.container():
        ticker, clicked = _render_landing()
    if clicked and ticker:
        _page.empty()                             # clear landing content immediately
        st.session_state.run_ticker = ticker
        st.session_state.ui_page = "analyzing"
        _render_analyzing(ticker)                 # run directly — no extra rerun flash
    elif clicked:
        with _page.container():
            _, c, _ = st.columns([1, 2, 1])
            with c:
                st.warning("Enter a ticker symbol first — e.g. NVDA")

elif page == "analyzing":
    _render_analyzing(st.session_state.run_ticker)

elif page == "done":
    if st.session_state.final_state:
        _render_results(st.session_state.final_state, st.session_state.run_ticker)
    else:
        st.session_state.ui_page = "landing"
        st.rerun()
