"""
dashboard_style.py — look and feel of the Streamlit dashboard (app.py)

Trading-terminal theme: dark surfaces, monospace numbers, green / red for
gains / losses, and candlestick graphics drawn here in code (no image files,
so nothing to download and no copyright questions).
"""

from __future__ import annotations

import base64
import html

import numpy as np
import plotly.graph_objects as go

# ---------------------------------------------------------------------
# Palette (validated for colour-blind separation on the dark surface)
# ---------------------------------------------------------------------
BG = "#0B0E14"          # page
PANEL = "#131722"       # cards
BORDER = "#2A2E39"
GRID = "#1E2330"
TEXT = "#D1D4DC"
MUTED = "#7E8494"

UP = "#26A69A"          # gains
DOWN = "#EF5350"        # losses
BLUE = "#3D8BFD"        # ML filter
AMBER = "#D88A1E"       # accent / chosen cut-off
GRAY = "#8B95A5"        # baseline (every signal)
PURPLE = "#B07CE8"      # 4th comparison line (simple rule)

MONO = "'JetBrains Mono', 'SF Mono', Menlo, monospace"
SANS = "'IBM Plex Sans', -apple-system, 'Segoe UI', sans-serif"


def tone(x: float) -> str:
    """CSS class for a signed number."""
    return "up" if x > 0 else "down" if x < 0 else "flat"


# ---------------------------------------------------------------------
# Candlestick artwork: a 20-gap-bar streak above the EMA, then the touch
# ---------------------------------------------------------------------

def candles_svg(width: int = 1400, height: int = 300, n: int = 110, seed: int = 7,
                opacity: float = 1.0, ema: bool = True) -> str:
    rng = np.random.default_rng(seed)
    drift = np.r_[np.full(15, -0.1), np.full(45, 0.55), np.full(12, -0.9), np.full(max(n - 72, 0), 0.25)]
    close = 100 + np.cumsum(drift[:n] + rng.normal(0, 0.9, n))
    open_ = np.r_[close[0] - 0.5, close[:-1]] + rng.normal(0, 0.25, n)
    high = np.maximum(open_, close) + rng.gamma(1.4, 0.45, n)
    low = np.minimum(open_, close) - rng.gamma(1.4, 0.45, n)
    alpha = 2 / 21
    e = np.empty(n)
    e[0] = close[0]
    for i in range(1, n):
        e[i] = alpha * close[i] + (1 - alpha) * e[i - 1]

    lo, hi = low.min(), high.max()
    pad = 14
    y = lambda v: pad + (hi - v) / (hi - lo) * (height - 2 * pad)
    step = width / n
    body = max(step * 0.58, 2)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
             f'viewBox="0 0 {width} {height}" preserveAspectRatio="none" opacity="{opacity}">']
    for i in range(n):
        cx = (i + 0.5) * step
        c = UP if close[i] >= open_[i] else DOWN
        top, bot = y(max(open_[i], close[i])), y(min(open_[i], close[i]))
        parts.append(f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{y(high[i]):.1f}" '
                     f'y2="{y(low[i]):.1f}" stroke="{c}" stroke-width="1.2"/>')
        parts.append(f'<rect x="{cx - body / 2:.1f}" y="{top:.1f}" width="{body:.1f}" '
                     f'height="{max(bot - top, 1.2):.1f}" fill="{c}" rx="1"/>')
    if ema:
        pts = " ".join(f"{(i + 0.5) * step:.1f},{y(v):.1f}" for i, v in enumerate(e))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{AMBER}" stroke-width="2"/>')
    parts.append("</svg>")
    return "".join(parts)


def svg_uri(svg: str) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


# ---------------------------------------------------------------------
# Global CSS
# ---------------------------------------------------------------------

def css() -> str:
    bg_candles = svg_uri(candles_svg(1600, 320, n=140, seed=3, opacity=0.06, ema=False))
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

html, body, .stApp, .stMarkdown, p, li, label, input, textarea, button {{ font-family: {SANS}; }}
.stApp {{
  background-color: {BG};
  background-image:
    linear-gradient(rgba(255,255,255,.022) 1px, transparent 1px),
    linear-gradient(90deg, rgba(255,255,255,.022) 1px, transparent 1px),
    url("{bg_candles}");
  background-size: 48px 48px, 48px 48px, 100% 320px;
  background-position: 0 0, 0 0, bottom center;
  background-repeat: repeat, repeat, no-repeat;
  background-attachment: fixed;
}}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1480px; }}
h1, h2, h3, h4 {{ font-family: {SANS}; letter-spacing: -0.01em; }}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {{ background: #0F131B; border-right: 1px solid {BORDER}; }}
.sb-brand {{ font-family: {MONO}; font-weight: 700; font-size: 1.05rem; color: {TEXT}; letter-spacing: .04em; }}
.sb-brand b {{ color: {AMBER}; }}
.sb-sub {{ font-family: {MONO}; font-size: .7rem; color: {MUTED}; margin-top: 2px; line-height: 1.5; }}
.sb-h {{ font-family: {MONO}; font-size: .68rem; letter-spacing: .14em; color: {MUTED};
         text-transform: uppercase; margin: 18px 0 8px; border-bottom: 1px solid {BORDER}; padding-bottom: 6px; }}
.kv {{ width: 100%; border-collapse: collapse; font-family: {MONO}; font-size: .74rem; }}
.kv td {{ padding: 4px 0; border: none; border-bottom: 1px dashed {GRID}; color: {TEXT}; }}
.kv td:first-child {{ color: {MUTED}; }}
.kv td:last-child {{ text-align: right; }}
.rules {{ font-size: .78rem; color: #B2B5BE; line-height: 1.55; padding-left: 0; list-style: none; margin: 0; }}
.rules li {{ padding: 3px 0 3px 14px; position: relative; margin: 0; }}
.rules li:before {{ content: "›"; position: absolute; left: 0; color: {AMBER}; font-family: {MONO}; }}

/* ---------- top bar & ticker tape ---------- */
.topbar {{ display: flex; justify-content: space-between; align-items: center;
           font-family: {MONO}; font-size: .72rem; color: {MUTED}; letter-spacing: .06em;
           border: 1px solid {BORDER}; border-bottom: none; background: {PANEL};
           padding: 7px 14px; border-radius: 6px 6px 0 0; }}
.topbar .brand {{ color: {TEXT}; font-weight: 700; letter-spacing: .1em; }}
.topbar .brand b {{ color: {AMBER}; }}
.dot {{ display: inline-block; width: 7px; height: 7px; border-radius: 50%; background: {UP};
        margin-right: 6px; box-shadow: 0 0 6px {UP}; }}
.tape {{ overflow: hidden; white-space: nowrap; border: 1px solid {BORDER}; background: #0E121A;
         border-radius: 0 0 6px 6px; padding: 7px 0; margin-bottom: 18px;
         -webkit-mask-image: linear-gradient(90deg, transparent, #000 4%, #000 96%, transparent);
         mask-image: linear-gradient(90deg, transparent, #000 4%, #000 96%, transparent); }}
.tape-track {{ display: inline-flex; animation: tape 120s linear infinite; }}
.tape:hover .tape-track {{ animation-play-state: paused; }}
@keyframes tape {{ from {{ transform: translateX(0); }} to {{ transform: translateX(-50%); }} }}
.tk {{ font-family: {MONO}; font-size: .76rem; padding: 0 18px; border-right: 1px solid {GRID}; color: {TEXT}; }}
.tk .sym {{ font-weight: 700; margin-right: 6px; }}
.tk .meta {{ color: {MUTED}; margin-right: 6px; }}

/* ---------- hero ---------- */
.hero {{ position: relative; border: 1px solid {BORDER}; border-radius: 8px; overflow: hidden;
         background: linear-gradient(90deg, {PANEL} 0%, {PANEL} 40%, rgba(19,23,34,.55) 72%, rgba(19,23,34,.15) 100%),
                     var(--hero-img) right center / 64% 100% no-repeat, {PANEL};
         padding: 26px 30px 24px; margin-bottom: 16px; }}
.hero .eyebrow {{ font-family: {MONO}; font-size: .7rem; letter-spacing: .16em; color: {AMBER}; text-transform: uppercase; }}
.hero h1 {{ font-size: 2.05rem; line-height: 1.15; margin: 8px 0 10px; max-width: 640px; color: #F0F3FA; padding: 0; }}
.hero p {{ color: #B2B5BE; max-width: 600px; font-size: .95rem; margin: 0 0 14px; }}
.chips {{ display: flex; gap: 8px; flex-wrap: wrap; }}
.chip {{ font-family: {MONO}; font-size: .7rem; color: {TEXT}; border: 1px solid {BORDER};
         background: rgba(11,14,20,.75); padding: 3px 9px; border-radius: 3px; letter-spacing: .04em; }}

/* ---------- KPI tiles ---------- */
.kpis {{ display: grid; gap: 10px; margin: 0 0 16px; }}
.kpi {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 6px; padding: 12px 14px 11px;
        position: relative; overflow: hidden; min-width: 0; }}
.kpi:before {{ content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 3px; background: {BORDER}; }}
.kpi.up:before {{ background: {UP}; }} .kpi.down:before {{ background: {DOWN}; }} .kpi.blue:before {{ background: {BLUE}; }}
.kpi .l {{ font-family: {MONO}; font-size: .66rem; letter-spacing: .12em; color: {MUTED}; text-transform: uppercase;
           white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.kpi .vrow {{ display: flex; align-items: baseline; gap: 8px; flex-wrap: wrap; margin-top: 4px; }}
.kpi .v {{ font-family: {MONO}; font-size: 1.55rem; font-weight: 600; color: #F0F3FA; line-height: 1.2;
           border-radius: 3px; padding: 0 2px; margin-left: -2px; }}
.chg {{ font-family: {MONO}; font-size: .68rem; font-weight: 600; padding: 1px 6px; border-radius: 3px;
        white-space: nowrap; background: rgba(139,149,165,.12); color: {MUTED};
        max-width: 100%; overflow: hidden; text-overflow: ellipsis; }}
.topbar .brand {{ white-space: nowrap; }}
.chg.up {{ background: rgba(38,166,154,.14); color: {UP}; }}
.chg.down {{ background: rgba(239,83,80,.14); color: {DOWN}; }}
@keyframes tickUp {{ 0% {{ background: rgba(38,166,154,.45); }} 100% {{ background: transparent; }} }}
@keyframes tickDown {{ 0% {{ background: rgba(239,83,80,.45); }} 100% {{ background: transparent; }} }}
.fl-up {{ animation: tickUp .9s ease-out; }} .fl-down {{ animation: tickDown .9s ease-out; }}
@media (prefers-reduced-motion: reduce) {{ .fl-up, .fl-down {{ animation: none; }} }}

/* ---------- tabular figures everywhere numbers line up ---------- */
.kpi, .tbl, .kv, .tk, .topbar, .ticket, [data-testid="stDataFrame"], .js-plotly-plot {{
  font-variant-numeric: tabular-nums; font-feature-settings: "tnum" 1; }}

/* ---------- order ticket (trade blotter) ---------- */
.ticket {{ display: flex; flex-wrap: wrap; align-items: stretch; gap: 0; background: #0E121A;
           border: 1px solid {BORDER}; border-radius: 6px; margin-bottom: 12px; overflow: hidden; }}
.ticket .side {{ font-family: {MONO}; font-weight: 700; font-size: .8rem; letter-spacing: .08em;
                 display: flex; align-items: center; padding: 0 16px; }}
.side.long {{ background: rgba(38,166,154,.18); color: {UP}; }}
.side.short {{ background: rgba(239,83,80,.18); color: {DOWN}; }}
.ticket .tf {{ padding: 8px 16px; border-left: 1px solid {BORDER}; flex: 1 1 auto; }}
.ticket .tf .l {{ font-family: {MONO}; font-size: .6rem; letter-spacing: .12em; color: {MUTED}; text-transform: uppercase; }}
.ticket .tf .v {{ font-family: {MONO}; font-size: .9rem; font-weight: 600; color: #F0F3FA; white-space: nowrap; }}
.ticket .tf .v.up {{ color: {UP}; }} .ticket .tf .v.down {{ color: {DOWN}; }}

/* ---------- status bar ---------- */
.topbar .stat {{ display: inline-flex; gap: 0; flex-wrap: wrap; }}
.topbar .stat span {{ padding: 0 10px; border-left: 1px solid {BORDER}; }}
.topbar .stat span:first-child {{ border-left: none; }}
.topbar .stat b {{ color: {TEXT}; font-weight: 600; }}
.topbar .stat .ok {{ color: {UP}; }}
.kpi .s {{ font-family: {MONO}; font-size: .72rem; color: {MUTED}; margin-top: 3px; white-space: nowrap;
           overflow: hidden; text-overflow: ellipsis; }}
.up {{ color: {UP}; }} .down {{ color: {DOWN}; }} .flat {{ color: {MUTED}; }}
.kpi .v.up {{ color: {UP}; }} .kpi .v.down {{ color: {DOWN}; }}

/* ---------- panels (st.container(key="panel-...")) ---------- */
[class*="st-key-panel"] {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 6px;
                           padding: 14px 16px 10px; }}
.ph {{ display: flex; align-items: baseline; gap: 10px; border-bottom: 1px solid {BORDER};
       padding-bottom: 8px; margin-bottom: 4px; }}
.ph .code {{ font-family: {MONO}; font-size: .66rem; color: {AMBER}; letter-spacing: .1em; }}
.ph .t {{ font-family: {MONO}; font-size: .8rem; font-weight: 600; letter-spacing: .1em;
          text-transform: uppercase; color: {TEXT}; }}
.ph .n {{ font-size: .76rem; color: {MUTED}; margin-left: auto; text-align: right; }}
.note {{ font-size: .78rem; color: {MUTED}; margin: 2px 0 4px; }}

/* ---------- data table ---------- */
.tbl {{ width: 100%; border-collapse: collapse; font-family: {MONO}; font-size: .76rem; }}
.tbl th, .tbl td {{ white-space: nowrap; }}
.tbl th {{ text-align: right; color: {MUTED}; font-weight: 500; font-size: .64rem; letter-spacing: .1em;
           text-transform: uppercase; padding: 8px 10px; border: none; border-bottom: 1px solid {BORDER}; }}
.tbl td {{ text-align: right; padding: 9px 10px; border: none; border-bottom: 1px solid {GRID}; color: {TEXT}; }}
.tbl th:first-child, .tbl td:first-child {{ text-align: left; }}
.tbl tr:hover td {{ background: rgba(255,255,255,.025); }}
.tbl .grp {{ border-left: 1px solid {BORDER}; }}
.tag {{ font-family: {MONO}; font-size: .6rem; padding: 1px 5px; border-radius: 3px; letter-spacing: .06em; margin-left: 6px; }}
.tag.oos {{ color: {BLUE}; border: 1px solid rgba(61,139,253,.45); }}
.tag.ins {{ color: {MUTED}; border: 1px solid {BORDER}; }}

/* ---------- verdict box ---------- */
.verdict {{ font-size: .84rem; color: #B2B5BE; line-height: 1.55; }}
.verdict .row {{ display: flex; gap: 10px; padding: 9px 0; border-bottom: 1px dashed {GRID}; }}
.verdict .row:last-child {{ border-bottom: none; }}
.verdict .ic {{ font-family: {MONO}; font-weight: 700; width: 16px; flex: none; }}
.verdict b {{ color: {TEXT}; }}

/* ---------- tabs ---------- */
[data-testid="stTab"] {{ padding: 8px 16px !important; }}
[data-testid="stTab"] p {{ font-family: {MONO} !important; font-size: .74rem !important; letter-spacing: .12em;
                           text-transform: uppercase; color: {MUTED}; }}
[data-testid="stTab"][aria-selected="true"] {{ background: {PANEL}; box-shadow: inset 0 -2px 0 {AMBER}; }}
[data-testid="stTab"][aria-selected="true"] p {{ color: {TEXT}; }}
[data-testid="stTab"] p strong {{ color: {AMBER}; font-weight: 700; background: rgba(216,138,30,.12);
                                  border: 1px solid rgba(216,138,30,.35); border-radius: 3px;
                                  padding: 0 5px; margin-right: 6px; }}

/* ---------- widgets ---------- */
[data-testid="stWidgetLabel"] p {{ font-family: {MONO}; font-size: .66rem; letter-spacing: .1em;
                                   text-transform: uppercase; color: {MUTED}; }}
</style>
"""


# ---------------------------------------------------------------------
# HTML building blocks
# ---------------------------------------------------------------------

def topbar(status: list[str]) -> str:
    """Brand on the left, system status fields (real facts about the data and model) on the right."""
    cells = "".join(f"<span>{s}</span>" for s in status)
    return (f'<div class="topbar"><span class="brand"><span class="dot"></span>GAP<b>20</b> // '
            f'SIGNAL TERMINAL</span><span class="stat">{cells}</span></div>')


KEYS_JS = """
<script>
// Keys 1-5 switch tabs (ignored while typing in a box).
const doc = window.parent.document;
if (!doc.__gap20Keys) {
  doc.__gap20Keys = true;
  doc.addEventListener('keydown', e => {
    const tag = (e.target.tagName || '').toLowerCase();
    if (e.metaKey || e.ctrlKey || e.altKey || tag === 'input' || tag === 'textarea' || e.target.isContentEditable) return;
    const n = '12345'.indexOf(e.key);
    if (n < 0) return;
    const tabs = doc.querySelectorAll('[data-testid="stTab"]');
    if (tabs[n]) { tabs[n].click(); e.preventDefault(); }
  });
}
</script>
"""


def ticker_tape(items: list[tuple[str, str, float]]) -> str:
    """items: (symbol, meta, r_multiple). Rendered twice for a seamless loop."""
    cells = "".join(
        f'<span class="tk"><span class="sym">{html.escape(s)}</span><span class="meta">{html.escape(m)}</span>'
        f'<span class="{tone(r)}">{"▲" if r > 0 else "▼" if r < 0 else "■"} {r:+.2f}R</span></span>'
        for s, m, r in items)
    return f'<div class="tape"><div class="tape-track">{cells}{cells}</div></div>'


def hero(eyebrow: str, title: str, body: str, chips: list[str]) -> str:
    img = svg_uri(candles_svg(1100, 300, n=90, seed=11, opacity=0.55))
    chip_html = "".join(f'<span class="chip">{html.escape(c)}</span>' for c in chips)
    return (f'<div class="hero" style="--hero-img: url(\'{img}\')"><div class="eyebrow">{eyebrow}</div>'
            f'<h1>{title}</h1><p>{body}</p><div class="chips">{chip_html}</div></div>')


def delta(x: float, ref: str, unit: str = "R", digits: int = 2) -> tuple[str, str]:
    """Quote-board change badge: ('▲ +0.12R vs every signal', 'up')."""
    r = round(x, digits)
    arrow = "▲" if r > 0 else "▼" if r < 0 else "■"
    return f"{arrow} {x:+.{digits}f}{unit} {ref}", tone(r)


def kpis(items: list[tuple], flash: bool = False) -> str:
    """items: (label, value, sub, tone[, delta]) with tone in up / down / blue / ''.
    delta is an optional (text, tone) pair from delta(), shown as a quote-board change badge.
    flash=True makes values blink green / red when they change (used where a control moves them)."""
    cells = []
    for item in items:
        l, v, s, t = item[:4]
        d = item[4] if len(item) > 4 else None
        vt = t if t in ("up", "down") else ""
        badge = f'<span class="chg {d[1]}">{html.escape(d[0])}</span>' if d else ""
        cells.append(f'<div class="kpi {t}"><div class="l">{l}</div>'
                     f'<div class="vrow"><span class="v {vt}{" fl-" + vt if flash and vt else ""}">{v}</span>'
                     f'{badge}</div><div class="s">{s}</div></div>')
    return (f'<div class="kpis" style="grid-template-columns: repeat({len(items)}, minmax(0, 1fr))">'
            f'{"".join(cells)}</div>')


def ticket(fields: list[tuple[str, str, str]], side: str) -> str:
    """Order-ticket strip above the position chart. fields: (label, value, tone)."""
    pill = f'<span class="side {side}">{"▲ LONG" if side == "long" else "▼ SHORT"}</span>'
    cells = "".join(f'<div class="tf"><div class="l">{l}</div><div class="v {t}">{v}</div></div>'
                    for l, v, t in fields)
    return f'<div class="ticket">{pill}{cells}</div>'


def panel_head(code: str, title: str, note: str = "") -> str:
    return (f'<div class="ph"><span class="code">{code}</span><span class="t">{title}</span>'
            f'<span class="n">{note}</span></div>')


# ---------------------------------------------------------------------
# Plotly theme
# ---------------------------------------------------------------------

def style_fig(fig: go.Figure, height: int = 340, hovermode: str = "closest", yside: str = "right",
              **kw) -> go.Figure:
    kw.setdefault("bargap", 0.25)
    kw.setdefault("margin", dict(l=8, r=8, t=30, b=8))
    fig.update_layout(
        height=height, template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=MONO, size=11, color="#B2B5BE"),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, font=dict(size=11),
                    bgcolor="rgba(0,0,0,0)"),
        hovermode=hovermode,
        hoverlabel=dict(bgcolor="#1C2030", bordercolor=BORDER, font=dict(family=MONO, size=12, color=TEXT)),
        **kw)
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=BORDER, linecolor=BORDER, ticks="outside",
                     tickcolor=BORDER, title_font=dict(size=11, color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=BORDER, linecolor=BORDER, side=yside,
                     title_font=dict(size=11, color=MUTED))
    return fig
