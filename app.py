"""
app.py — interactive dashboard for the 20-gap-bar study

Run from the repository root:
    streamlit run app.py

Everything here is computed live from the files already in the repository
(trades_final.parquet, selection.json, model_a.joblib, models/model_summary.json)
with the same functions the notebooks use, so the numbers match notebooks 09 – 11.
Nothing here changes any frozen choice. The look and feel lives in dashboard_style.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from plotly.subplots import make_subplots
from sklearn.metrics import roc_auc_score, roc_curve

import importlib

import dashboard_style as ds
import ml

# Streamlit Cloud keeps imported modules between reruns, so after a git push the new app.py can run
# against an old dashboard_style. Reloading it (cheap: no data) keeps the two in step.
ds = importlib.reload(ds)
from dashboard_style import AMBER, BLUE, BORDER, DOWN, GRAY, MUTED, PURPLE, UP
from features import FEATURE_COLS

ROOT = Path(__file__).resolve().parent
PERIODS = ["Train", "Validation", "Test"]
PERIOD_RANGES = {
    "Train": ("2021-01-01", "2024-07-01"),
    "Validation": ("2024-07-01", "2025-07-01"),
    "Test": ("2025-07-01", "2026-12-01"),
}
PERIOD_FILL = {"Train": "rgba(139,149,165,0.05)", "Validation": "rgba(61,139,253,0.07)",
               "Test": "rgba(216,138,30,0.07)"}
CHART_CONFIG = {"displayModeBar": False}

st.set_page_config(page_title="GAP20 · Signal Terminal", page_icon="📈", layout="wide")
st.markdown(ds.css(), unsafe_allow_html=True)


# =====================================================================
# Data (cached: loaded and scored once per session)
# =====================================================================

@st.cache_data
def load_data():
    dataset = pd.read_parquet(ROOT / "data/processed/trades_final.parquet")
    sel = json.loads((ROOT / "selection.json").read_text())
    summary = json.loads((ROOT / "models/model_summary.json").read_text())

    model_a = joblib.load(ROOT / "model_a.joblib")
    train, val, test = ml.time_split(dataset)
    parts = []
    for name, part in zip(PERIODS, [train, val, test]):
        scored = ml.add_scores(part, model_a)
        scored["period"] = name
        parts.append(scored)
    trades = pd.concat(parts, ignore_index=True)
    trades["kept"] = trades[sel["rule_a"]] >= sel["threshold_a"]
    trades["year"] = trades["signal_date"].dt.year
    return dataset, trades, sel, summary


@st.cache_data
def importance() -> pd.Series:
    """Permutation importance of model A on validation (same method as notebook 09)."""
    _, trades, *_ = load_data()
    model_a = joblib.load(ROOT / "model_a.joblib")
    val = trades[trades["period"] == "Validation"]
    return ml.feature_importance(model_a, val, n_repeats=10, method="A")


@st.cache_data
def lift_ci(period: str, threshold: float, n_boot: int = 2000) -> pd.Series:
    _, trades, sel, _ = load_data()
    t = trades[trades["period"] == period]
    return ml.bootstrap_lift(t, sel["rule_a"], threshold, n_boot=n_boot)


@st.cache_data
def roc_data(period: str) -> dict:
    """ROC curve of each tuned classifier (notebook 09, figures_final/val_roc_calibration.png)."""
    _, trades, *_ = load_data()
    t = trades[trades["period"] == period]
    out = {}
    for name in ["logistic", "random_forest", "gradient_boosting"]:
        p = ml.predict_p(joblib.load(ROOT / f"models/{name}.joblib"), t)
        fpr, tpr, _ = roc_curve(t["label"], p)
        out[name] = (fpr, tpr, roc_auc_score(t["label"], p))
    return out


@st.cache_data
def test_methods() -> dict:
    """The four ways of picking test trades compared in notebook 10 (figures_final/test_equity.png)."""
    _, trades, sel, _ = load_data()
    test = trades[trades["period"] == "Test"]
    tb = ml.add_pred_r(test, joblib.load(ROOT / "model_b.joblib"))
    return {
        "Every signal": test,
        "Method A · classifier + EV": test[test["kept"]],
        "Method B · predicted R": tb[tb["pred_r"] >= sel["threshold_b"]],
        "Simple rule · planned R:R": test[test[sel["rule_rr"]] >= sel["threshold_rr"]],
    }


@st.cache_data
def rule_tables(period: str) -> dict:
    """Threshold tables for the p and EV rules (notebook 09, figures_final/val_rule_comparison.png)."""
    _, trades, *_ = load_data()
    t = trades[trades["period"] == period]
    return {rule: ml.threshold_table(t, rule) for rule in ["p", "ev"]}


@st.cache_data
def mean_ci(period: str) -> pd.Series:
    _, trades, *_ = load_data()
    return ml.mean_r_ci(trades.loc[trades["period"] == period, "r_multiple"], n_boot=10000)


dataset, trades, sel, summary = load_data()


# =====================================================================
# Helpers
# =====================================================================

def fmt_r(x: float) -> str:
    return f"{x:+.2f}R"


def html(s: str) -> None:
    st.markdown(s, unsafe_allow_html=True)


def chart(fig: go.Figure) -> None:
    st.plotly_chart(fig, use_container_width=True, config=CHART_CONFIG)


def r_tone(x: float) -> str:
    return ds.tone(round(x, 2))


def equity_fig(groups: dict, shade_periods: bool = True, height: int = 360) -> go.Figure:
    """Cumulative R by exit date for several sets of trades."""
    fig = go.Figure()
    if shade_periods:
        for p, (a, b) in PERIOD_RANGES.items():
            fig.add_vrect(x0=a, x1=b, fillcolor=PERIOD_FILL[p], line_width=0, layer="below",
                          annotation_text=p.upper(), annotation_position="top left",
                          annotation_font=dict(color=MUTED, size=10))
    for (label, t), color in zip(groups.items(), [GRAY, BLUE, AMBER]):
        t = t.sort_values("exit_date")
        eq = t["r_multiple"].cumsum()
        fig.add_trace(go.Scatter(x=t["exit_date"], y=eq, mode="lines", name=f"{label} · {len(t)} trades",
                                 line=dict(color=color, width=2),
                                 hovertemplate=f"{label}: %{{y:+.1f}}R<extra></extra>"))
        if len(t):
            fig.add_annotation(x=t["exit_date"].iloc[-1], y=eq.iloc[-1], text=f"{eq.iloc[-1]:+.0f}R",
                               showarrow=False, xanchor="left", xshift=6,
                               font=dict(color=color, size=11), bgcolor="#131722")
    fig.add_hline(y=0, line_color=BORDER, line_width=1)
    fig.update_yaxes(title="Cumulative R", ticksuffix="R")
    if not shade_periods:   # a single period is short: no range buttons, legend gets the full row
        return ds.style_fig(fig, height=height, hovermode="x unified")
    fig.update_xaxes(rangeselector=dict(
        buttons=[dict(count=6, label="6M", step="month", stepmode="backward"),
                 dict(count=1, label="1Y", step="year", stepmode="backward"),
                 dict(count=3, label="3Y", step="year", stepmode="backward"),
                 dict(step="all", label="ALL")],
        bgcolor="#1C2030", activecolor="#2A2E39", font=dict(color="#D1D4DC", size=10),
        x=1, xanchor="right", y=1.02, yanchor="bottom"))
    return ds.style_fig(fig, height=height, hovermode="x unified")


def signed_bars(x, y, n=None, horizontal=False, text=None) -> go.Bar:
    colors = [UP if v >= 0 else DOWN for v in y]
    hover = "%{x}: %{y:+.3f}R" if not horizontal else "%{y}: %{x:+.3f}R"
    if n is not None:
        hover += ", n=%{customdata}"
    kw = dict(y=x, x=y, orientation="h") if horizontal else dict(x=x, y=y)
    return go.Bar(**kw, marker=dict(color=colors, cornerradius=3), customdata=n, text=text,
                  textposition="outside", cliponaxis=False, hovertemplate=hover + "<extra></extra>")


def bucket_fig(t: pd.DataFrame, col: str, bins: int) -> go.Figure:
    """Average R by equal-size score groups (same idea as ml_plots.plot_score_buckets)."""
    q = pd.qcut(t[col].rank(method="first"), bins, labels=[f"Q{i+1}" for i in range(bins)])
    g = t.groupby(q, observed=True).agg(avg_r=("r_multiple", "mean"), n=("r_multiple", "size"),
                                        win=("label", "mean"))
    fig = go.Figure(signed_bars(g.index.astype(str), g["avg_r"], g["n"],
                                text=[f"{r:+.2f}R · {w:.0%}" for r, w in zip(g["avg_r"], g["win"])]))
    fig.add_hline(y=t["r_multiple"].mean(), line_dash="dash", line_color=GRAY)
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color=GRAY, dash="dash"),
                             name=f"every signal {t['r_multiple'].mean():+.2f}R"))
    fig.update_traces(showlegend=False, selector=dict(type="bar"))
    fig.add_hline(y=0, line_color=BORDER)
    lo, hi = min(g["avg_r"].min(), 0), max(g["avg_r"].max(), 0)
    pad = (hi - lo) * 0.3 + 0.02
    fig.update_xaxes(title=f"Q1 = lowest {col} → Q{bins} = highest · n ≈ {int(g['n'].mean())} each")
    fig.update_yaxes(title="Avg R per trade", range=[lo - pad, hi + pad])
    return ds.style_fig(fig, height=340)


# =====================================================================
# Sidebar
# =====================================================================

with st.sidebar:
    html('<div class="sb-brand">GAP<b>20</b> // TERMINAL</div>'
         '<div class="sb-sub">BANA 212 · GROUP B2<br>Ning Zhu · Eli Zhou · Rachel Zeh · Miqdad Ali Khan</div>')
    html('<div class="sb-h">Frozen parameters</div>'
         '<table class="kv">'
         '<tr><td>MODEL</td><td>GradBoost</td></tr>'
         f'<tr><td>LR / DEPTH / N</td><td>{sel["params_a"]["model__learning_rate"]} / '
         f'{sel["params_a"]["model__max_depth"]} / {sel["params_a"]["model__n_estimators"]}</td></tr>'
         f'<tr><td>RULE</td><td>{sel["rule_a"].upper()}</td></tr>'
         f'<tr><td>CUT-OFF</td><td class="up">≥ {sel["threshold_a"]:.3f}</td></tr>'
         '<tr><td>KEEP</td><td>top 50% (val)</td></tr>'
         '<tr><td>COSTS</td><td>0.10% / RT</td></tr>'
         '</table>')
    html('<div class="sb-h">Setup rules</div>'
         '<ul class="rules">'
         '<li><b>Signal:</b> ≥ 20 bars fully above (below) EMA20, then the first touch</li>'
         '<li><b>Entry:</b> stop order 1¢ beyond signal bar, valid 3 sessions</li>'
         '<li><b>Stop:</b> 1¢ beyond the other end of the signal bar</li>'
         '<li><b>Target:</b> the streak extreme · time exit day 15</li>'
         '<li><b>R</b> = P&amp;L ÷ planned risk</li>'
         '</ul>')
    html('<div class="sb-h">Split</div>'
         '<table class="kv">'
         '<tr><td>TRAIN</td><td>2021-01 → 2024-06</td></tr>'
         '<tr><td>VALIDATION</td><td>2024-07 → 2025-06</td></tr>'
         '<tr><td>TEST</td><td>2025-07 → 2026-11</td></tr>'
         '</table>')


# =====================================================================
# Top bar + ticker tape (latest test-period trades)
# =====================================================================

last_date = dataset["signal_date"].max()
html(ds.topbar([
    f"S&amp;P 500 · <b>{dataset['ticker'].nunique()}</b> TICKERS · 1D",
    f"DATA AS OF <b>{last_date:%Y-%m-%d}</b>",
    f"<b>{len(trades):,}</b> TRADES",
    f"MODEL <b>GB</b> · EV ≥ <b>{sel['threshold_a']:.3f}</b>",
    '<span class="ok">● FROZEN</span>',
]))
recent = trades.sort_values("exit_date", ascending=False).head(40)
html(ds.ticker_tape([(r.ticker, f"{'L' if r.direction == 'long' else 'S'} {r.exit_reason.upper()}",
                      r.r_multiple) for r in recent.itertuples()]))

tab_over, tab_explore, tab_model, tab_sim, tab_trades = st.tabs(
    ["**F1** Overview", "**F2** Screener", "**F3** Model", "**F4** Threshold sim", "**F5** Blotter"])
components.html(ds.KEYS_JS, height=0)


# =====================================================================
# 1. Overview
# =====================================================================

with tab_over:
    html(ds.hero(
        "Backtest report · Al Brooks · 20 gap bars",
        "Can machine learning filter a price-action setup?",
        "A model trained only on what is known at the signal close ranks signals better than chance "
        "— but on the untouched test period that ranking did not turn into profit.",
        ["414 S&P 500 STOCKS", "2021 → 2026-11", "DAILY BARS", "2,645 TRADES", "GRADIENT BOOSTING"]))

    test = trades[trades["period"] == "Test"]
    test_ci = mean_ci("Test")
    test_lift = lift_ci("Test", sel["threshold_a"], n_boot=10000)
    filt_r = test.loc[test["kept"], "r_multiple"].mean()
    val_auc = summary["gradient_boosting"]["val_auc"]
    html(ds.kpis([
        ("Setups found", f"{len(dataset):,}", f"{(dataset['status'] == 'filled').sum():,} filled", ""),
        ("Validation AUC", f"{val_auc:.3f}", "0.500 = coin flip", "blue",
         ds.delta(val_auc - 0.5, "vs coin flip", unit="", digits=3)),
        ("Test · every signal", fmt_r(test["r_multiple"].mean()),
         f"95% CI [{test_ci['ci_low']:+.2f}, {test_ci['ci_high']:+.2f}]", r_tone(test["r_multiple"].mean())),
        ("Test · ML filter", fmt_r(filt_r), f"{test['kept'].sum()} of {len(test)} trades kept", r_tone(filt_r),
         ds.delta(filt_r - test["r_multiple"].mean(), "vs all")),
        ("Test lift", fmt_r(test_lift["lift_mean_r"]),
         f"95% CI [{test_lift['ci_low']:+.2f}, {test_lift['ci_high']:+.2f}]", r_tone(test_lift["lift_mean_r"])),
    ]))

    with st.container(key="panel-equity"):
        html(ds.panel_head("01", "Equity curve", "cumulative R by exit date · 1R risked per trade"))
        chart(equity_fig({"Every signal": trades, "ML filter": trades[trades["kept"]]}, height=380))
        html('<div class="note">Train-period scores are in-sample (the model was fit on those trades). '
             'Only validation and test are honest out-of-sample views.</div>')

    st.write("")
    with st.container(key="panel-methods"):
        html(ds.panel_head("02", "Test period · four ways to pick trades",
                           "notebook 10 · figures_final/test_equity.png"))
        methods = test_methods()
        fig = go.Figure()
        styles = [(GRAY, "solid", 2), (BLUE, "solid", 2.2), (AMBER, "dash", 2), (PURPLE, "solid", 2)]
        for (label, mt), (color, dash, w) in zip(methods.items(), styles):
            mt = mt.sort_values("exit_date")
            eq = mt["r_multiple"].cumsum()
            fig.add_trace(go.Scatter(
                x=mt["exit_date"], y=eq, mode="lines", line=dict(color=color, width=w, dash=dash),
                name=f"{label} · {len(mt)} trades · {mt['r_multiple'].mean():+.2f}R",
                hovertemplate=f"{label}: %{{y:+.1f}}R<extra></extra>"))
            fig.add_annotation(x=mt["exit_date"].iloc[-1], y=eq.iloc[-1], text=f"{eq.iloc[-1]:+.0f}R",
                               showarrow=False, xanchor="left", xshift=6, font=dict(color=color, size=11),
                               bgcolor="#131722")
        fig.add_hline(y=0, line_color=BORDER)
        fig.update_yaxes(title="Cumulative R", ticksuffix="R")
        ds.style_fig(fig, height=360, hovermode="x unified")
        fig.update_layout(legend=dict(orientation="v", y=0.02, yanchor="bottom", x=0.01,
                                      bgcolor="rgba(19,23,34,0.85)", bordercolor=BORDER, borderwidth=1))
        chart(fig)
        html(f'<div class="note">Method B kept all {len(methods["Method B · predicted R"])} test trades, '
             'so its dashed line sits on top of "every signal". The simple rule keeps trades with '
             f'planned R:R ≥ {sel["threshold_rr"]:.2f}. None of the filters beat taking every signal.</div>')

    st.write("")
    left, right = st.columns([2.1, 1], gap="medium")
    with left, st.container(key="panel-results"):
        html(ds.panel_head("03", "Results by period", "avg R per trade · bootstrap 95% CI"))
        rows = []
        for p in PERIODS:
            t = trades[trades["period"] == p]
            base, filt = ml.baseline_metrics(t), ml.baseline_metrics(t[t["kept"]])
            ci, lift = mean_ci(p), filt["avg_r"] - base["avg_r"]
            tag = '<span class="tag ins">IN-SAMPLE</span>' if p == "Train" else '<span class="tag oos">OOS</span>'
            rows.append(
                f"<tr><td>{p.upper()}{tag}</td><td>{int(base['n_trades']):,}</td>"
                f"<td>{base['win_rate']:.1%}</td>"
                f"<td class='{r_tone(base['avg_r'])}'>{base['avg_r']:+.3f}</td>"
                f"<td>[{ci['ci_low']:+.2f}, {ci['ci_high']:+.2f}]</td>"
                f"<td class='grp'>{int(filt['n_trades']):,}</td>"
                f"<td class='{r_tone(filt['avg_r'])}'>{filt['avg_r']:+.3f}</td>"
                f"<td class='{r_tone(lift)}'>{lift:+.3f}</td></tr>")
        html("<div style='overflow-x:auto'><table class='tbl'><tr><th>Period</th><th>N</th><th>Win</th>"
             "<th>Avg R</th><th>95% CI</th><th class='grp'>ML N</th><th>ML R</th><th>Lift</th></tr>"
             + "".join(rows) + "</table></div>")
        html('<div class="note" style="margin-top:8px">Left: take every signal. Right of the divider: '
             'only trades with EV ≥ the frozen cut-off.</div>')
    with right, st.container(key="panel-verdict"):
        html(ds.panel_head("04", "Verdict"))
        html(f'<div class="verdict">'
             f'<div class="row"><span class="ic up">✓</span><span><b>It ranks.</b> AUC 0.64 on validation '
             f'and on test — better than a coin flip.</span></div>'
             f'<div class="row"><span class="ic up">✓</span><span><b>Validation looked good.</b> '
             f'+0.12R → +0.25R with the filter, so rule and cut-off were frozen there.</span></div>'
             f'<div class="row"><span class="ic down">✗</span><span><b>Test did not pay.</b> '
             f'{fmt_r(test["r_multiple"].mean())} vs {fmt_r(filt_r)}; lift CI '
             f'[{test_lift["ci_low"]:+.2f}, {test_lift["ci_high"]:+.2f}] straddles zero.</span></div>'
             f'<div class="row"><span class="ic" style="color:{AMBER}">!</span><span><b>Caveats:</b> '
             f'survivorship bias, daily bars, one mostly-bull era.</span></div></div>')


# =====================================================================
# 2. Explore trades
# =====================================================================

with tab_explore:
    with st.container(key="panel-filters"):
        html(ds.panel_head("F", "Screener", "filters apply to every chart on this tab"))
        f = st.columns([1.9, 1.1, 1.6, 1, 1.3])
        periods = f[0].pills("Period", PERIODS, selection_mode="multi", default=PERIODS) or []
        directions = f[1].pills("Direction", ["long", "short"], selection_mode="multi",
                                default=["long", "short"]) or []
        sectors = f[2].multiselect("Sector (empty = all)", sorted(trades["sector"].dropna().unique()))
        which = f[3].radio("Trades", ["Every signal", "ML filter only"])
        vmin, vmax = float(np.floor(trades["vix_level"].min())), float(np.ceil(trades["vix_level"].max()))
        vix = f[4].slider("VIX at signal", vmin, vmax, (vmin, vmax), step=0.5)

    t = trades[trades["period"].isin(periods) & trades["direction"].isin(directions)
               & trades["vix_level"].between(*vix)]
    if sectors:
        t = t[t["sector"].isin(sectors)]
    if which == "ML filter only":
        t = t[t["kept"]]

    st.write("")
    if t.empty:
        st.warning("No trades match these filters.")
    else:
        m, m_all = ml.baseline_metrics(t), ml.baseline_metrics(trades)
        filtered = len(t) < len(trades)
        html(ds.kpis([
            ("Trades", f"{int(m['n_trades']):,}", f"{t['ticker'].nunique()} tickers", ""),
            ("Avg R", fmt_r(m["avg_r"]), f"median {m['median_r']:+.2f}R", r_tone(m["avg_r"]),
             *([ds.delta(m["avg_r"] - m_all["avg_r"], "vs all")] if filtered else [])),
            ("Win rate", f"{m['win_rate']:.1%}", "net of costs", "",
             *([ds.delta((m["win_rate"] - m_all["win_rate"]) * 100, "vs all", unit="pt", digits=1)]
               if filtered else [])),
            ("Profit factor", f"{m['profit_factor']:.2f}", "> 1 = profitable",
             "up" if m["profit_factor"] > 1 else "down"),
            ("Max drawdown", f"{m['max_drawdown_r']:.1f}R", "peak to trough", "down"),
            ("Avg holding", f"{m['avg_holding_days']:.1f}d", "entry to exit", ""),
        ]))

        c1, c2 = st.columns(2, gap="medium")
        with c1, st.container(key="panel-hist"):
            html(ds.panel_head("E1", "Distribution of results", "R multiple, clipped to −3 … 6"))
            r = t["r_multiple"].clip(-3, 6)
            fig = go.Figure()
            for mask, color, name in [(r < 0, DOWN, "loss"), (r >= 0, UP, "gain")]:
                fig.add_trace(go.Histogram(x=r[mask], xbins=dict(start=-3, end=6.01, size=0.2), name=name,
                                           marker=dict(color=color, line=dict(color="#131722", width=1)),
                                           hovertemplate="%{x}: %{y} trades<extra></extra>"))
            fig.add_vline(x=t["r_multiple"].mean(), line_dash="dash", line_color=AMBER,
                          annotation_text=f"MEAN {t['r_multiple'].mean():+.2f}R",
                          annotation_font_color=AMBER)
            fig.update_xaxes(title="R multiple", ticksuffix="R")
            fig.update_yaxes(title="Trades")
            chart(ds.style_fig(fig, barmode="overlay", bargap=0.02, showlegend=False))
        with c2, st.container(key="panel-exit"):
            html(ds.panel_head("E2", "How trades ended", "count · avg R per exit reason"))
            ex = (t.groupby("exit_reason").agg(n=("r_multiple", "size"), avg_r=("r_multiple", "mean"))
                  .reindex(["target", "stop", "time", "same_bar"]).dropna().reset_index())
            colors = {"target": UP, "stop": DOWN, "time": GRAY, "same_bar": "#A8423F"}
            fig = go.Figure(go.Bar(
                x=[e.upper() for e in ex["exit_reason"]], y=ex["n"],
                marker=dict(color=[colors[e] for e in ex["exit_reason"]], cornerradius=3),
                text=[f"{int(n)} · {a:+.2f}R" for n, a in zip(ex["n"], ex["avg_r"])],
                textposition="outside", cliponaxis=False,
                hovertemplate="%{x}: %{y} trades<extra></extra>"))
            fig.update_yaxes(title="Trades", range=[0, ex["n"].max() * 1.22])
            chart(ds.style_fig(fig))

        st.write("")
        c1, c2 = st.columns(2, gap="medium")
        with c1, st.container(key="panel-sector"):
            html(ds.panel_head("E3", "Sector heatboard", "avg R per trade by GICS sector"))
            sec = (t.groupby("sector").agg(avg_r=("r_multiple", "mean"), n=("r_multiple", "size"))
                   .sort_values("avg_r"))
            fig = go.Figure(signed_bars(sec.index, sec["avg_r"], sec["n"], horizontal=True,
                                        text=[f"{v:+.2f}" for v in sec["avg_r"]]))
            fig.add_vline(x=0, line_color=BORDER)
            lo, hi = min(sec["avg_r"].min(), 0), max(sec["avg_r"].max(), 0)
            pad = (hi - lo) * 0.22 + 0.02
            fig.update_xaxes(title="Avg R per trade", range=[lo - pad, hi + pad])
            chart(ds.style_fig(fig, height=400, yside="left"))
        with c2, st.container(key="panel-year"):
            html(ds.panel_head("E4", "By year and direction", "avg R per trade"))
            yr = (t.groupby(["year", "direction"]).agg(avg_r=("r_multiple", "mean"),
                                                       n=("r_multiple", "size")).reset_index())
            fig = go.Figure()
            for d, color in [("long", BLUE), ("short", AMBER)]:
                s = yr[yr["direction"] == d]
                fig.add_trace(go.Bar(x=s["year"], y=s["avg_r"], name=d.upper(),
                                     marker=dict(color=color, cornerradius=3), customdata=s["n"],
                                     hovertemplate=d + " %{x}: %{y:+.3f}R, n=%{customdata}<extra></extra>"))
            fig.add_hline(y=0, line_color=BORDER)
            fig.update_yaxes(title="Avg R per trade")
            fig.update_xaxes(dtick=1)
            chart(ds.style_fig(fig, height=400, barmode="group"))

        st.write("")
        with st.container(key="panel-eq2"):
            html(ds.panel_head("E5", "Equity curve of the selection", "cumulative R by exit date"))
            chart(equity_fig({"Selection": t}, height=320))


# =====================================================================
# 3. Model
# =====================================================================

with tab_model:
    c1, c2 = st.columns(2, gap="medium")
    with c1, st.container(key="panel-auc"):
        html(ds.panel_head("M1", "Model selection", "ROC AUC · gradient boosting chosen"))
        names = {"logistic": "LOGISTIC", "random_forest": "RANDOM FOREST", "gradient_boosting": "GRAD BOOST"}
        ms = pd.DataFrame([{"model": names[k], "cv": v["cv_auc"], "std": v["cv_std"],
                            "val": v["val_auc"]} for k, v in summary.items()])
        fig = go.Figure()
        fig.add_trace(go.Bar(x=ms["model"], y=ms["cv"], name="CV AUC (train, 4 folds ± 1 sd)",
                             marker=dict(color=GRAY, cornerradius=3),
                             error_y=dict(type="data", array=ms["std"], color=MUTED, thickness=1.2),
                             hovertemplate="%{x} CV: %{y:.3f}<extra></extra>"))
        fig.add_trace(go.Bar(x=ms["model"], y=ms["val"], name="Validation AUC",
                             marker=dict(color=BLUE, cornerradius=3),
                             text=[f"{v:.3f}" for v in ms["val"]], textposition="outside", cliponaxis=False,
                             hovertemplate="%{x} validation: %{y:.3f}<extra></extra>"))
        fig.add_hline(y=0.5, line_dash="dash", line_color=DOWN)
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name="random = 0.50",
                                 line=dict(color=DOWN, dash="dash")))
        fig.update_yaxes(range=[0.4, 0.75], title="ROC AUC")
        chart(ds.style_fig(fig, barmode="group", height=360))
        html('<div class="note">All three are within one CV standard deviation of each other; '
             'gradient boosting has the best validation AUC.</div>')
    with c2, st.container(key="panel-roc"):
        html(ds.panel_head("M2", "ROC curves", "notebook 09 · val_roc_calibration.png"))
        roc_period = st.segmented_control("Period", ["Validation", "Test"], default="Validation",
                                          key="roc_period", label_visibility="collapsed") or "Validation"
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="random (0.50)",
                                 line=dict(color=GRAY, dash="dash", width=1.2), hoverinfo="skip"))
        for (name, (fpr, tpr, auc)), color in zip(roc_data(roc_period).items(), [AMBER, PURPLE, BLUE]):
            label = {"logistic": "Logistic", "random_forest": "Random forest",
                     "gradient_boosting": "Grad boost"}[name]
            fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{label} · AUC {auc:.3f}",
                                     line=dict(color=color, width=2.4 if name == "gradient_boosting" else 1.6),
                                     hovertemplate=f"{label}: FPR %{{x:.2f}} → TPR %{{y:.2f}}<extra></extra>"))
        fig.update_xaxes(title="False positive rate", range=[0, 1])
        fig.update_yaxes(title="True positive rate", range=[0, 1])
        ds.style_fig(fig, height=318)
        fig.update_layout(legend=dict(orientation="v", x=0.98, xanchor="right", y=0.02, yanchor="bottom",
                                      bgcolor="rgba(19,23,34,0.85)", bordercolor=BORDER, borderwidth=1))
        chart(fig)

    st.write("")
    c1, c2 = st.columns(2, gap="medium")
    with c1, st.container(key="panel-imp"):
        html(ds.panel_head("M3", "What the model uses", "permutation importance on validation"))
        with st.spinner("Computing permutation importance…"):
            imp = importance().head(12)[::-1]
        fig = go.Figure(go.Bar(y=imp.index, x=imp.values, orientation="h",
                               marker=dict(color=BLUE, cornerradius=3),
                               hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
        fig.update_xaxes(title="AUC drop when the feature is shuffled")
        chart(ds.style_fig(fig, height=380, yside="left"))
        html('<div class="note">Planned reward/risk dominates: the model mostly learns that '
             'close targets get hit more often.</div>')
    with c2, st.container(key="panel-rules"):
        html(ds.panel_head("M4", "Ranking rule: p vs EV", "notebook 09 · val_rule_comparison.png"))
        rule_period = st.segmented_control("Period", PERIODS[1:], default="Validation",
                                           key="rule_period", label_visibility="collapsed") or "Validation"
        tabs_r = rule_tables(rule_period)
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
                            subplot_titles=("AVG R PER KEPT TRADE", "WIN RATE OF KEPT TRADES"))
        for (rule, tb), color in zip(tabs_r.items(), [AMBER, BLUE]):
            label = {"p": "p (win probability)", "ev": "EV (expected R)"}[rule]
            x = tb["kept_share"] * 100
            fig.add_trace(go.Scatter(x=x, y=tb["avg_r"], mode="lines+markers", name=label,
                                     line=dict(color=color, width=2), marker=dict(size=5),
                                     hovertemplate=f"{label}: keep %{{x:.0f}}% → %{{y:+.3f}}R<extra></extra>"),
                          row=1, col=1)
            fig.add_trace(go.Scatter(x=x, y=tb["win_rate"] * 100, mode="lines+markers", name=label,
                                     showlegend=False, line=dict(color=color, width=2), marker=dict(size=5),
                                     hovertemplate=f"{label}: keep %{{x:.0f}}% → win %{{y:.1f}}%<extra></extra>"),
                          row=2, col=1)
        for r in (1, 2):
            fig.add_vrect(x0=0, x1=25, fillcolor="rgba(139,149,165,0.08)", line_width=0, row=r, col=1)
        fig.add_hline(y=tabs_r["ev"].loc[0, "avg_r"], line_dash="dash", line_color=GRAY, row=1, col=1)
        fig.update_xaxes(autorange="reversed", ticksuffix="%")
        fig.update_xaxes(title="Share of trades kept (grey = < 25%, not allowed)", row=2, col=1)
        fig.update_yaxes(ticksuffix="R", row=1, col=1)
        fig.update_yaxes(ticksuffix="%", row=2, col=1)
        fig.update_annotations(font=dict(size=10, color=MUTED), x=0, xanchor="left")
        ds.style_fig(fig, height=400, margin=dict(l=8, r=8, t=56, b=8))
        fig.update_layout(legend=dict(y=1.1))
        chart(fig)
        html('<div class="note">Ranking by p raises the win rate but not average R; EV holds its R, '
             'which is why EV was chosen on validation. Dashed line = every signal.</div>')

    st.write("")
    with st.container(key="panel-buckets"):
        html(ds.panel_head("M5", "Does a higher score mean a better trade?",
                           "a useful score rises left → right · compare Validation with Test"))
        c = st.columns([1, 1, 2])
        period = c[0].selectbox("Period", PERIODS, index=2, key="bucket_period")
        col = c[1].selectbox("Score", ["ev", "p"],
                             format_func=lambda s: {"ev": "EV (expected R)", "p": "p (win probability)"}[s])
        bins = c[2].slider("Number of groups", 3, 10, 5)
        pt = trades[trades["period"] == period]
        b1, b2 = st.columns([1.7, 1], gap="medium")
        with b1:
            chart(bucket_fig(pt, col, bins))
        with b2:
            html(f'<div class="note">Calibration · {period.lower()} · predicted vs actual win rate</div>')
            q = pd.qcut(pt["p"].rank(method="first"), 8)
            cal = pt.groupby(q, observed=True).agg(pred=("p", "mean"), actual=("label", "mean"))
            lo, hi = float(cal.min().min()) - 0.05, float(cal.max().max()) + 0.05
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="perfect",
                                     line=dict(color=GRAY, dash="dash", width=1.5), hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=cal["pred"], y=cal["actual"], mode="lines+markers", name="model",
                                     line=dict(color=BLUE, width=2),
                                     marker=dict(size=9, line=dict(color="#131722", width=2)),
                                     hovertemplate="predicted %{x:.0%} → actual %{y:.0%}<extra></extra>"))
            fig.update_xaxes(title="Predicted win probability", range=[lo, hi], tickformat=".0%")
            fig.update_yaxes(title="Actual win rate", range=[lo, hi], tickformat=".0%")
            chart(ds.style_fig(fig, height=310))


# =====================================================================
# 4. Threshold simulator
# =====================================================================

with tab_sim:
    with st.container(key="panel-simctl"):
        html(ds.panel_head("S", "Threshold simulator",
                           "the cut-off was frozen on validation — move it to see how sensitive that choice is"))
        c = st.columns([1.4, 3])
        period = c[0].segmented_control("Period", PERIODS, default="Test", key="sim_period") or "Test"
        t = trades[trades["period"] == period]
        lo, hi = np.quantile(t["ev"], [0, 0.95])
        lo, hi = float(np.floor(lo * 100) / 100), float(np.ceil(hi * 100) / 100)
        th = c[1].slider("EV cut-off · take the trade if EV ≥ cut-off", lo, hi,
                         float(np.clip(round(sel["threshold_a"], 3), lo, hi)), step=0.001,
                         format="%.3f", help="Starts at the frozen cut-off chosen on validation.")

    kept = t[t["ev"] >= th]
    st.write("")
    items = [("Trades kept", f"{len(kept)} / {len(t)}", f"{len(kept) / len(t):.0%} of signals", "blue"),
             ("Every signal", fmt_r(t["r_multiple"].mean()), "baseline", r_tone(t["r_multiple"].mean()))]
    if len(kept):
        ci = lift_ci(period, th)
        items += [("Kept trades", fmt_r(kept["r_multiple"].mean()),
                   f"win rate {kept['label'].mean():.0%}", r_tone(kept["r_multiple"].mean()),
                   ds.delta(kept["r_multiple"].mean() - t["r_multiple"].mean(), "vs all")),
                  ("Lift", fmt_r(ci["lift_mean_r"]), f"95% CI [{ci['ci_low']:+.2f}, {ci['ci_high']:+.2f}]",
                   r_tone(ci["lift_mean_r"]))]
    html(ds.kpis(items, flash=True))

    c1, c2 = st.columns(2, gap="medium")
    with c1, st.container(key="panel-simcurve"):
        html(ds.panel_head("S1", "Avg R vs share of trades kept", f"{period.lower()} period"))
        grid = np.unique(np.quantile(t["ev"], np.linspace(0, 0.95, 40)))
        curve = pd.DataFrame([{"th": g, "share": (t["ev"] >= g).mean(),
                               "avg_r": t.loc[t["ev"] >= g, "r_multiple"].mean()} for g in grid])
        fig = go.Figure()
        fig.add_vrect(x0=0, x1=25, fillcolor="rgba(239,83,80,0.06)", line_width=0, layer="below",
                      annotation_text="< 25% KEPT", annotation_position="top right",
                      annotation_font=dict(color=MUTED, size=10))
        fig.add_trace(go.Scatter(x=curve["share"] * 100, y=curve["avg_r"], mode="lines+markers",
                                 name="kept trades", line=dict(color=BLUE, width=2), marker=dict(size=5),
                                 customdata=curve["th"],
                                 hovertemplate="keep %{x:.0f}% (EV ≥ %{customdata:.3f}): "
                                               "%{y:+.3f}R<extra></extra>"))
        if len(kept):
            fig.add_trace(go.Scatter(x=[len(kept) / len(t) * 100], y=[kept["r_multiple"].mean()],
                                     mode="markers", name="your cut-off",
                                     marker=dict(size=15, color=AMBER, symbol="diamond",
                                                 line=dict(color="#131722", width=2)),
                                     hovertemplate="your cut-off: %{y:+.3f}R<extra></extra>"))
        fig.add_hline(y=t["r_multiple"].mean(), line_dash="dash", line_color=GRAY,
                      annotation_text="EVERY SIGNAL", annotation_position="bottom left",
                      annotation_font_color=GRAY)
        fig.update_xaxes(title="Share of trades kept", ticksuffix="%", autorange="reversed")
        fig.update_yaxes(title="Avg R per kept trade")
        chart(ds.style_fig(fig, height=380))
    with c2, st.container(key="panel-simeq"):
        html(ds.panel_head("S2", "Equity curve", f"every signal vs EV ≥ {th:.3f}"))
        chart(equity_fig({"Every signal": t, "Kept": kept}, shade_periods=False, height=380))
    st.caption(f"Frozen cut-off: EV ≥ {sel['threshold_a']:.3f}. The lift CI here uses 2,000 bootstrap "
               "resamples (the report uses 10,000), so the last digit can differ.")


# =====================================================================
# 5. Trade blotter
# =====================================================================

with tab_trades:
    with st.container(key="panel-blotter"):
        html(ds.panel_head("B", "Trade blotter", "click a row to open the position"))
        c = st.columns([1, 1, 2])
        period = c[0].selectbox("Period", ["All"] + PERIODS, index=3, key="list_period")
        only_kept = c[1].radio("Trades", ["All", "ML keeps"], horizontal=True, key="list_kept")
        ticker = c[2].text_input("Ticker contains", placeholder="e.g. AAPL").strip().upper()

        t = trades if period == "All" else trades[trades["period"] == period]
        if only_kept == "ML keeps":
            t = t[t["kept"]]
        if ticker:
            t = t[t["ticker"].str.contains(ticker, regex=False)]
        t = t.sort_values("signal_date", ascending=False).reset_index(drop=True)

        cols = ["ticker", "direction", "sector", "signal_date", "entry_date", "exit_date", "exit_reason",
                "holding_days", "planned_rr", "p", "ev", "kept", "r_multiple", "return_net"]
        view = t[cols].assign(
            direction=np.where(t["direction"] == "long", "▲ LONG", "▼ SHORT"),
            exit_reason=t["exit_reason"].str.upper(),
            holding_days=t["holding_days"].astype(int),
            **{c: t[c].dt.strftime("%Y-%m-%d") for c in ["signal_date", "entry_date", "exit_date"]})

        def row_tint(row: pd.Series) -> list[str]:
            """Blotter look: winners faintly green, losers faintly red."""
            r = row["r_multiple"]
            bg = "rgba(38,166,154,0.07)" if r > 0 else "rgba(239,83,80,0.07)" if r < 0 else "transparent"
            return [f"background-color: {bg}"] * len(row)

        styled = (view.style
                  .apply(row_tint, axis=1)
                  .map(lambda v: (f"color: {UP}; background-color: rgba(38,166,154,0.18); font-weight: 600"
                                  if v.endswith("LONG") else
                                  f"color: {DOWN}; background-color: rgba(239,83,80,0.18); font-weight: 600"),
                       subset=["direction"])
                  .map(lambda v: f"color: {UP}; font-weight: 600" if v > 0
                       else f"color: {DOWN}; font-weight: 600" if v < 0 else "",
                       subset=["r_multiple", "return_net"])
                  .map(lambda v: f"color: {UP}" if v == "TARGET" else f"color: {DOWN}"
                       if v in ("STOP", "SAME_BAR") else "", subset=["exit_reason"])
                  .format({"planned_rr": "{:.2f}", "p": "{:.2f}", "ev": "{:+.2f}",
                           "r_multiple": "{:+.2f}R", "return_net": "{:+.2%}"}))
        event = st.dataframe(
            styled, hide_index=True, use_container_width=True, height=400,
            on_select="rerun", selection_mode="single-row", key="trade_table",
            column_config={
                "ticker": st.column_config.TextColumn("SYMBOL"),
                "direction": st.column_config.TextColumn("SIDE"),
                "sector": st.column_config.TextColumn("SECTOR"),
                "signal_date": st.column_config.TextColumn("SIGNAL"),
                "entry_date": st.column_config.TextColumn("ENTRY"),
                "exit_date": st.column_config.TextColumn("EXIT"),
                "exit_reason": st.column_config.TextColumn("EXIT BY"),
                "holding_days": st.column_config.NumberColumn("DAYS"),
                "planned_rr": st.column_config.NumberColumn("R:R"),
                "p": st.column_config.NumberColumn("P(WIN)"),
                "ev": st.column_config.NumberColumn("EV"),
                "kept": st.column_config.CheckboxColumn("ML"),
                "r_multiple": st.column_config.NumberColumn("RESULT"),
                "return_net": st.column_config.NumberColumn("NET"),
            })
        html(f'<div class="note">{len(t):,} trades</div>')

    rows = event.selection.rows if event is not None else []
    if rows and rows[0] < len(t):
        tr = t.iloc[rows[0]]
        st.write("")
        rt = r_tone(tr["r_multiple"])
        html(ds.ticket([
            ("Symbol", tr["ticker"], ""),
            ("Stop order", f"{tr['planned_entry']:,.2f}", ""),
            ("Filled", f"{tr['fill_price']:,.2f} · {tr['entry_date']:%m-%d}", ""),
            ("Stop / Target", f"{tr['stop']:,.2f} / {tr['target']:,.2f}", ""),
            ("Exit", f"{tr['exit_price']:,.2f} · {tr['exit_reason'].upper()}", ""),
            ("Result", f"{fmt_r(tr['r_multiple'])} · {tr['return_net']:+.2%}", rt),
        ], tr["direction"]))
        html(ds.kpis([
            (f"{tr['ticker']} · {tr['direction']}", fmt_r(tr["r_multiple"]),
             f"exit by {tr['exit_reason']} after {int(tr['holding_days'])}d", r_tone(tr["r_multiple"])),
            ("Win probability", f"{tr['p']:.0%}", "model A", "blue"),
            ("Expected value", fmt_r(tr["ev"]),
             ("✓ kept" if tr["kept"] else "✗ filtered out") + f" (cut-off {sel['threshold_a']:+.3f})",
             r_tone(tr["ev"])),
            ("Streak length", f"{int(tr['streak_len'])}", "bars above / below EMA20", ""),
            ("Planned R:R", f"{tr['planned_rr']:.2f}", f"risk {tr['risk_atr']:.2f} ATR", ""),
        ]))

        c1, c2 = st.columns([2, 1], gap="medium")
        with c1, st.container(key="panel-position"):
            html(ds.panel_head("P", "Position", f"{tr['ticker']} · signal {tr['signal_date']:%Y-%m-%d}"))
            x0 = tr["signal_date"] - pd.Timedelta(days=1)
            x1 = tr["exit_date"] + pd.Timedelta(days=1)
            fig = go.Figure()
            # Long/short position tool: reward zone (entry → target) and risk zone (entry → stop)
            fig.add_shape(type="rect", x0=x0, x1=x1, y0=tr["planned_entry"], y1=tr["target"],
                          fillcolor="rgba(38,166,154,0.16)", line_width=0, layer="below")
            fig.add_shape(type="rect", x0=x0, x1=x1, y0=tr["planned_entry"], y1=tr["stop"],
                          fillcolor="rgba(239,83,80,0.16)", line_width=0, layer="below")
            for name, y, color in [("TARGET", tr["target"], UP), ("ENTRY", tr["planned_entry"], GRAY),
                                   ("STOP", tr["stop"], DOWN)]:
                fig.add_hline(y=y, line=dict(color=color, width=1, dash="dot"))
                fig.add_annotation(x=1, xref="paper", y=y, text=f" {name} {y:,.2f} ", showarrow=False,
                                   xanchor="left", font=dict(color="#0B0E14", size=10), bgcolor=color)
            win = tr["r_multiple"] > 0
            fig.add_trace(go.Scatter(
                x=[tr["entry_date"], tr["exit_date"]], y=[tr["fill_price"], tr["exit_price"]],
                mode="lines+markers", name="trade", line=dict(color=UP if win else DOWN, width=2.5),
                marker=dict(size=11, symbol=["triangle-up" if tr["direction"] == "long" else "triangle-down",
                                             "x"], line=dict(color="#131722", width=1)),
                customdata=["FILL", f"EXIT ({tr['exit_reason']})"],
                hovertemplate="%{customdata} %{y:,.2f} · %{x|%Y-%m-%d}<extra></extra>"))
            fig.update_xaxes(range=[x0, x1], tickformat="%b %d")
            fig.update_yaxes(tickformat=",.2f")
            chart(ds.style_fig(fig, height=340, yside="left", showlegend=False,
                               margin=dict(l=8, r=110, t=20, b=8)))
        with c2, st.container(key="panel-feats"):
            html(ds.panel_head("X", "Signal-close features"))
            show = ["streak_len", "max_dist_atr", "pullback_depth_atr", "close_position", "body_ratio",
                    "signal_range_atr", "planned_rr", "risk_atr", "atr_pct", "volume_ratio",
                    "vix_level", "spy_trend_with_trade"]
            html("<table class='kv' style='font-size:.72rem'>" + "".join(
                f"<tr><td>{c}</td><td>{float(tr[c]):,.3f}</td></tr>" for c in show) + "</table>")
            with st.expander(f"All {len(FEATURE_COLS)} features"):
                st.dataframe(tr[FEATURE_COLS].astype(float).round(3).rename("value").to_frame(),
                             use_container_width=True)
