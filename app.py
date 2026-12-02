"""
app.py — interactive dashboard for the 20-gap-bar study

Run from the repository root:
    streamlit run app.py

Everything here is computed live from the files already in the repository
(trades_final.parquet, selection.json, model_a.joblib, models/model_summary.json)
with the same functions the notebooks use, so the numbers match notebooks 09 – 11.
Nothing here changes any frozen choice.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ml
from features import FEATURE_COLS

ROOT = Path(__file__).resolve().parent
PERIODS = ["Train", "Validation", "Test"]
PERIOD_RANGES = {
    "Train": ("2021-01-01", "2024-07-01"),
    "Validation": ("2024-07-01", "2025-07-01"),
    "Test": ("2025-07-01", "2026-12-01"),
}

# Same palette as ml_plots.py, so the dashboard matches the report figures
BLUE, ORANGE, PURPLE = "#2F6FB0", "#C2651A", "#7A4FB5"
GRAY = "#8A8F98"
PERIOD_FILL = {"Train": "rgba(138,143,152,0.08)", "Validation": "rgba(47,111,176,0.08)",
               "Test": "rgba(194,101,26,0.08)"}

st.set_page_config(page_title="20 Gap Bars · ML filter", page_icon="📈", layout="wide")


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
def mean_ci(period: str) -> pd.Series:
    _, trades, *_ = load_data()
    return ml.mean_r_ci(trades.loc[trades["period"] == period, "r_multiple"], n_boot=10000)


dataset, trades, sel, summary = load_data()


# =====================================================================
# Small helpers
# =====================================================================

def fmt_r(x: float) -> str:
    return f"{x:+.2f}R"


def layout(fig: go.Figure, height: int = 380, **kw) -> go.Figure:
    kw.setdefault("hovermode", "x unified")
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=60, b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0), **kw)
    return fig


def equity_fig(groups: dict, title: str, shade_periods: bool = True) -> go.Figure:
    """Cumulative R by exit date for several sets of trades."""
    fig = go.Figure()
    if shade_periods:
        for p, (a, b) in PERIOD_RANGES.items():
            fig.add_vrect(x0=a, x1=b, fillcolor=PERIOD_FILL[p], line_width=0,
                          annotation_text=p, annotation_position="bottom left",
                          annotation_font_color=GRAY)
    for (label, t), color in zip(groups.items(), [GRAY, BLUE, ORANGE, PURPLE]):
        t = t.sort_values("exit_date")
        fig.add_trace(go.Scatter(x=t["exit_date"], y=t["r_multiple"].cumsum(), mode="lines",
                                 name=f"{label} ({len(t)} trades)",
                                 line=dict(color=color, width=2.2)))
    fig.add_hline(y=0, line_color=GRAY, line_width=1)
    fig.update_yaxes(title="Cumulative R")
    return layout(fig, title=title)


def bucket_fig(t: pd.DataFrame, col: str, bins: int, title: str) -> go.Figure:
    """Average R by equal-size score groups (same idea as ml_plots.plot_score_buckets)."""
    q = pd.qcut(t[col].rank(method="first"), bins, labels=[f"Q{i+1}" for i in range(bins)])
    g = t.groupby(q, observed=True).agg(avg_r=("r_multiple", "mean"), n=("r_multiple", "size"),
                                        win=("label", "mean"))
    fig = go.Figure(go.Bar(
        x=g.index.astype(str), y=g["avg_r"],
        marker_color=[BLUE if v >= 0 else ORANGE for v in g["avg_r"]],
        text=[f"{r:+.2f}R · win {w:.0%}" for r, w in zip(g["avg_r"], g["win"])],
        textposition="outside", customdata=g["n"],
        hovertemplate="%{x}: %{y:+.3f}R, n=%{customdata}<extra></extra>"))
    fig.add_hline(y=t["r_multiple"].mean(), line_dash="dash", line_color=GRAY,
                  annotation_text=f"all trades {t['r_multiple'].mean():+.2f}R")
    fig.add_hline(y=0, line_color=GRAY, line_width=1)
    lo, hi = min(g["avg_r"].min(), 0), max(g["avg_r"].max(), 0)
    pad = (hi - lo) * 0.3
    fig.update_xaxes(title=f"Q1 = lowest {col} … Q{bins} = highest  (n ≈ {int(g['n'].mean())} each)")
    fig.update_yaxes(title="Average R per trade", range=[lo - pad, hi + pad])
    return layout(fig, title=title, hovermode="closest")


# =====================================================================
# Sidebar
# =====================================================================

with st.sidebar:
    st.markdown("### 20 Gap Bars")
    st.caption("BANA 212 · Group B2  \nNing Zhu, Eli Zhou, Rachel Zeh, Miqdad Ali Khan")
    st.divider()
    st.markdown("**Frozen choices** (from `selection.json`)")
    st.markdown(
        f"- Model: gradient boosting  \n"
        f"- Rule: **EV** = p × R:R − (1 − p)  \n"
        f"- Cut-off: EV ≥ **{sel['threshold_a']:.3f}** (top half on validation)"
    )
    st.divider()
    st.markdown("**The setup**")
    st.caption(
        "≥ 20 daily bars fully above (below) the EMA20, then the first bar that touches it. "
        "Buy stop above the signal bar (valid 3 sessions), stop beyond its other end, "
        "target = streak extreme, time exit at day 15. 0.1% costs per round trip. "
        "Results in R = profit ÷ planned risk."
    )

tab_over, tab_explore, tab_model, tab_sim, tab_trades = st.tabs(
    ["Overview", "Explore trades", "Model", "Threshold simulator", "Trade list"])


# =====================================================================
# 1. Overview
# =====================================================================

with tab_over:
    st.title("Can machine learning filter a price-action setup?")
    st.markdown(
        "We backtest Al Brooks's **20 gap bars** setup on **414 S&P 500 stocks** (2021 – Nov 2026). "
        "A model trained only on what is known at the signal close ranks signals better than chance, "
        "but **the ranking did not turn into profit on the test period.**"
    )

    test = trades[trades["period"] == "Test"]
    test_ci = mean_ci("Test")
    test_lift = lift_ci("Test", sel["threshold_a"], n_boot=10000)
    c = st.columns(5)
    c[0].metric("Setups found", f"{len(dataset):,}",
                f"{(dataset['status'] == 'filled').sum():,} filled", delta_color="off")
    c[1].metric("Validation AUC", f"{summary['gradient_boosting']['val_auc']:.2f}",
                "0.50 = random", delta_color="off")
    c[2].metric("Test · every signal", fmt_r(test["r_multiple"].mean()),
                f"95% CI [{test_ci['ci_low']:+.2f}, {test_ci['ci_high']:+.2f}]", delta_color="off")
    c[3].metric("Test · ML filter", fmt_r(test.loc[test["kept"], "r_multiple"].mean()),
                f"{test['kept'].sum()} of {len(test)} trades", delta_color="off")
    c[4].metric("Test lift", fmt_r(test_lift["lift_mean_r"]),
                f"95% CI [{test_lift['ci_low']:+.2f}, {test_lift['ci_high']:+.2f}]", delta_color="off")

    st.plotly_chart(
        equity_fig({"Every signal": trades, "ML filter": trades[trades["kept"]]},
                   "Cumulative R across all three periods"),
        use_container_width=True)
    st.caption("Train-period scores are in-sample (the model was fit on those trades); "
               "only validation and test are honest out-of-sample views.")

    rows = []
    for p in PERIODS:
        t = trades[trades["period"] == p]
        base, filt = ml.baseline_metrics(t), ml.baseline_metrics(t[t["kept"]])
        ci = mean_ci(p)
        rows.append({
            "Period": p,
            "Dates": f"{PERIOD_RANGES[p][0][:7]} → {PERIOD_RANGES[p][1][:7]}",
            "Trades": int(base["n_trades"]),
            "Every signal · avg R": base["avg_r"],
            "95% CI": f"[{ci['ci_low']:+.2f}, {ci['ci_high']:+.2f}]",
            "Win rate": base["win_rate"],
            "ML filter · trades": int(filt["n_trades"]),
            "ML filter · avg R": filt["avg_r"],
            "Lift": filt["avg_r"] - base["avg_r"],
        })
    st.dataframe(
        pd.DataFrame(rows).style.format({
            "Every signal · avg R": "{:+.3f}", "ML filter · avg R": "{:+.3f}",
            "Lift": "{:+.3f}", "Win rate": "{:.1%}"}),
        hide_index=True, use_container_width=True)

    st.info(
        "**How to read it.** Validation looked promising (+0.12R → +0.25R with the filter), "
        "so the rule and cut-off were frozen there. On the test period, opened once, "
        "the filter made no difference: lift −0.01R with a 95% CI that straddles zero."
    )


# =====================================================================
# 2. Explore trades
# =====================================================================

with tab_explore:
    st.subheader("Explore the filled trades")
    f = st.columns([1.2, 1, 1.6, 1, 1.4])
    periods = f[0].multiselect("Period", PERIODS, default=PERIODS)
    directions = f[1].multiselect("Direction", ["long", "short"], default=["long", "short"])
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

    if t.empty:
        st.warning("No trades match these filters.")
    else:
        m = ml.baseline_metrics(t)
        c = st.columns(6)
        c[0].metric("Trades", f"{int(m['n_trades']):,}")
        c[1].metric("Avg R", fmt_r(m["avg_r"]))
        c[2].metric("Win rate", f"{m['win_rate']:.1%}")
        c[3].metric("Profit factor", f"{m['profit_factor']:.2f}")
        c[4].metric("Max drawdown", f"{m['max_drawdown_r']:.1f}R")
        c[5].metric("Avg holding", f"{m['avg_holding_days']:.1f} days")

        left, right = st.columns(2)
        with left:
            fig = go.Figure(go.Histogram(x=t["r_multiple"].clip(-3, 6), nbinsx=45,
                                         marker_color=BLUE, opacity=0.85))
            fig.add_vline(x=t["r_multiple"].mean(), line_dash="dash", line_color=ORANGE,
                          annotation_text=f"mean {t['r_multiple'].mean():+.2f}R")
            fig.update_xaxes(title="R multiple (clipped to −3 … 6)")
            fig.update_yaxes(title="Trades")
            st.plotly_chart(layout(fig, title="Distribution of results", hovermode="closest"),
                            use_container_width=True)
        with right:
            ex = (t.groupby("exit_reason")
                  .agg(n=("r_multiple", "size"), avg_r=("r_multiple", "mean"))
                  .reindex(["target", "stop", "time", "same_bar"]).dropna().reset_index())
            colors = {"target": BLUE, "stop": ORANGE, "time": GRAY, "same_bar": PURPLE}
            fig = go.Figure(go.Bar(
                x=ex["exit_reason"], y=ex["n"], marker_color=[colors[e] for e in ex["exit_reason"]],
                text=[f"{int(n)} · {a:+.2f}R" for n, a in zip(ex["n"], ex["avg_r"])],
                textposition="outside"))
            fig.update_yaxes(title="Trades", range=[0, ex["n"].max() * 1.2])
            st.plotly_chart(layout(fig, title="How trades ended (count · avg R)", hovermode="closest"),
                            use_container_width=True)

        left, right = st.columns(2)
        with left:
            sec = (t.groupby("sector").agg(avg_r=("r_multiple", "mean"), n=("r_multiple", "size"))
                   .sort_values("avg_r"))
            fig = go.Figure(go.Bar(
                y=sec.index, x=sec["avg_r"], orientation="h", customdata=sec["n"],
                marker_color=[BLUE if v >= 0 else ORANGE for v in sec["avg_r"]],
                hovertemplate="%{y}: %{x:+.3f}R, n=%{customdata}<extra></extra>"))
            fig.add_vline(x=0, line_color=GRAY)
            fig.update_xaxes(title="Average R per trade")
            st.plotly_chart(layout(fig, height=420, title="Average R by sector", hovermode="closest"),
                            use_container_width=True)
        with right:
            yr = (t.groupby(["year", "direction"]).agg(avg_r=("r_multiple", "mean"),
                                                       n=("r_multiple", "size")).reset_index())
            fig = go.Figure()
            for d, color in [("long", BLUE), ("short", ORANGE)]:
                s = yr[yr["direction"] == d]
                fig.add_trace(go.Bar(x=s["year"], y=s["avg_r"], name=d, marker_color=color,
                                     customdata=s["n"],
                                     hovertemplate=d + " %{x}: %{y:+.3f}R, n=%{customdata}<extra></extra>"))
            fig.add_hline(y=0, line_color=GRAY)
            fig.update_yaxes(title="Average R per trade")
            st.plotly_chart(layout(fig, height=420, title="Average R by year and direction",
                                   barmode="group", hovermode="closest"),
                            use_container_width=True)

        st.plotly_chart(equity_fig({"Selected trades": t}, "Cumulative R for the selection"),
                        use_container_width=True)


# =====================================================================
# 3. Model
# =====================================================================

with tab_model:
    st.subheader("Model selection and what the model learned")
    left, right = st.columns(2)
    with left:
        names = {"logistic": "Logistic regression", "random_forest": "Random forest",
                 "gradient_boosting": "Gradient boosting"}
        ms = pd.DataFrame([{"model": names[k], "cv": v["cv_auc"], "std": v["cv_std"],
                            "val": v["val_auc"]} for k, v in summary.items()])
        fig = go.Figure()
        fig.add_trace(go.Bar(x=ms["model"], y=ms["cv"], name="CV AUC (train, 4 folds, ± 1 std)",
                             marker_color=GRAY, error_y=dict(type="data", array=ms["std"])))
        fig.add_trace(go.Bar(x=ms["model"], y=ms["val"], name="Validation AUC", marker_color=BLUE,
                             text=[f"{v:.3f}" for v in ms["val"]], textposition="outside"))
        fig.add_hline(y=0.5, line_dash="dash", line_color=ORANGE, annotation_text="random = 0.50")
        fig.update_yaxes(range=[0.4, 0.75], title="ROC AUC")
        st.plotly_chart(layout(fig, title="Three classifiers (gradient boosting chosen)",
                               barmode="group", hovermode="closest"), use_container_width=True)
        st.caption("All three are within one CV standard deviation of each other; "
                   "gradient boosting has the best validation AUC.")
    with right:
        with st.spinner("Computing permutation importance on validation…"):
            imp = importance().head(12)[::-1]
        fig = go.Figure(go.Bar(y=imp.index, x=imp.values, orientation="h", marker_color=PURPLE))
        fig.update_xaxes(title="AUC drop when the feature is shuffled")
        st.plotly_chart(layout(fig, title="Top 12 features (permutation importance, validation)",
                               hovermode="closest"), use_container_width=True)

    st.markdown("#### Does a higher score mean a better trade?")
    c = st.columns([1, 1, 2])
    period = c[0].selectbox("Period", PERIODS, index=2, key="bucket_period")
    col = c[1].selectbox("Score", ["ev", "p"],
                         format_func=lambda s: {"ev": "EV (expected R)", "p": "p (win probability)"}[s])
    bins = c[2].slider("Number of groups", 3, 10, 5)
    pt = trades[trades["period"] == period]
    st.plotly_chart(bucket_fig(pt, col, bins, f"{period}: average R by {col} group"),
                    use_container_width=True)
    st.caption("A useful score rises from left to right. Compare Validation with Test: "
               "that difference is the core finding of the study.")

    st.markdown("#### Calibration: predicted vs actual win rate")
    q = pd.qcut(pt["p"].rank(method="first"), 8)
    cal = pt.groupby(q, observed=True).agg(pred=("p", "mean"), actual=("label", "mean"))
    lo, hi = float(cal.min().min()) - 0.05, float(cal.max().max()) + 0.05
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="perfect calibration",
                             line=dict(color=GRAY, dash="dash")))
    fig.add_trace(go.Scatter(x=cal["pred"], y=cal["actual"], mode="lines+markers", name="model",
                             line=dict(color=BLUE, width=2.2), marker=dict(size=9)))
    fig.update_xaxes(title="Predicted win probability", range=[lo, hi], tickformat=".0%")
    fig.update_yaxes(title="Actual win rate", range=[lo, hi], tickformat=".0%")
    st.plotly_chart(layout(fig, height=360, title=f"{period}: calibration (8 equal groups)",
                           hovermode="closest"), use_container_width=True)


# =====================================================================
# 4. Threshold simulator
# =====================================================================

with tab_sim:
    st.subheader("What if we had picked a different cut-off?")
    st.markdown(
        "The cut-off was chosen on **validation** (highest average R while keeping ≥ 25% of trades) "
        "and then frozen. Move it here to see how sensitive that choice is in each period."
    )
    c = st.columns([1, 3])
    period = c[0].radio("Period", PERIODS, index=2, key="sim_period")
    t = trades[trades["period"] == period]
    lo, hi = np.quantile(t["ev"], [0, 0.95])
    lo, hi = float(np.floor(lo * 100) / 100), float(np.ceil(hi * 100) / 100)
    th = c[1].slider("EV cut-off (take the trade if EV ≥ cut-off)", lo, hi,
                     float(np.clip(round(sel["threshold_a"], 3), lo, hi)), step=0.001,
                     format="%.3f", help="Starts at the frozen cut-off chosen on validation.")

    kept = t[t["ev"] >= th]
    m = st.columns(4)
    m[0].metric("Trades kept", f"{len(kept)} / {len(t)}", f"{len(kept) / len(t):.0%}", delta_color="off")
    m[1].metric("Every signal", fmt_r(t["r_multiple"].mean()))
    if len(kept):
        ci = lift_ci(period, th)
        m[2].metric("Kept trades", fmt_r(kept["r_multiple"].mean()))
        m[3].metric("Lift", fmt_r(ci["lift_mean_r"]),
                    f"95% CI [{ci['ci_low']:+.2f}, {ci['ci_high']:+.2f}]", delta_color="off")

    left, right = st.columns(2)
    with left:
        grid = np.unique(np.quantile(t["ev"], np.linspace(0, 0.95, 40)))
        curve = pd.DataFrame([{"th": g, "share": (t["ev"] >= g).mean(),
                               "avg_r": t.loc[t["ev"] >= g, "r_multiple"].mean()} for g in grid])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=curve["share"] * 100, y=curve["avg_r"], mode="lines+markers",
                                 name="kept trades", line=dict(color=BLUE, width=2.2),
                                 customdata=curve["th"],
                                 hovertemplate="keep %{x:.0f}% (EV ≥ %{customdata:.2f}): "
                                               "%{y:+.3f}R<extra></extra>"))
        if len(kept):
            fig.add_trace(go.Scatter(x=[len(kept) / len(t) * 100], y=[kept["r_multiple"].mean()],
                                     mode="markers", name="your cut-off",
                                     marker=dict(size=14, color=ORANGE,
                                                 line=dict(color="white", width=2))))
        fig.add_hline(y=t["r_multiple"].mean(), line_dash="dash", line_color=GRAY,
                      annotation_text="every signal")
        fig.add_vline(x=25, line_dash="dot", line_color=GRAY, annotation_text="25% floor")
        fig.update_xaxes(title="Share of trades kept (%)", autorange="reversed")
        fig.update_yaxes(title="Average R per kept trade")
        st.plotly_chart(layout(fig, title=f"{period}: average R vs share kept", hovermode="closest"),
                        use_container_width=True)
    with right:
        st.plotly_chart(equity_fig({"Every signal": t, f"EV ≥ {th:.2f}": kept},
                                   f"{period}: cumulative R", shade_periods=False),
                        use_container_width=True)
    st.caption(f"Frozen cut-off: EV ≥ {sel['threshold_a']:.3f}. The lift CI here uses 2,000 bootstrap "
               "resamples (the report uses 10,000), so the last digit can differ.")


# =====================================================================
# 5. Trade list
# =====================================================================

with tab_trades:
    st.subheader("Every filled trade")
    c = st.columns([1, 1, 2])
    period = c[0].selectbox("Period", ["All"] + PERIODS, index=3, key="list_period")
    only_kept = c[1].checkbox("ML filter only")
    ticker = c[2].text_input("Ticker contains").strip().upper()

    t = trades if period == "All" else trades[trades["period"] == period]
    if only_kept:
        t = t[t["kept"]]
    if ticker:
        t = t[t["ticker"].str.contains(ticker, regex=False)]
    t = t.sort_values("signal_date", ascending=False).reset_index(drop=True)

    cols = ["ticker", "sector", "direction", "signal_date", "entry_date", "exit_date", "exit_reason",
            "holding_days", "planned_rr", "p", "ev", "kept", "r_multiple", "return_net"]
    event = st.dataframe(
        t[cols], hide_index=True, use_container_width=True, height=380,
        on_select="rerun", selection_mode="single-row", key="trade_table",
        column_config={
            "signal_date": st.column_config.DateColumn("signal"),
            "entry_date": st.column_config.DateColumn("entry"),
            "exit_date": st.column_config.DateColumn("exit"),
            "holding_days": st.column_config.NumberColumn("days"),
            "planned_rr": st.column_config.NumberColumn("R:R", format="%.2f"),
            "p": st.column_config.NumberColumn("p", format="%.2f"),
            "ev": st.column_config.NumberColumn("EV", format="%+.2f"),
            "kept": st.column_config.CheckboxColumn("ML keeps"),
            "r_multiple": st.column_config.NumberColumn("R", format="%+.2f"),
            "return_net": st.column_config.NumberColumn("net return", format="percent"),
        })
    st.caption(f"{len(t):,} trades. Click a row to see its levels.")

    rows = event.selection.rows if event is not None else []
    if rows and rows[0] < len(t):
        tr = t.iloc[rows[0]]
        st.markdown(f"#### {tr['ticker']} · {tr['direction']} · signal {tr['signal_date']:%Y-%m-%d}")
        c = st.columns(5)
        c[0].metric("Result", fmt_r(tr["r_multiple"]), tr["exit_reason"], delta_color="off")
        c[1].metric("Win probability p", f"{tr['p']:.2f}")
        c[2].metric("EV", fmt_r(tr["ev"]), "kept" if tr["kept"] else "filtered out", delta_color="off")
        c[3].metric("Streak length", f"{int(tr['streak_len'])} bars")
        c[4].metric("Planned R:R", f"{tr['planned_rr']:.2f}")

        fig = go.Figure()
        x0, x1 = tr["signal_date"], tr["exit_date"]
        for name, y, color, dash in [("target", tr["target"], BLUE, "dash"),
                                     ("planned entry", tr["planned_entry"], GRAY, "dot"),
                                     ("stop", tr["stop"], ORANGE, "dash")]:
            fig.add_trace(go.Scatter(x=[x0, x1], y=[y, y], mode="lines", name=f"{name} {y:.2f}",
                                     line=dict(color=color, dash=dash, width=2)))
        fig.add_trace(go.Scatter(x=[tr["entry_date"], tr["exit_date"]],
                                 y=[tr["fill_price"], tr["exit_price"]], mode="lines+markers+text",
                                 name="trade", text=["fill", f"exit ({tr['exit_reason']})"],
                                 textposition="top center",
                                 line=dict(color=PURPLE, width=3), marker=dict(size=11)))
        fig.update_yaxes(title="Price")
        fig.update_xaxes(tickformat="%b %d, %Y", dtick=86400000 * 2)
        st.plotly_chart(layout(fig, height=340, title="Planned levels and what happened",
                               hovermode="closest"), use_container_width=True)

        with st.expander("Features the model saw at the signal close"):
            st.dataframe(tr[FEATURE_COLS].astype(float).round(3).rename("value").to_frame(),
                         use_container_width=True)
