"""Plotly charts for the energy-industry layer (dark theme, labelled axes)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .. import config as C
from ..charts import _layout
from ..gwp3_charts import _scene

T = C.THEME
SEG_COLORS = {"Integrated": "#22D3EE", "E&P": "#F472B6", "Midstream": "#A3E635", "Refining & Marketing": "#FBBF24",
              "Oilfield Services": "#A78BFA", "Coal & Uranium": "#FB923C", "Other energy": "#94A3B8"}


def fig3d_exposure(ex: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for seg, d in ex.groupby("segment"):
        fig.add_trace(go.Scatter3d(x=d["beta_oil"], y=d["beta_mkt"], z=100 * d["ann_vol"], mode="markers", name=seg,
                                   text=d.index, marker=dict(size=5, color=SEG_COLORS.get(seg, "#94A3B8"), opacity=.85),
                                   hovertemplate="%{text}<br>oil β %{x:.2f}<br>market β %{y:.2f}<br>vol %{z:.0f}%<extra>" + seg + "</extra>"))
    return _scene(fig, "3D exposure map — oil beta × market beta × volatility", "Oil β (per 1.0 oil return)", "Market β", "Ann. volatility (%)")


def fig_segment_box(ex: pd.DataFrame, col: str = "beta_oil", label: str = "Oil beta") -> go.Figure:
    fig = go.Figure()
    for seg, d in ex.groupby("segment"):
        fig.add_trace(go.Box(y=d[col], name=seg, marker_color=SEG_COLORS.get(seg, "#94A3B8"), boxpoints="outliers"))
    return _layout(fig, f"{label} by segment", "Segment", label, 380, legend=False)


def fig_bar_rank(s: pd.Series, title: str, ytitle: str, n: int = 25, color: str = "#22D3EE") -> go.Figure:
    s = s.dropna().sort_values(ascending=False).head(n)
    fig = go.Figure(go.Bar(x=s.index, y=s.values, marker_color=color))
    return _layout(fig, title, "Company", ytitle, 340, legend=False)


def fig_dual_line(a: pd.Series, b: pd.Series, na: str, nb: str, title: str, shade: pd.Series | None = None) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=a.index, y=a.values, name=na, line=dict(color="#22D3EE", width=2)))
    fig.add_trace(go.Scatter(x=b.index, y=b.values, name=nb, yaxis="y2", line=dict(color="#F472B6", width=2)))
    fig.update_layout(yaxis2=dict(overlaying="y", side="right", showgrid=False, title=nb))
    if shade is not None:
        col = {"Bear": "rgba(248,113,113,.12)", "Bull": "rgba(52,211,153,.12)"}
        s = shade.reindex(a.index, method="ffill")
        runs = (s != s.shift()).cumsum()
        for _, g in s.groupby(runs):
            if g.iloc[0] in col:
                fig.add_vrect(x0=g.index[0], x1=g.index[-1], fillcolor=col[g.iloc[0]], line_width=0)
    return _layout(fig, title, "Date", na, 380)


def fig_hist_var(r: pd.Series, var: float, es: float, level: float) -> go.Figure:
    fig = go.Figure(go.Histogram(x=100 * r, nbinsx=60, marker_color="#A78BFA", opacity=.85))
    fig.add_vline(x=100 * var, line_color="#FBBF24", annotation_text=f"VaR {level:.0%}")
    fig.add_vline(x=100 * es, line_color="#F87171", annotation_text="ES")
    return _layout(fig, "Distribution of daily portfolio returns", "Daily return (%)", "Days", 340, legend=False)


def fig_contrib(rc: pd.DataFrame, n: int = 20) -> go.Figure:
    d = rc.sort_values("pct_of_risk", ascending=False).head(n)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=d.index, y=100 * d["weight"], name="Weight %", marker_color="#22D3EE"))
    fig.add_trace(go.Bar(x=d.index, y=100 * d["pct_of_risk"], name="Share of risk %", marker_color="#F472B6"))
    fig.update_layout(barmode="group")
    return _layout(fig, "Weight vs share of portfolio risk (Euler contribution)", "Company", "%", 360)


def fig3d_shock_surface(beta_p_oil: float, beta_p_mkt: float) -> go.Figure:
    oil = np.linspace(-.5, .5, 21); mkt = np.linspace(-.3, .3, 13)
    z = 100 * (beta_p_oil * oil[None, :] + beta_p_mkt * mkt[:, None])
    fig = go.Figure(go.Surface(z=z, x=100 * oil, y=100 * mkt, colorscale="RdYlGn", cmid=0,
                               contours=dict(z=dict(show=True, usecolormap=True, project_z=True)), colorbar=dict(title="%", thickness=14)))
    return _scene(fig, "Linear portfolio impact — oil shock × market shock", "Oil shock (%)", "Market shock (%)", "Portfolio impact (%)")
