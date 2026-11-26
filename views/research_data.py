import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import gwp3_ui as U
from core import ui_components as ui
from core.charts import _layout
from core.research import analytics as A
from core.research import forecasting as F

ui.page_header("Research foundation (GWP1)", "Data dictionary, cleaning, stylised facts, risk metrics, causal skeleton and a forecasting baseline.", "GWP1 layer")


@st.cache_data(show_spinner="Loading the GWP1 research dataset…")
def _data():
    return A.get_all()

d = _data()
st.caption("Monthly data 2010-01 → 2024-12 (180 obs, 15 columns). Two series (NonOECD_Demand, US_Ref_Cap) were never retrieved and are not imputed.")
t1, t2, t3, t4, t5 = st.tabs(["Data dictionary", "Cleaning", "Stylised facts & risk", "Causal skeleton", "Forecast baseline"])
with t1:
    dd = A.data_dictionary_df()
    cat = st.multiselect("Category", sorted(dd["Economic category"].unique()), default=sorted(dd["Economic category"].unique()), key="rd.cat")
    q = st.text_input("Search", key="rd.q")
    v = dd[dd["Economic category"].isin(cat)]
    if q:
        v = v[v.apply(lambda r: q.lower() in " ".join(map(str, r.values)).lower(), axis=1)]
    st.dataframe(v, hide_index=True, width="stretch")
with t2:
    a, b = st.columns(2)
    a.markdown("**Missing-value report**"); a.dataframe(d.missing_report, width="stretch")
    b.markdown("**3×IQR outlier winsorisation log**"); b.dataframe(d.outlier_log, width="stretch")
    st.json({k: v for k, v in d.bad_data.items()})
    ui.callout("warn", "Caveat", "Winsorisation and interpolation use the full sample, which can leak future information into earlier months. The regime pipeline (GWP2/3) fits all transforms on training data only.")
with t3:
    col = st.selectbox("Series", [c for c in d.sterilized.columns if (d.sterilized[c] > 0).all()], index=0, key="rd.col")
    lvl = st.select_slider("VaR confidence", [0.95, 0.99], key="rd.lvl")
    ret = d.sterilized[col].pct_change().dropna()
    ds, rm, nt = A.descriptive_statistics(ret), A.risk_metrics(ret), A.normality_tests(ret)
    ui.kpis([("Ann. volatility", f"{ds['ann_vol_pct']:.1f}%", f"mean {ds['mean_pct']:.2f}%/month", "acc"), ("Skew / ex. kurtosis", f"{ds['skew']:.2f} / {ds['excess_kurtosis']:.1f}", "fat tails", "stag"),
             (f"VaR{int(lvl*100)}", f"{rm['VaR'+str(int(lvl*100))]:.1f}%", f"CVaR {rm['CVaR'+str(int(lvl*100))]:.1f}%", "bear"), ("Max drawdown", f"{rm['MaxDD']:.0f}%", "level series", "bear")])
    fig = go.Figure(go.Histogram(x=100 * ret, nbinsx=40, marker_color="#A78BFA")); fig.add_vline(x=rm["VaR" + str(int(lvl * 100))], line_color="#FBBF24")
    st.plotly_chart(_layout(fig, f"{col}: monthly simple returns", "Return (%)", "Months", 320, legend=False), width="stretch")
    st.dataframe(pd.DataFrame({k: v for k, v in nt.items() if isinstance(v, dict)}).T, width="stretch")
    st.caption("Ljung-Box on returns and squared returns shows autocorrelation and volatility clustering — the motivation for regime models.")
    st.dataframe(pd.concat(A.ljung_box(ret), axis=1, keys=["returns", "squared"]), width="stretch")
    corr = A.correlations_with_wti(d.sterilized)
    st.plotly_chart(_layout(go.Figure(go.Bar(x=corr.index, y=corr.values, marker_color="#22D3EE")), "Correlation with WTI (levels)", "Variable", "ρ", 320, legend=False), width="stretch")
with t4:
    alpha = st.select_slider("Significance level α", [0.01, 0.05, 0.10], value=0.05, key="rd.alpha")
    c = A.inferred_causality(d.sterilized, alpha=alpha)
    st.write("Skeleton edges (partial-correlation / PC-style, undirected evidence of conditional dependence):")
    st.dataframe(pd.DataFrame(c.edges, columns=["Variable A", "Variable B"]), hide_index=True, width="stretch")
    st.write("v-structures:", c.v_structures or "none")
    ui.callout("note", "Association, not causation", "Edges show conditional dependence in 180 monthly points. Orientation from v-structures is suggestive only.")
with t5:
    s = F.prepare_series(d.sterilized)
    h = st.select_slider("Horizon (months)", F.HORIZONS, value=12, key="rd.h")
    bt = F.backtest(s, h)
    ui.kpis([("Holt MAPE", f"{bt['holt_mape']:.1f}%", f"test {bt['test_months']} months", "acc"), ("Linear MAPE", f"{bt['linear_mape']:.1f}%", "comparison", ""),
             ("Holt direction hit", f"{bt['holt_dir_hit']:.0%}", "", ""), ("Linear direction hit", f"{bt['linear_dir_hit']:.0%}", "", "")])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(bt["train"].index), y=list(bt["train"].values), name="Train", line=dict(color="#94A3B8")))
    fig.add_trace(go.Scatter(x=list(bt["actual"].index), y=list(bt["actual"].values), name="Actual", line=dict(color="#ECEFF1")))
    fig.add_trace(go.Scatter(x=list(bt["actual"].index), y=list(bt["holt_fc"]), name="Holt", line=dict(color="#22D3EE", dash="dot")))
    fig.add_trace(go.Scatter(x=list(bt["actual"].index), y=list(bt["linear_fc"]), name="Linear", line=dict(color="#F472B6", dash="dot")))
    st.plotly_chart(_layout(fig, f"Walk-forward backtest — {h}-month hold-out (WTI USD/bbl)", "Month", "USD / bbl", 380), width="stretch")
    ui.callout("warn", "Baseline only", "Smoothing models extrapolate trends; compare with a naive last-value forecast before trusting them. Not investment advice.")
ui.disclaimer()
