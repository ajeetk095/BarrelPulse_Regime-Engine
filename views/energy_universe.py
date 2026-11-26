import pandas as pd
import streamlit as st

from core import energy_ui as E
from core import gwp3_ui as U
from core import ui_components as ui
from core.energy import charts as EC
from core.energy import risk as R

ui.page_header("Energy universe", "Screen hundreds of energy companies by oil sensitivity, market beta, volatility and tail risk.", "Industry layer")
d = E.load_panel(allow_autodemo=True)
if d is None:
    st.stop()
E.banner(d)
ex = d.exposures
st.subheader("Filters")
DEF = {"seg": sorted(ex.segment.unique()), "beta": (float(ex.beta_oil.min()), float(ex.beta_oil.max())), "vol": (0.0, 150.0), "q": ""}
for k, v in DEF.items():
    st.session_state.setdefault(f"eu.f.{k}", v)
def _rf():
    for k, v in DEF.items():
        st.session_state[f"eu.f.{k}"] = v
c = st.columns([3, 3, 3, 2, 1])
segs = c[0].multiselect("Segments", DEF["seg"], key="eu.f.seg")
lo, hi = DEF["beta"]
bt = c[1].slider("Oil beta range", float(lo), float(hi) + 1e-6, key="eu.f.beta") if hi > lo else (lo, hi)
vol = c[2].slider("Annualised volatility (%)", 0.0, 150.0, key="eu.f.vol")
q = c[3].text_input("Search ticker / name", key="eu.f.q")
c[4].button("↺ Reset", on_click=_rf, key="eu.f.reset")
f = ex[ex.segment.isin(segs) & ex.beta_oil.between(*bt) & (100 * ex.ann_vol).between(*vol)]
if q:
    m = f.index.str.contains(q, case=False) | f.get("name", pd.Series("", index=f.index)).astype(str).str.contains(q, case=False)
    f = f[m]
if f.empty:
    st.warning("No companies match these filters."); st.stop()
ui.kpis([("Companies shown", str(len(f)), f"of {len(ex)} loaded", "acc"), ("Median oil β", f"{f.beta_oil.median():.2f}", "per 1.0 oil return", ""),
         ("Median ann. vol", f"{100*f.ann_vol.median():.0f}%", "daily-return based", "stag"), ("Median 1-day ES95", f"{100*f.ES95_1d.median():.1f}%", "historical", "bear")])
t1, t2, t3, t4 = st.tabs(["3D exposure map", "Rankings", "Regime & tail behaviour", "Table / export"])
with t1:
    st.plotly_chart(EC.fig3d_exposure(f), width="stretch")
    st.caption("Betas from a two-factor OLS (WTI front-month futures, S&P 500) on daily log-returns. Rotate / zoom / click legend to isolate a segment.")
with t2:
    a, b = st.columns(2)
    n = st.slider("Companies per chart", 10, 50, 25, key="eu.n")
    a.plotly_chart(EC.fig_bar_rank(f["beta_oil"], "Highest oil beta", "Oil β", n), width="stretch")
    b.plotly_chart(EC.fig_bar_rank(-f["beta_oil"], "Lowest oil beta (negated for ranking)", "−Oil β", n, "#A3E635"), width="stretch")
    st.plotly_chart(EC.fig_segment_box(f), width="stretch")
with t3:
    names = st.multiselect("Companies (up to 30)", list(f.index), default=list(f.sort_values("beta_oil", ascending=False).index[:6]), max_selections=30, key="eu.sel")
    a, b = st.columns(2)
    if names:
        reg = R.map_regimes_to_days(E.monthly_regimes(), d.rets.index)
        rs = R.regime_stats(d.rets, reg, names)
        if not rs.empty:
            piv = rs.pivot(index="ticker", columns="regime", values="beta_oil")
            a.markdown("**Oil beta by oil regime** (regime from the GWP2/3 HMM, causal labels mapped to days)")
            a.dataframe(piv.style.format("{:.2f}"), width="stretch")
            b.markdown("**Annualised return by regime**")
            b.dataframe(rs.pivot(index="ticker", columns="regime", values="ann_return").style.format("{:.0%}"), width="stretch")
        if st.button("Compute tail betas (5% quantile regression)", key="eu.qb"):
            with st.spinner("Quantile regressions…"):
                st.session_state["eu.qbres"] = R.quantile_beta(d.rets, names, 0.05)
        qb = st.session_state.get("eu.qbres")
        if qb is not None and not qb.empty:
            j = qb.join(ex[["beta_oil"]]); j["tail − mean β"] = j["beta_q05"] - j["beta_oil"]
            st.dataframe(j.style.format("{:.2f}"), width="stretch")
            st.caption("A larger tail β than mean β means the company falls disproportionately in the worst oil days.")
with t4:
    cols = [c for c in ["name", "segment", "beta_oil", "t_oil", "beta_mkt", "r2", "ann_vol", "idio_vol", "downside_beta_oil", "VaR95_1d", "ES95_1d", "max_drawdown", "ann_return", "n_obs"] if c in f]
    st.dataframe(f[cols].sort_values("beta_oil", ascending=False).style.format({c: "{:.3f}" for c in cols if c not in ("name", "segment", "n_obs")}), width="stretch", height=420)
    st.download_button("⬇ Download exposures (CSV)", f[cols].to_csv().encode(), "energy_exposures.csv", "text/csv")
ui.callout("note", "How to read this", "Oil β is the average % move of the stock per 1% move in WTI futures after controlling for the market. It is estimated from history and can change; low R² means oil explains little of the stock's moves.")
ui.disclaimer()
