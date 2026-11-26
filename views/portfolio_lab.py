import numpy as np
import pandas as pd
import streamlit as st

from core import energy_ui as E
from core import gwp3_ui as U
from core import ui_components as ui
from core.energy import charts as EC
from core.energy import portfolio as PF
from core.energy import risk as R

ui.page_header("Portfolio risk lab", "Build an energy basket, then stress it: VaR/ES, risk contributions, oil shocks and regime scenarios.", "Industry layer")
d = E.load_panel(allow_autodemo=True)
if d is None:
    st.stop()
E.banner(d)
ex = d.exposures
DEF = {"seg": sorted(ex.segment.unique()), "n": 15, "rank": "Highest oil beta", "w": "Equal weight", "lvl": 0.95, "shock": -20, "mkt": -10, "hor": 10}
for k, v in DEF.items():
    st.session_state.setdefault(f"pf.{k}", v)
def _rst():
    for k, v in DEF.items():
        st.session_state[f"pf.{k}"] = v
    st.session_state.pop("pf.custom", None)
with st.expander("⚙️ Basket & scenario parameters", expanded=True):
    r1 = st.columns([3, 1, 2, 2, 1])
    segs = r1[0].multiselect("Segments", DEF["seg"], key="pf.seg")
    n = r1[1].slider("Companies", 3, 60, key="pf.n")
    rank = r1[2].selectbox("Pick by", ["Highest oil beta", "Lowest oil beta", "Lowest volatility", "Highest volatility", "Highest R² to oil"], key="pf.rank")
    wm = r1[3].selectbox("Weighting", ["Equal weight", "Inverse volatility", "Market-cap weight", "Custom"], key="pf.w")
    r1[4].button("↺ Reset all", on_click=_rst, key="pf.reset")
    r2 = st.columns(4)
    lvl = r2[0].select_slider("Confidence", [0.90, 0.95, 0.975, 0.99], key="pf.lvl")
    shock = r2[1].slider("Oil shock (%)", -50, 50, key="pf.shock")
    mkt = r2[2].slider("Market shock (%)", -30, 30, key="pf.mkt")
    hor = r2[3].slider("VaR horizon (days)", 1, 30, key="pf.hor")
pool = ex[ex.segment.isin(segs)]
key = {"Highest oil beta": ("beta_oil", False), "Lowest oil beta": ("beta_oil", True), "Lowest volatility": ("ann_vol", True),
       "Highest volatility": ("ann_vol", False), "Highest R² to oil": ("r2", False)}[rank]
tk = list(pool.sort_values(key[0], ascending=key[1]).index[:n])
if len(tk) < 3:
    st.warning("Pick at least 3 companies (widen the segment filter)."); st.stop()
custom = None
if wm == "Custom":
    base = pd.DataFrame({"ticker": tk, "weight": 1.0 / len(tk)})
    ed = st.data_editor(st.session_state.get("pf.custom", base), hide_index=True, key="pf.editor", width="stretch")
    st.session_state["pf.custom"] = ed
    custom = dict(zip(ed.ticker, ed.weight))
caps = ex["market_cap"] if "market_cap" in ex else None
try:
    w = PF.make_weights(wm, tk, d.rets, caps, custom)
except ValueError as e:
    st.error(str(e)); st.stop()
if wm == "Market-cap weight" and (caps is None or caps.reindex(tk).isna().any()):
    st.info("Market caps are not available for every selected company — fell back to equal weight.")
r = PF.portfolio_returns(d.rets, w)
v = PF.var_es(r, lvl); rc = PF.risk_contributions(d.rets, w)
ui.kpis([("Annualised volatility", f"{100*rc.attrs['portfolio_vol']:.1f}%", "Ledoit-Wolf covariance", "acc"),
         (f"1-day VaR {lvl:.0%}", f"{100*v['hist_VaR']:.2f}%", f"ES {100*v['hist_ES']:.2f}% (historical)", "bear"),
         ("Diversification ratio", f"{rc.attrs['diversification_ratio']:.2f}", "weighted stand-alone vol ÷ portfolio vol", ""),
         ("Effective N", f"{rc.attrs['effective_n']:.1f}", f"of {len(tk)} holdings", "stag")])
t1, t2, t3, t4 = st.tabs(["Risk & VaR", "Risk contributions", "Oil & market shocks (3D)", "Holdings"])
with t1:
    a, b = st.columns(2)
    a.plotly_chart(EC.fig_hist_var(r, v["hist_VaR"], v["hist_ES"], lvl), width="stretch")
    bv = PF.bootstrap_var(r, hor, 5000, lvl)
    b.dataframe(pd.DataFrame({"1-day": [v["hist_VaR"], v["normal_VaR"], v["cf_VaR"]], f"{hor}-day bootstrap": [bv["VaR"], np.nan, np.nan]},
                             index=["Historical VaR", "Normal VaR", "Cornish-Fisher VaR"]).style.format("{:.2%}", na_rep="—"), width="stretch")
    b.caption(f"Skew {v['skew']:.2f}, excess kurtosis {v['excess_kurtosis']:.2f}; {hor}-day bootstrap ES {bv['ES']:.2%}. Fat tails make the normal VaR optimistic.")
with t2:
    st.plotly_chart(EC.fig_contrib(rc), width="stretch")
    st.dataframe(rc.style.format({"weight": "{:.1%}", "pct_of_risk": "{:.1%}", "risk_contribution": "{:.3f}", "stand_alone_vol": "{:.1%}"}), width="stretch")
with t3:
    sh = PF.oil_shock(ex, w, shock / 100)
    bo = float((w * ex["beta_oil"].reindex(w.index)).sum()); bm = float((w * ex["beta_mkt"].reindex(w.index)).sum())
    imp = 100 * (bo * shock / 100 + bm * mkt / 100)
    ui.kpis([("Basket oil β", f"{bo:.2f}", "weighted", ""), ("Basket market β", f"{bm:.2f}", "weighted", ""),
             (f"Impact: oil {shock:+d}%, market {mkt:+d}%", f"{imp:+.1f}%", "linear, first-order", "bear" if imp < 0 else "bull")])
    st.plotly_chart(EC.fig3d_shock_surface(bo, bm), width="stretch")
    st.dataframe(sh.sort_values("contribution").style.format({"weight": "{:.1%}", "beta_oil": "{:.2f}", "impact": "{:.1%}", "contribution": "{:.2%}"}), width="stretch")
    reg = R.map_regimes_to_days(E.monthly_regimes(), d.rets.index)
    rs = R.regime_stats(d.rets, reg, tk)
    if not rs.empty:
        g = rs.assign(wr=lambda x: x.ann_return * x.ticker.map(w)).groupby("regime")["wr"].sum()
        st.markdown("**Basket annualised return in each oil regime (history, weights as above)**")
        st.dataframe(g.to_frame("ann. return").style.format("{:.1%}"), width="stretch")
    ui.callout("warn", "Scenario ≠ forecast", "The surface applies historical betas linearly. Real shocks are non-linear, betas drift, and correlations rise in crises.")
with t4:
    h = ex.loc[tk, [c for c in ["name", "segment", "beta_oil", "ann_vol", "ES95_1d"] if c in ex]].assign(weight=w)
    st.dataframe(h.style.format({"weight": "{:.1%}", "beta_oil": "{:.2f}", "ann_vol": "{:.1%}", "ES95_1d": "{:.2%}"}), width="stretch")
    st.download_button("⬇ Download holdings & risk (CSV)", rc.join(h[["name", "segment"]] if "name" in h else h[["segment"]]).to_csv().encode(), "basket_risk.csv", "text/csv")
ui.disclaimer()
