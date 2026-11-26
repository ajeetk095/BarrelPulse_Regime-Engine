import streamlit as st

from core import energy_ui as E
from core import gwp3_charts as X
from core import gwp3_config as G
from core import gwp3_pipeline as P
from core import gwp3_ui as U
from core import ui_components as ui

cfg = G.GWP3Config(end="")
res = U.safe_run(cfg)
ui.page_header("BarrelPulse", "Energy Risk Intelligence Platform — oil regimes, macro dependencies and energy-company risk in one place.", "GWP1 + GWP2 + GWP3 · Ajeet Kumar")
if res is None:
    st.stop()
U.data_banner(cfg)
v = P.latest_view(cfg)
m_t = res.metrics["test"]
d = E.current()
ui.kpis([("Oil regime now", v["regime"], f"{v['months_in_regime']} month(s) · to {v['month']:%b %Y}", {"Bear": "bear", "Bull": "bull"}.get(v["regime"], "stag")),
         ("P(stay) next month", f"{v['persist_prob']:.0%}", "HMM self-transition", "acc"),
         ("Model vs naive (test)", f"{U.pct(m_t['accuracy'])} vs {U.pct(m_t['majority_acc'])}", "network vs majority-class", "bear" if m_t["accuracy"] < m_t["majority_acc"] else "bull"),
         ("Energy universe", f"{len(d.exposures)} loaded" if d else "not loaded", "synthetic demo" if d and d.synthetic else ("live/uploaded" if d else "open Energy Universe"), "stag")])
a, b = st.columns([3, 2])
a.plotly_chart(X.fig3d_feature_space(res.prep.raw, res.prep.regimes_viterbi), width="stretch")
b.plotly_chart(X.fig_next_probs(v["filtered"], v["hmm_next"], v["bn_next"]), width="stretch")
st.subheader("Three layers, one platform")
ui.cards([("1 · Research foundation (GWP1)", "Data dictionary, 3×IQR cleaning, stylised facts, VaR/CVaR, causal skeleton and a forecasting baseline on 15 macro/market series."),
          ("2 · Regime engine (GWP2/3)", "3-state Gaussian HMM + Bayesian network; validation-only model selection; baselines; live monitor; simulations."),
          ("3 · Energy industry layer", "Exposures of 90–1,000 energy companies to oil and the market, regime-conditional behaviour, tail betas, systemic coupling, portfolio VaR/ES and stress tests.")], per_row=3)
st.subheader("Where to go")
ui.cards([("📡 Live Market", "Daily WTI/VIX/USD tape and today's regime read-out."), ("🛢️ Energy Universe", "Screen companies by oil beta, volatility and tail risk, in 3D."),
          ("🧮 Portfolio Risk Lab", "Basket VaR/ES, risk contributions, oil/market shock surface."), ("🕸️ Systemic Risk", "Absorption ratio and correlation, shaded by oil regime."),
          ("🧪 Simulation Lab", "Change every model parameter and time range."), ("📚 Research & Validation", "GWP1 data/facts and the GWP2/3 replication and honesty checks.")], per_row=3)
ui.callout("warn", "Honest status", "The regime model does not beat a naive 'most common regime' rule on held-out months. Company analytics are descriptive risk measures from historical betas; they are not forecasts, signals or advice. Energy-layer screens show real results only when loaded from Live or uploaded data — the default is a labelled synthetic demo.")
U.insight("Platform read-out", f"{v['regime']} oil regime, {v['months_in_regime']} month(s) long, to {v['month']:%b %Y}.", f"HMM next-month: {v['hmm_next'].round(2).to_dict()}.",
          "Regimes persist; use as context for risk monitoring.", "Links macro state to sector risk pages.", "Monthly resolution; small samples; unsupervised labels.", U.stamp(res))
ui.disclaimer()
