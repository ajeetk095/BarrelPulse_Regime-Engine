import streamlit as st

from core import energy_ui as E
from core import gwp3_ui as U
from core import ui_components as ui
from core.energy import charts as EC
from core.energy import risk as R
from core import gwp3_charts as X

ui.page_header("Systemic risk monitor", "How tightly coupled is the energy sector? Absorption ratio and average correlation, shaded by oil regime.", "Industry layer")
d = E.load_panel(allow_autodemo=True)
if d is None:
    st.stop()
E.banner(d)
DEF = {"win": 250, "k": 0.2, "cw": 60, "step": 5, "shade": True}
for k, v in DEF.items():
    st.session_state.setdefault(f"sr.{k}", v)
def _rst():
    for k, v in DEF.items():
        st.session_state[f"sr.{k}"] = v
with st.expander("⚙️ Parameters", expanded=True):
    c = st.columns(5)
    win = c[0].slider("AR window (days)", 60, 500, step=10, key="sr.win")
    k = c[1].slider("Top PCs share", 0.05, 0.5, step=0.05, key="sr.k")
    cw = c[2].slider("Correlation window", 20, 250, step=10, key="sr.cw")
    step = c[3].select_slider("Step (days)", [1, 5, 10, 21], key="sr.step")
    shade = c[4].toggle("Shade oil regimes", key="sr.shade")
    st.button("↺ Reset all", on_click=_rst, key="sr.reset")
if len(d.rets) < win + 20:
    st.warning("History is shorter than the window — lower the window or load more history."); st.stop()
with st.spinner("Rolling PCA…"):
    ar = R.absorption_ratio(d.rets, win, k, step); ac = R.avg_pairwise_corr(d.rets, cw, step)
if ar.empty:
    st.warning("Too few companies with complete history for PCA."); st.stop()
snap = R.systemic_snapshot(ar, ac)
reg = R.map_regimes_to_days(E.monthly_regimes(), d.rets.index) if shade else None
ui.kpis([("Status (heuristic)", snap["status"], f"AR at {snap['ar_percentile']:.0%} of its own history", {"Stressed": "bear", "Elevated": "stag"}.get(snap["status"], "bull")),
         ("Absorption ratio", f"{snap['ar_now']:.1%}", f"top {k:.0%} of components", "acc"),
         ("Avg pairwise correlation", f"{snap['ac_now']:.2f}", f"{cw}-day window", ""), ("5-step AR change", f"{snap['ar_5d_change']:+.3f}", "per step", "")])
st.plotly_chart(EC.fig_dual_line(ar, ac.reindex(ar.index, method="nearest"), "Absorption ratio", "Avg correlation", "Sector coupling over time", reg), width="stretch")
st.subheader("3D: absorption ratio across window × components")
if st.button("Compute 3D grid", key="sr.grid"):
    import pandas as pd
    g = {}
    for kk in (0.1, 0.2, 0.3, 0.4):
        g[kk] = {w: R.absorption_ratio(d.rets, w, kk, 21).iloc[-1] for w in (60, 120, 250) if len(d.rets) >= w + 5}
    st.session_state["sr.g"] = pd.DataFrame(g)
if "sr.g" in st.session_state:
    st.plotly_chart(X.fig3d_surface(st.session_state["sr.g"].T, "Latest absorption ratio", "Window (days)", "Top-PC share", "AR", "Viridis", (0, 1)), width="stretch")
ui.callout("note", "Reading it", "A high or rising absorption ratio means a few common factors drive most sector variance — shocks propagate quickly and diversification within energy is weaker. Status thresholds (70th / 90th percentile of own history) are conventions, not estimated probabilities.")
ui.disclaimer()
