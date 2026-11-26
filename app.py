"""BarrelPulse — GWP3 · entry point.  Run: streamlit run app.py"""
import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import ui_components as ui  # noqa: E402

st.set_page_config(page_title="BarrelPulse — Energy Risk Intelligence", page_icon=":material/oil_barrel:", layout="wide")
from core import gwp3_ui as U  # noqa: E402
U.inject_theme()

pages = {
    "Command": [
        st.Page("views/home.py", title="Command Center", icon=":material/dashboard:", default=True),
        st.Page("views/live_market.py", title="Live Market", icon=":material/sensors:"),
    ],
    "Energy industry": [
        st.Page("views/energy_universe.py", title="Energy Universe", icon=":material/oil_barrel:"),
        st.Page("views/portfolio_lab.py", title="Portfolio Risk Lab", icon=":material/calculate:"),
        st.Page("views/systemic_risk.py", title="Systemic Risk", icon=":material/hub:"),
    ],
    "Regime engine (GWP2/3)": [
        st.Page("views/simulation_lab.py", title="Simulation Lab", icon=":material/science:"),
        st.Page("views/scenario.py", title="Scenario Explorer", icon=":material/tune:"),
        st.Page("views/forecasting.py", title="Forecasting Results", icon=":material/query_stats:"),
        st.Page("views/risk.py", title="Risk & Robustness", icon=":material/shield:"),
    ],
    "Research & validation": [
        st.Page("views/research_data.py", title="Research Foundation (GWP1)", icon=":material/menu_book:"),
        st.Page("views/data_splits.py", title="Data & Splits", icon=":material/database:"),
        st.Page("views/validation.py", title="Validation & Replication", icon=":material/fact_check:"),
        st.Page("views/improvements.py", title="Model Improvements", icon=":material/build:"),
        st.Page("views/contributions.py", title="Contributions", icon=":material/checklist:"),
    ],
    "About": [
        st.Page("views/discussion.py", title="Discussion", icon=":material/forum:"),
        st.Page("views/methodology.py", title="Methodology & Data", icon=":material/rule:"),
        st.Page("views/about.py", title="About", icon=":material/info:"),
        st.Page("views/developer.py", title="Developer & Contact", icon=":material/person:"),
    ],
}
with st.sidebar:
    st.markdown("### Barrel**Pulse**")
    st.caption("Energy Risk Intelligence Platform")
    st.caption("Built on MScFE 660 GWP1–GWP3 · Group 14660")
    st.caption("Academic research — not investment advice.")
st.navigation(pages, expanded=True).run()
