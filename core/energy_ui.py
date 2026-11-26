"""Streamlit glue for the energy layer: data loading panel with caching and reset."""
from __future__ import annotations

import pandas as pd
import streamlit as st
from streamlit.runtime.scriptrunner import StopException

from .energy import prices as PR
from .energy import service as S
from .energy import universe as U

KEY = "energy.data"


def current() -> S.EnergyData | None:
    return st.session_state.get(KEY)


@st.cache_data(ttl=6 * 3600, show_spinner="Screening the energy sector…")
def _live_universe(max_n: int, region: str):
    return U.fetch_live_universe(max_n, region)


@st.cache_data(ttl=3 * 3600, show_spinner="Downloading prices (this can take a minute for large universes)…")
def _live_data(tickers: tuple, period: str):
    u = pd.DataFrame({"ticker": list(tickers)})
    return S.load_live(u.assign(name=u.ticker, segment="Other energy", source="cache"), period)


def _reset():
    st.session_state.pop(KEY, None)
    for k in ("eu.src", "eu.psrc", "eu.period", "eu.max_n", "eu.region"):
        st.session_state.pop(k, None)


def load_panel(allow_autodemo: bool = False) -> S.EnergyData | None:
    """Data-loading expander. Returns the loaded EnergyData (session-cached) or None."""
    d = current()
    with st.expander("📦 Data source · universe · history", expanded=d is None):
        a, b, c = st.columns(3)
        src = a.selectbox("Company universe", ["Bundled seed (~90 energy tickers)", "Live screener (500–1,000)", "Upload CSV"], key="eu.src")
        psrc = b.selectbox("Prices", ["Synthetic demo (offline)", "Live (Yahoo Finance)", "Upload price file"], key="eu.psrc")
        period = c.selectbox("History", ["1y", "2y", "3y", "5y"], index=2, key="eu.period")
        up_u = up_p = None
        max_n, region = 1000, "us"
        if src.startswith("Live"):
            x, y = st.columns(2)
            max_n = x.slider("Max companies", 100, 1000, 500, 100, key="eu.max_n")
            region = y.selectbox("Region", ["us", "gb", "ca", "au", "br", "in", ""], key="eu.region", format_func=lambda r: r or "global")
        if src == "Upload CSV":
            up_u = st.file_uploader("Ticker list (CSV: ticker[,name,segment])", type="csv", key="eu.up_u")
        if psrc == "Upload price file":
            up_p = st.file_uploader("Daily prices (CSV, first column date; must include CL=F and ^GSPC)", type="csv", key="eu.up_p")
        go, rs = st.columns([3, 1])
        rs.button("↺ Reset data", on_click=_reset, width="stretch")
        if go.button("Load data", type="primary", key="eu.go"):
            try:
                with st.spinner("Preparing universe, prices and exposures…"):
                    if src.startswith("Live"):
                        uni = _live_universe(max_n, region)
                    elif src == "Upload CSV":
                        if up_u is None:
                            st.error("Upload a ticker CSV first."); st.stop()
                        uni = U.parse_user_csv(up_u.getvalue())
                    else:
                        uni = U.load_seed()
                    if psrc.startswith("Synthetic"):
                        px = PR.synthetic_prices(list(uni.ticker), dict(zip(uni.ticker, uni.segment)))
                        st.session_state[KEY] = S.build(uni, px, "SYNTHETIC DEMO (not market data)", synthetic=True)
                    elif psrc.startswith("Live"):
                        st.session_state[KEY] = S.load_live(uni, period)
                    else:
                        if up_p is None:
                            st.error("Upload a price CSV first."); st.stop()
                        st.session_state[KEY] = S.load_uploaded(uni if src == "Upload CSV" else None, PR.parse_price_csv(up_p.getvalue()))
                st.rerun()
            except StopException:
                raise
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not load data: {type(exc).__name__}: {str(exc)[:250]}. "
                         "Live sources need internet access from the host; try the synthetic demo or upload a file.")
    d = current()
    if d is None and allow_autodemo:
        d = S.load_demo(); st.session_state[KEY] = d
    return d


def banner(d: S.EnergyData) -> None:
    from . import ui_components as ui
    if d.synthetic:
        st.error("**SYNTHETIC DEMO DATA — not market data.** Betas, correlations and risk numbers below illustrate the platform only. "
                 "Switch *Prices* to Live (Yahoo Finance) or upload your own file for real analysis.")
    ui.badges([(f"{len(d.exposures)} companies", "ok"), (d.price_source, "warn" if d.synthetic else "ok"),
               (f"{d.rets.index[0]:%d %b %Y} → {d.rets.index[-1]:%d %b %Y}", "info"), (f"loaded {d.loaded_utc}", "info")])
    if d.failed:
        with st.expander(f"{len(d.failed)} tickers returned no usable data (dropped)"):
            st.write(", ".join(d.failed))


@st.cache_resource(show_spinner="Computing the oil regime history…")
def monthly_regimes() -> pd.Series:
    """Causal (forward-filtered) monthly oil regimes from the GWP2/3 HMM on the latest bundled/cached data."""
    from . import gwp3_config as G
    from . import gwp3_pipeline as P
    return P.run_cached(G.GWP3Config(end="")).prep.regimes_filtered
