# Architecture
```
app.py (st.navigation, 5 groups, 19 pages)  ── views/*.py (thin UI)
   │
   ├─ core/research/   GWP1: analytics.py (cleaning, stylised facts, VaR/CVaR, causal skeleton), forecasting.py (Holt vs linear)
   ├─ core/gwp3_*      regime pipeline: config, pipeline (prepare/run/sweeps), charts, ui, contributions
   ├─ core/hmm_engine, bn_engine   Gaussian HMM (hmmlearn) and discrete Bayesian network (own hill-climb + exact inference)
   ├─ core/data_gwp2, data_sources, live_monitor   bundled snapshot + FRED→EIA→Yahoo ordered live fetch, cache fallback
   ├─ core/energy/     universe.py, prices.py, risk.py, portfolio.py, service.py, charts.py
   ├─ core/energy_ui.py   session-state panel loader, data-origin banner, monthly regime → daily mapping
   └─ core/contact.py, secrets.py   Gmail form (secrets from env/Streamlit secrets only)
netlify/   static landing page (index.html + site_data.json/.js built by scripts/build_static_site.py)
```
**Reuse:** the energy layer consumes the regime pipeline's labels (`monthly_regimes`) and the GWP1 cleaning functions; no model code is duplicated. Heavy steps use `st.cache_data`/`cache_resource`.
**Data flow:** universe (seed / live screener / CSV) → prices (yfinance in chunks, CSV, or synthetic) → exposures & risk → regime-conditional statistics → portfolio and systemic pages.
**Scale:** tests run the full risk stack on 1,000 tickers.
