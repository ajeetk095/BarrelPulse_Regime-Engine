# Data sources
| Data | Source | Mode |
|---|---|---|
| Monthly macro/WTI | FRED series, bundled snapshot (`data/`) | computed offline; refreshable live |
| Daily market tape | FRED public CSV or API key → EIA (API key) → Yahoo (yfinance) | first provider that answers; origin shown |
| GWP1 raw series | `data/gwp1/raw_data.csv` (from the GWP1 project) | bundled |
| Energy universe | (a) `data/universe/seed_energy_universe.csv`, 88 names, **unverified**; (b) live Yahoo Finance Energy-sector screener (`yf.screen`, up to 1,000); (c) your CSV (ticker, name, segment, …) | user choice |
| Company prices | yfinance in chunks; or uploaded price CSV; or **synthetic demo** | default is synthetic |
Check each provider's terms before redistribution. Licensed index-constituent data is recommended for any investor-grade universe.
Secrets: `FRED_API_KEY`, `EIA_API_KEY` via Streamlit secrets or environment only (see `.env.example`, `.streamlit/secrets.toml.example`).
