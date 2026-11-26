# Security audit (2026-11-26)
* **bandit 1.9.4** over `core views app.py scripts` (5,344 LOC): 0 high, 0 medium, **3 low** — B112 ×2 (`core/energy/prices.py`, `core/energy/risk.py`: a failed ticker chunk/regression is skipped) and B110 ×1 (`core/research/forecasting.py`: forecasting falls back to the raw series). These are deliberate fault-tolerance, left in place.
* **pip-audit** on `requirements.txt`: no known vulnerabilities (against advisory data reachable at run time; CI reruns it).
* **Secrets:** read only from Streamlit secrets/environment, never logged or written; `.env` and `secrets.toml` git-ignored; a test scans source for hard-coded credentials. Use a Gmail app password for the contact form.
* **Network:** fixed provider hosts; timeouts; failures caught and shown as messages. User CSV uploads are parsed as data only.
* **Limits:** static scan + dependency audit, not a penetration test; Streamlit/Netlify platform security not assessed. No claim of being "hack-proof".
