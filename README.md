# BarrelPulse — Energy Risk Intelligence Platform

*Read the regime. Feel the barrel.*

MScFE 660 · Group 14660 · Developer: **Ajeet Kumar** — *Bridging code & capital.*
Academic research. **Not investment advice.**

BarrelPulse combines three group research stages into one Streamlit platform:

| Layer | Origin | What it does |
|---|---|---|
| Research foundation | GWP1 | 15 macro/market series, 3×IQR cleaning, stylised facts, VaR/CVaR, causal skeleton, forecast baseline |
| Regime engine | GWP2 + GWP3 | 3-state Gaussian HMM (Bear/Stagnant/Bull) + Bayesian network (BIC/K2/BDeu), validation-only selection, baselines |
| Energy industry layer | new | Up to 1,000 energy companies: oil/market betas, downside & tail betas, absorption ratio, portfolio VaR/ES, Euler risk contributions, shock surfaces |

## Quick start
```bash
pip install -r requirements.txt
streamlit run app.py
pip install -r requirements-dev.txt && python -m pytest tests -q
```

## Honest status (read before presenting)
* **Computed** numbers come from the bundled snapshot or live data and are labelled so; **recorded** notebook numbers and **synthetic** demo data are labelled separately.
* The regime network **does not beat the majority-class baseline** on the held-out months (72.0% vs 72.0%, n=25).
* The energy layer defaults to a **synthetic demo panel**. The 88-name seed universe is unverified. A real 500–1,000 universe needs the live Yahoo screener, your own CSV, or a licensed source.
* Live providers (FRED/EIA/Yahoo) and Gmail sending were **not testable in the build sandbox**; they are verified only with mocks.
* **Nothing has been deployed** by the build. Netlify hosts only the static landing page; Streamlit Community Cloud runs the app.

## Docs
`docs/USER_GUIDE.md` · `ARCHITECTURE.md` · `METHODS.md` · `DATA_SOURCES.md` · `DEPLOYMENT.md` · `TESTING_REPORT.md` · `SECURITY_AUDIT.md` · `LIMITATIONS.md` · `INVESTOR_BRIEF.md` · `GITHUB_DESCRIPTION.md` · `BarrelPulse_Investor_Deck.pptx`

Contact: ajeetk095@gmail.com · [GitHub](https://github.com/ajeetk095) · [LinkedIn](https://www.linkedin.com/in/ajeek095/)
