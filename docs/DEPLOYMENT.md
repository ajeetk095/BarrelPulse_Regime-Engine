# Deployment (guide — not performed by the build)
## 1. GitHub
```bash
git init && git add . && git commit -m "BarrelPulse platform"
git branch -M main && git remote add origin https://github.com/ajeetk095/BarrelPulse.git && git push -u origin main
```
Confirm `git status` shows no `.env` / `secrets.toml`.
## 2. Streamlit Community Cloud (the app)
share.streamlit.io → Create app → repo, branch `main`, file `app.py`, Python 3.12. Optional **Secrets**: `FRED_API_KEY`, `EIA_API_KEY`, and Gmail settings for the contact form (see `core/contact.py` / `.streamlit/secrets.toml.example`; use a Gmail app password, never your login password).
## 3. Netlify (static landing page only)
Netlify cannot run Streamlit. After the app has a URL:
```bash
python scripts/build_static_site.py --app-url https://YOUR-APP.streamlit.app
```
Then in Netlify: *Add new site → Import from Git* (publish dir `netlify`, from `netlify.toml`) or drag the `netlify/` folder. The page shows today's read-out and links/embeds the app (embedding works only if Streamlit allows it for your app; the link always works).
## 4. After deploy
Open each page, press ↺ Reset all, switch to Live data, test the contact form with a real send, and load a real universe (screener or CSV) in Energy Universe.
