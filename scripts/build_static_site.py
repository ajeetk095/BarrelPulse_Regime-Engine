"""Generate netlify/site_data.json from the real pipeline (bundled data). Run locally: python scripts/build_static_site.py
Optionally: --app-url https://your-app.streamlit.app  (written into the page config)."""
from __future__ import annotations

import argparse, json, os, sys
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--app-url", default="")
    a = ap.parse_args()
    from core import gwp3_config as G, gwp3_pipeline as P
    from core.research import analytics as A
    cfg = G.GWP3Config(end="")
    r = P.run(cfg); v = P.latest_view(cfg); mt, mv = r.metrics["test"], r.metrics["val"]
    d = A.get_all(); ret = d.sterilized["WTI_Spot"].pct_change().dropna()
    ds, rm = A.descriptive_statistics(ret), A.risk_metrics(ret)
    out = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
           "app_url": a.app_url,
           "regime": {"month": f"{v['month']:%b %Y}", "now": v["regime"], "months_in_regime": v["months_in_regime"],
                      "p_stay": round(v["persist_prob"], 3), "next": {k: round(float(x), 3) for k, x in v["hmm_next"].items()}},
           "model": {"val_acc": round(mv["accuracy"], 3), "val_major": round(mv["majority_acc"], 3), "test_acc": round(mt["accuracy"], 3),
                     "test_major": round(mt["majority_acc"], 3), "test_n": mt["n"], "score": r.selected},
           "gwp1": {"n": ds["n"], "ann_vol_pct": round(ds["ann_vol_pct"], 1), "excess_kurtosis": round(ds["excess_kurtosis"], 1),
                    "var95": round(rm["VaR95"], 1), "cvar95": round(rm["CVaR95"], 1), "max_dd": round(rm["MaxDD"], 0)},
           "data_note": "Bundled FRED snapshot (monthly). Static summary; the live app recomputes."}
    path = os.path.join(ROOT, "netlify", "site_data.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    with open(os.path.join(ROOT, "netlify", "site_data.js"), "w") as f:
        f.write("window.SITE_DATA = " + json.dumps(out) + ";\n")
    print("wrote", path)

if __name__ == "__main__":
    main()
