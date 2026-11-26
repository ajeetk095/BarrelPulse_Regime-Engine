"""Energy-company universe: bundled seed, user CSV, or a live Yahoo Finance sector screen."""
from __future__ import annotations

import io
import os
import re

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SEED_PATH = os.path.join(ROOT, "data", "universe", "seed_energy_universe.csv")
TICKER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.\-=^]{0,14}$")
SEGMENTS = ["Integrated", "E&P", "Midstream", "Refining & Marketing", "Oilfield Services", "Coal & Uranium", "Other energy"]


def load_seed() -> pd.DataFrame:
    return pd.read_csv(SEED_PATH)


def parse_user_csv(raw: bytes, max_rows: int = 5000) -> pd.DataFrame:
    """Parse an uploaded ticker list. Accepts ticker[,name,segment]. Rejects malformed symbols."""
    if len(raw) > 2_000_000:
        raise ValueError("File too large (limit 2 MB).")
    df = pd.read_csv(io.BytesIO(raw), nrows=max_rows)
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "ticker" not in df.columns:
        raise ValueError("CSV needs a 'ticker' column.")
    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    df = df[df["ticker"].map(lambda t: bool(TICKER_RE.match(t)))].drop_duplicates("ticker")
    if df.empty:
        raise ValueError("No valid tickers found.")
    df["name"] = df["name"].astype(str) if "name" in df else df["ticker"]
    df["segment"] = df["segment"].astype(str) if "segment" in df else "Other energy"
    df["source"] = "upload"
    return df[["ticker", "name", "segment", "source"]].reset_index(drop=True)


def segment_from_industry(industry: str) -> str:
    s = (industry or "").lower()
    if "integrated" in s: return "Integrated"
    if "e&p" in s or "exploration" in s: return "E&P"
    if "midstream" in s: return "Midstream"
    if "refining" in s: return "Refining & Marketing"
    if "equipment" in s or "drilling" in s or "services" in s: return "Oilfield Services"
    if "coal" in s or "uranium" in s: return "Coal & Uranium"
    return "Other energy"


def fetch_live_universe(max_n: int = 1000, region: str = "us", screen=None) -> pd.DataFrame:
    """Yahoo Finance screener for the Energy sector (needs internet; raises on failure).
    ``screen`` is injectable for tests. Returns ticker, name, segment, market_cap, exchange, source."""
    if screen is None:
        import yfinance as yf
        q = yf.EquityQuery("and", [yf.EquityQuery("eq", ["sector", "Energy"]),
                                    yf.EquityQuery("eq", ["region", region])]) if region else \
            yf.EquityQuery("eq", ["sector", "Energy"])
        screen = lambda off: yf.screen(q, size=250, offset=off, sortField="intradaymarketcap", sortAsc=False)
    rows = []
    for off in range(0, max_n, 250):
        res = screen(off)
        quotes = (res or {}).get("quotes", [])
        if not quotes:
            break
        for x in quotes:
            rows.append({"ticker": x.get("symbol"), "name": x.get("longName") or x.get("shortName") or x.get("symbol"),
                         "segment": segment_from_industry(x.get("industry", "")), "market_cap": x.get("marketCap"),
                         "exchange": x.get("fullExchangeName"), "source": "live-screen"})
        if len(quotes) < 250:
            break
    if not rows:
        raise RuntimeError("Screener returned no companies.")
    df = pd.DataFrame(rows).dropna(subset=["ticker"]).drop_duplicates("ticker")
    return df[df["ticker"].map(lambda t: bool(TICKER_RE.match(str(t))))].head(max_n).reset_index(drop=True)
