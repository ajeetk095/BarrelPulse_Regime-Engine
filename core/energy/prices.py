"""Price acquisition for the energy universe (live Yahoo Finance, upload, or clearly-labelled synthetic demo)."""
from __future__ import annotations

import io
from typing import Callable, Optional

import numpy as np
import pandas as pd

OIL_TICKER, MKT_TICKER = "CL=F", "^GSPC"


def download_prices(tickers: list[str], period: str = "3y", chunk: int = 100,
                    downloader: Optional[Callable] = None) -> tuple[pd.DataFrame, list[str]]:
    """Adjusted closes for ``tickers`` (+ WTI futures and S&P 500). Returns (prices, failed_tickers).
    Never raises for individual failures; raises RuntimeError only if nothing could be downloaded."""
    if downloader is None:
        import yfinance as yf
        downloader = lambda t: yf.download(t, period=period, interval="1d", auto_adjust=True, progress=False,
                                           threads=True, group_by="column")
    want = list(dict.fromkeys([*tickers, OIL_TICKER, MKT_TICKER]))
    frames = []
    for i in range(0, len(want), chunk):
        part = want[i:i + chunk]
        try:
            raw = downloader(part)
            c = raw["Close"] if "Close" in raw else raw
            if isinstance(c, pd.Series):
                c = c.to_frame(part[0])
            frames.append(c)
        except Exception:  # noqa: BLE001 - a failed chunk only loses its tickers
            continue
    if not frames:
        raise RuntimeError("No price data could be downloaded (network or provider issue).")
    px = pd.concat(frames, axis=1)
    px.index = pd.to_datetime(px.index).tz_localize(None)
    px = px.loc[:, ~px.columns.duplicated()].sort_index().dropna(how="all")
    failed = [t for t in want if t not in px.columns or px[t].notna().sum() < 60]
    return px.drop(columns=[c for c in failed if c in px.columns]), [t for t in failed if t not in (OIL_TICKER, MKT_TICKER)]


def parse_price_csv(raw: bytes) -> pd.DataFrame:
    """Uploaded wide price table: first column dates, other columns tickers (must include CL=F and ^GSPC)."""
    if len(raw) > 25_000_000:
        raise ValueError("File too large (limit 25 MB).")
    px = pd.read_csv(io.BytesIO(raw), index_col=0, parse_dates=True)
    px = px.apply(pd.to_numeric, errors="coerce").sort_index().dropna(how="all")
    if OIL_TICKER not in px or MKT_TICKER not in px:
        raise ValueError(f"Price file must include '{OIL_TICKER}' (oil) and '{MKT_TICKER}' (market) columns.")
    return px


def synthetic_prices(tickers: list[str], segments: dict, n_days: int = 756, seed: int = 7) -> pd.DataFrame:
    """SYNTHETIC DEMO DATA — NOT MARKET DATA. Regime-switching oil factor + market factor + idiosyncratic noise.
    Segment loadings are illustrative assumptions so the app can be demonstrated offline."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n_days)
    A = np.array([[.97, .02, .01], [.02, .96, .02], [.01, .03, .96]])       # Bear, Stagnant, Bull persistence
    mu = np.array([-.0020, .0003, .0012]); sd = np.array([.028, .016, .021])
    s = np.zeros(n_days, int)
    for t in range(1, n_days):
        s[t] = rng.choice(3, p=A[s[t - 1]])
    oil = rng.normal(mu[s], sd[s]); mkt = rng.normal(.0004, .010, n_days)
    beta_oil = {"Integrated": .45, "E&P": .75, "Midstream": .20, "Refining & Marketing": .15,
                "Oilfield Services": .70, "Coal & Uranium": .25, "Other energy": .35}
    data = {"CL=F": 70 * np.exp(np.cumsum(oil)), "^GSPC": 4500 * np.exp(np.cumsum(mkt))}
    for tkr in tickers:
        seg = segments.get(tkr, "Other energy")
        bo = beta_oil.get(seg, .35) * rng.uniform(.6, 1.4); bm = rng.uniform(.4, 1.1)
        r = bo * oil + bm * mkt + rng.normal(0, rng.uniform(.008, .02), n_days)
        data[tkr] = rng.uniform(15, 120) * np.exp(np.cumsum(r))
    return pd.DataFrame(data, index=idx)
