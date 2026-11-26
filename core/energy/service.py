"""Framework-free orchestration: universe + prices -> returns -> exposures. Used by pages and tests."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import pandas as pd

from . import prices as PR
from . import risk as R
from . import universe as U


@dataclass
class EnergyData:
    universe: pd.DataFrame
    px: pd.DataFrame
    rets: pd.DataFrame
    exposures: pd.DataFrame
    price_source: str
    universe_source: str
    failed: list = field(default_factory=list)
    synthetic: bool = False
    loaded_utc: str = ""

    @property
    def tickers(self) -> list[str]:
        return list(self.exposures.index)


def build(universe: pd.DataFrame, px: pd.DataFrame, price_source: str, failed=None, synthetic=False) -> EnergyData:
    rets = R.log_returns(px)
    ex = R.exposure_table(rets, px)
    if ex.empty:
        raise RuntimeError("Not enough overlapping history to estimate exposures.")
    meta = universe.drop_duplicates("ticker").set_index("ticker")
    ex = ex.join(meta[[c for c in ("name", "segment", "market_cap") if c in meta]], how="left")
    ex["segment"] = ex["segment"].fillna("Other energy")
    return EnergyData(universe, px, rets, ex, price_source, str(universe.get("source", pd.Series(["?"])).iloc[0]),
                      list(failed or []), synthetic, datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))


def load_demo(max_n: int = 90, seed: int = 7) -> EnergyData:
    u = U.load_seed().head(max_n)
    px = PR.synthetic_prices(list(u.ticker), dict(zip(u.ticker, u.segment)), seed=seed)
    return build(u, px, "SYNTHETIC DEMO (not market data)", synthetic=True)


def load_live(universe: pd.DataFrame, period: str = "3y", downloader=None) -> EnergyData:
    px, failed = PR.download_prices(list(universe.ticker), period=period, downloader=downloader)
    return build(universe[universe.ticker.isin(px.columns)], px, f"Yahoo Finance ({period}, daily, adjusted)", failed)


def load_uploaded(universe: pd.DataFrame | None, px: pd.DataFrame) -> EnergyData:
    cols = [c for c in px.columns if c not in (PR.OIL_TICKER, PR.MKT_TICKER)]
    u = universe if universe is not None else pd.DataFrame({"ticker": cols, "name": cols, "segment": "Other energy", "source": "upload"})
    return build(u, px, "Uploaded price file")
