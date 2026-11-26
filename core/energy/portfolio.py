"""Portfolio analytics for energy-company baskets: VaR/ES, risk contributions, oil-shock and regime stress."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .risk import TRADING_DAYS


def make_weights(method: str, tickers: list[str], rets: pd.DataFrame | None = None,
                 caps: pd.Series | None = None, custom: dict | None = None) -> pd.Series:
    n = len(tickers)
    if n == 0:
        raise ValueError("Select at least one company.")
    if method == "Equal weight":
        w = pd.Series(1.0, index=tickers)
    elif method == "Inverse volatility":
        v = rets[tickers].std().replace(0, np.nan)
        w = (1 / v).fillna((1 / v).median())
    elif method == "Market-cap weight" and caps is not None and caps.reindex(tickers).notna().sum() == n:
        w = caps.reindex(tickers).astype(float)
    elif method == "Custom" and custom:
        w = pd.Series({t: float(custom.get(t, 0.0)) for t in tickers})
        if (w < 0).any():
            raise ValueError("Long-only: weights must be non-negative.")
    else:
        w = pd.Series(1.0, index=tickers)
    s = w.sum()
    if not np.isfinite(s) or s <= 0:
        raise ValueError("Weights must sum to a positive number.")
    return w / s


def portfolio_returns(rets: pd.DataFrame, w: pd.Series) -> pd.Series:
    d = rets[w.index].dropna(how="all").fillna(0.0)
    return d @ w


def var_es(r: pd.Series, level: float = .95) -> dict:
    r = r.dropna()
    q = np.quantile(r, 1 - level)
    mu, sd = r.mean(), r.std(ddof=1)
    z = stats.norm.ppf(1 - level)
    s, k = stats.skew(r), stats.kurtosis(r)
    zcf = z + (z**2 - 1) * s / 6 + (z**3 - 3 * z) * k / 24 - (2 * z**3 - 5 * z) * s**2 / 36
    return {"hist_VaR": q, "hist_ES": r[r <= q].mean(), "normal_VaR": mu + z * sd, "cf_VaR": mu + zcf * sd,
            "ann_vol": sd * np.sqrt(TRADING_DAYS), "skew": s, "excess_kurtosis": k, "n": len(r)}


def risk_contributions(rets: pd.DataFrame, w: pd.Series) -> pd.DataFrame:
    """Euler risk contributions under a Ledoit-Wolf shrunk covariance."""
    from sklearn.covariance import LedoitWolf
    d = rets[w.index].dropna(how="any")
    if len(d) < 60:
        d = rets[w.index].fillna(0.0)
    S = LedoitWolf().fit(d.values).covariance_ * TRADING_DAYS
    wv = w.values
    sp = float(np.sqrt(wv @ S @ wv))
    mrc = S @ wv / sp
    out = pd.DataFrame({"weight": wv, "risk_contribution": wv * mrc, "pct_of_risk": wv * mrc / sp,
                        "stand_alone_vol": np.sqrt(np.diag(S))}, index=w.index)
    out.attrs.update({"portfolio_vol": sp, "diversification_ratio": float(wv @ np.sqrt(np.diag(S)) / sp),
                      "effective_n": float(1 / (wv ** 2).sum())})
    return out


def oil_shock(exposures: pd.DataFrame, w: pd.Series, shock: float) -> pd.DataFrame:
    """Linear, first-order estimate: dR_i = beta_oil_i * shock. A scenario illustration, not a forecast."""
    b = exposures["beta_oil"].reindex(w.index)
    out = pd.DataFrame({"weight": w, "beta_oil": b, "impact": b * shock, "contribution": w * b * shock})
    out.attrs["portfolio_impact"] = float(out["contribution"].sum(skipna=True))
    out.attrs["coverage"] = float(w[b.notna()].sum())
    return out


def bootstrap_var(r: pd.Series, horizon: int = 10, n: int = 5000, level: float = .95, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    x = r.dropna().values
    sims = rng.choice(x, size=(n, horizon)).sum(1)
    q = np.quantile(sims, 1 - level)
    return {"VaR": q, "ES": sims[sims <= q].mean(), "horizon_days": horizon, "paths": n, "sims": sims}
