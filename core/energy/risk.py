"""Cross-sectional energy-company risk analytics (exposures, regimes, tails, systemic indicators).

All functions are pure (no Streamlit) and vectorised where it matters so 500-1,000 names stay fast.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .prices import MKT_TICKER, OIL_TICKER

TRADING_DAYS = 252


def log_returns(px: pd.DataFrame) -> pd.DataFrame:
    r = np.log(px.where(px > 0)).diff()
    return r.replace([np.inf, -np.inf], np.nan).dropna(how="all")


def _ols(y: np.ndarray, X: np.ndarray):
    Xc = np.column_stack([np.ones(len(X)), X])
    b, *_ = np.linalg.lstsq(Xc, y, rcond=None)
    res = y - Xc @ b
    dof = max(len(y) - Xc.shape[1], 1)
    s2 = res @ res / dof
    cov = s2 * np.linalg.pinv(Xc.T @ Xc)
    se = np.sqrt(np.diag(cov))
    ss_tot = ((y - y.mean()) ** 2).sum()
    return b, se, 1 - (res @ res) / ss_tot if ss_tot > 0 else np.nan, res


def max_drawdown(px: pd.Series) -> float:
    p = px.dropna()
    return float((p / p.cummax() - 1).min()) if len(p) else np.nan


def exposure_table(rets: pd.DataFrame, px: pd.DataFrame | None = None, min_obs: int = 120) -> pd.DataFrame:
    """Per-company 2-factor OLS (oil, market), tail metrics and drawdown."""
    oil, mkt = rets[OIL_TICKER], rets[MKT_TICKER]
    rows = []
    for t in rets.columns.difference([OIL_TICKER, MKT_TICKER]):
        d = pd.concat([rets[t], oil, mkt], axis=1, keys=["y", "o", "m"]).dropna()
        if len(d) < min_obs:
            continue
        y = d["y"].values
        b, se, r2, res = _ols(y, d[["o", "m"]].values)
        neg = d["o"] < 0
        beta_dn = np.polyfit(d.loc[neg, "o"], d.loc[neg, "y"], 1)[0] if neg.sum() > 30 else np.nan
        q = np.quantile(y, .05)
        rows.append({"ticker": t, "n_obs": len(d), "beta_oil": b[1], "t_oil": b[1] / se[1] if se[1] > 0 else np.nan,
                     "beta_mkt": b[2], "r2": r2, "ann_vol": y.std(ddof=1) * np.sqrt(TRADING_DAYS),
                     "idio_vol": res.std(ddof=3) * np.sqrt(TRADING_DAYS), "downside_beta_oil": beta_dn,
                     "VaR95_1d": q, "ES95_1d": y[y <= q].mean(),
                     "max_drawdown": max_drawdown(px[t]) if px is not None and t in px else np.nan,
                     "ann_return": y.mean() * TRADING_DAYS})
    return pd.DataFrame(rows).set_index("ticker")


def map_regimes_to_days(monthly: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Descriptive mapping: every trading day inherits its calendar month's regime label.
    (The label of a month is only known after the month ends — use for conditional statistics, not prediction.)"""
    m = monthly.copy(); m.index = pd.DatetimeIndex(m.index).to_period("M")
    lab = pd.Series(index.to_period("M").map(m.to_dict()), index=index)
    return lab


def regime_stats(rets: pd.DataFrame, labels: pd.Series, tickers: list[str]) -> pd.DataFrame:
    """Ann. return, ann. vol and oil beta for each company by regime."""
    rows = []
    oil = rets[OIL_TICKER]
    for reg in [r for r in ["Bear", "Stagnant", "Bull"] if (labels == r).sum() > 20]:
        mk = labels.reindex(rets.index) == reg
        for t in tickers:
            d = pd.concat([rets[t], oil], axis=1, keys=["y", "o"])[mk].dropna()
            if len(d) < 20:
                continue
            beta = np.polyfit(d["o"], d["y"], 1)[0]
            rows.append({"regime": reg, "ticker": t, "days": len(d), "ann_return": d["y"].mean() * TRADING_DAYS,
                         "ann_vol": d["y"].std() * np.sqrt(TRADING_DAYS), "beta_oil": beta})
    return pd.DataFrame(rows)


def quantile_beta(rets: pd.DataFrame, tickers: list[str], q: float = 0.05) -> pd.DataFrame:
    """Quantile regression of each company's return on the oil return at quantile ``q`` (tail sensitivity)."""
    from statsmodels.regression.quantile_regression import QuantReg
    rows = []
    for t in tickers:
        d = pd.concat([rets[t], rets[OIL_TICKER]], axis=1, keys=["y", "o"]).dropna()
        if len(d) < 120:
            continue
        X = np.column_stack([np.ones(len(d)), d["o"].values])
        try:
            m = QuantReg(d["y"].values, X).fit(q=q, max_iter=500)
            rows.append({"ticker": t, f"beta_q{int(q*100):02d}": m.params[1], "intercept_q": m.params[0]})
        except Exception:  # noqa: BLE001
            continue
    return pd.DataFrame(rows).set_index("ticker") if rows else pd.DataFrame()


def _clean_window(w: pd.DataFrame, min_frac: float = .9) -> np.ndarray:
    w = w.loc[:, w.notna().mean() >= min_frac].fillna(0.0)
    return (w - w.mean()).values


def absorption_ratio(rets: pd.DataFrame, window: int = 250, k_frac: float = 0.2, step: int = 5) -> pd.Series:
    """Kritzman et al. absorption ratio: share of total variance explained by the top ``k_frac`` of principal components
    of the rolling correlation matrix. Rising AR = more tightly coupled (more fragile) market."""
    X = rets.drop(columns=[c for c in (OIL_TICKER, MKT_TICKER) if c in rets], errors="ignore")
    out = {}
    for end in range(window, len(X) + 1, step):
        a = _clean_window(X.iloc[end - window:end])
        if a.shape[1] < 5:
            continue
        sd = a.std(0); a = a[:, sd > 0] / sd[sd > 0]
        ev = np.linalg.eigvalsh(np.corrcoef(a, rowvar=False))[::-1]
        k = max(1, int(round(k_frac * len(ev))))
        out[X.index[end - 1]] = ev[:k].sum() / ev.sum()
    return pd.Series(out, name="absorption_ratio")


def avg_pairwise_corr(rets: pd.DataFrame, window: int = 60, step: int = 5) -> pd.Series:
    X = rets.drop(columns=[c for c in (OIL_TICKER, MKT_TICKER) if c in rets], errors="ignore")
    out = {}
    for end in range(window, len(X) + 1, step):
        a = _clean_window(X.iloc[end - window:end])
        if a.shape[1] < 5:
            continue
        sd = a.std(0); a = a[:, sd > 0] / sd[sd > 0]
        c = np.corrcoef(a, rowvar=False); n = len(c)
        out[X.index[end - 1]] = (c.sum() - n) / (n * (n - 1))
    return pd.Series(out, name="avg_corr")


def systemic_snapshot(ar: pd.Series, ac: pd.Series) -> dict:
    """Heuristic status: percentile of today's absorption ratio within its own history (thresholds are conventions, not estimates)."""
    pct = float((ar < ar.iloc[-1]).mean()) if len(ar) else np.nan
    status = "Stressed" if pct >= .9 else "Elevated" if pct >= .7 else "Calm"
    return {"ar_now": float(ar.iloc[-1]), "ar_percentile": pct, "ac_now": float(ac.iloc[-1]) if len(ac) else np.nan,
            "ar_5d_change": float(ar.iloc[-1] - ar.iloc[-2]) if len(ar) > 1 else np.nan, "status": status}
