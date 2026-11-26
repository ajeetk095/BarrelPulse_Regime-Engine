"""Energy-industry layer, GWP1 reproduction and page-interaction tests (no network)."""
import io, os, sys
import numpy as np, pandas as pd, pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core.energy import universe as U, prices as PR, risk as R, portfolio as PF, service as S


@pytest.fixture(scope="module")
def demo():
    return S.load_demo()


def test_seed_universe_is_clean():
    u = U.load_seed()
    assert u.ticker.is_unique and u.ticker.map(lambda t: bool(U.TICKER_RE.match(t))).all() and len(u) >= 80
    assert set(u.segment) <= set(U.SEGMENTS)


def test_user_csv_validation():
    ok = U.parse_user_csv(b"ticker,name\nxom,Exxon\nBAD TICKER!,x\nCVX,Chevron\n")
    assert list(ok.ticker) == ["XOM", "CVX"]
    with pytest.raises(ValueError):
        U.parse_user_csv(b"symbol\nXOM\n")
    with pytest.raises(ValueError):
        U.parse_user_csv(b"x" * 3_000_000)


def test_live_screener_pagination_mocked():
    pages = {0: {"quotes": [{"symbol": f"A{i}", "longName": f"A{i}", "industry": "Oil & Gas E&P", "marketCap": 1e9} for i in range(250)]},
             250: {"quotes": [{"symbol": "ZZ", "industry": "Oil & Gas Midstream"}]}}
    df = U.fetch_live_universe(1000, screen=lambda off: pages.get(off, {"quotes": []}))
    assert len(df) == 251 and df.loc[df.ticker == "ZZ", "segment"].iloc[0] == "Midstream"
    with pytest.raises(RuntimeError):
        U.fetch_live_universe(100, screen=lambda off: {"quotes": []})


def test_download_prices_failures_are_contained():
    idx = pd.bdate_range("2025-01-01", periods=200)
    rng = np.random.default_rng(0)
    def dl(part):
        if "BAD" in part:
            raise RuntimeError("boom")
        cols = {t: 50 * np.exp(np.cumsum(rng.normal(0, .01, 200))) for t in part if t != "DEAD"}
        return pd.concat({"Close": pd.DataFrame(cols, index=idx)}, axis=1)
    px, failed = PR.download_prices(["AAA", "DEAD", "BBB"], downloader=dl)
    assert "DEAD" in failed and "AAA" in px and PR.OIL_TICKER in px
    with pytest.raises(RuntimeError):
        PR.download_prices(["X"], downloader=lambda p: (_ for _ in ()).throw(RuntimeError("down")))


def test_price_csv_requires_factors():
    with pytest.raises(ValueError):
        PR.parse_price_csv(b"date,AAA\n2025-01-01,1\n")


def test_exposure_recovers_known_beta():
    rng = np.random.default_rng(3); n = 1500
    oil, mkt = rng.normal(0, .02, n), rng.normal(0, .01, n)
    y = 0.8 * oil + 0.5 * mkt + rng.normal(0, .005, n)
    idx = pd.bdate_range("2018-01-01", periods=n)
    rets = pd.DataFrame({"CL=F": oil, "^GSPC": mkt, "T": y}, index=idx)
    ex = R.exposure_table(rets)
    assert ex.loc["T", "beta_oil"] == pytest.approx(0.8, abs=0.05) and ex.loc["T", "beta_mkt"] == pytest.approx(0.5, abs=0.1)
    assert ex.loc["T", "ES95_1d"] <= ex.loc["T", "VaR95_1d"] < 0


def test_demo_segments_order(demo):
    m = demo.exposures.groupby("segment")["beta_oil"].mean()
    assert m["E&P"] > m["Midstream"] > m["Refining & Marketing"]
    assert demo.synthetic


def test_absorption_ratio_bounds_and_snapshot(demo):
    ar = R.absorption_ratio(demo.rets, 250, .2, 10); ac = R.avg_pairwise_corr(demo.rets, 60, 10)
    assert ((ar > 0) & (ar <= 1)).all() and (ac.abs() <= 1).all()
    assert R.systemic_snapshot(ar, ac)["status"] in {"Calm", "Elevated", "Stressed"}


def test_quantile_beta_runs(demo):
    qb = R.quantile_beta(demo.rets, demo.tickers[:5])
    assert len(qb) == 5 and np.isfinite(qb["beta_q05"]).all()


def test_regime_mapping(demo):
    m = pd.Series(["Bear", "Bull"], index=pd.to_datetime(["2026-09-01", "2026-10-01"]))
    lab = R.map_regimes_to_days(m, pd.DatetimeIndex(["2026-09-15", "2026-10-20", "2026-11-02"]))
    assert list(lab[:2]) == ["Bear", "Bull"] and pd.isna(lab.iloc[2])


def test_portfolio_math(demo):
    tk = demo.tickers[:12]
    w = PF.make_weights("Equal weight", tk); assert w.sum() == pytest.approx(1)
    assert PF.make_weights("Inverse volatility", tk, demo.rets).sum() == pytest.approx(1)
    rc = PF.risk_contributions(demo.rets, w)
    assert rc["pct_of_risk"].sum() == pytest.approx(1, abs=1e-9) and rc.attrs["diversification_ratio"] >= 1 - 1e-9
    v = PF.var_es(PF.portfolio_returns(demo.rets, w))
    assert v["hist_ES"] <= v["hist_VaR"] < 0
    sh = PF.oil_shock(demo.exposures, w, -0.2)
    assert sh.attrs["portfolio_impact"] == pytest.approx(-0.2 * (w * demo.exposures.loc[tk, "beta_oil"]).sum())
    with pytest.raises(ValueError):
        PF.make_weights("Custom", tk, custom={tk[0]: -1})
    with pytest.raises(ValueError):
        PF.make_weights("Equal weight", [])


def test_bootstrap_var_seeded(demo):
    r = PF.portfolio_returns(demo.rets, PF.make_weights("Equal weight", demo.tickers[:8]))
    assert PF.bootstrap_var(r, 10, 2000, seed=1)["VaR"] == PF.bootstrap_var(r, 10, 2000, seed=1)["VaR"]


def test_scale_1000_names_is_fast():
    import time
    big = [f"T{i}" for i in range(1000)]
    px = PR.synthetic_prices(big, {})
    t = time.time(); rets = R.log_returns(px); ex = R.exposure_table(rets, px)
    assert len(ex) == 1000 and time.time() - t < 30


def test_gwp1_reproduces_published_numbers():
    from core.research import analytics as A
    d = A.get_all(); ret = d.sterilized["WTI_Spot"].pct_change().dropna()
    ds, rm = A.descriptive_statistics(ret), A.risk_metrics(ret)
    assert ds["mean_pct"] == pytest.approx(0.505, abs=0.001) and ds["ann_vol_pct"] == pytest.approx(37.11, abs=0.01)
    assert rm["VaR95"] == pytest.approx(-12.99, abs=0.01) and rm["CVaR99"] == pytest.approx(-42.77, abs=0.01)
    assert len(A.inferred_causality(d.sterilized).edges) == 7


def test_gwp1_forecast_backtest():
    from core.research import analytics as A, forecasting as F
    s = F.prepare_series(A.get_all().sterilized); bt = F.backtest(s, 12)
    assert np.isfinite(bt["holt_mape"]) and np.isfinite(bt["linear_mape"])


@pytest.mark.parametrize("page", ["energy_universe", "portfolio_lab", "systemic_risk", "research_data", "home"])
def test_new_pages_render(page):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(os.path.join(ROOT, "views", f"{page}.py"), default_timeout=600).run()
    assert not at.exception, [e.value for e in at.exception]


def test_portfolio_interactions_and_reset():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(os.path.join(ROOT, "views", "portfolio_lab.py"), default_timeout=600).run()
    at.slider(key="pf.n").set_value(8).run(); at.slider(key="pf.shock").set_value(-35).run()
    at.selectbox(key="pf.w").set_value("Inverse volatility").run(); assert not at.exception
    at.selectbox(key="pf.w").set_value("Custom").run(); assert not at.exception
    at.button(key="pf.reset").click().run()
    assert at.slider(key="pf.n").value == 15 and at.slider(key="pf.shock").value == -20 and not at.exception


def test_universe_filters_and_reset():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(os.path.join(ROOT, "views", "energy_universe.py"), default_timeout=600).run()
    at.text_input(key="eu.f.q").set_value("XOM").run(); assert not at.exception
    at.button(key="eu.f.reset").click().run(); assert at.text_input(key="eu.f.q").value == "" and not at.exception
    at.multiselect(key="eu.f.seg").set_value(["E&P"]).run(); assert not at.exception


def test_systemic_interactions():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(os.path.join(ROOT, "views", "systemic_risk.py"), default_timeout=600).run()
    at.slider(key="sr.win").set_value(120).run(); assert not at.exception
    at.button(key="sr.reset").click().run(); assert at.slider(key="sr.win").value == 250
