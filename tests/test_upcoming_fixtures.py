"""Synthetic market folders for the upcoming-data tests, and the tests of the builders.

DECISIONS.md D40 plans new feeds for the engine: refreshed stock bars, dividends,
earnings dates, interest rates and volatility series, and new option chains for 0
to 45 days (D40 point 2), served by "one chained reader" over frozen and new files
(D40 point 18). The ``tests/test_upcoming_*.py`` files feed data shaped like those
feeds, with the faults such feeds carry (missing fields, stale dates, outliers,
unit errors, empty sets), through the paths the engine reads today. This module
holds the builders they share and checks the builders themselves, so that a test
which expects a refusal cannot pass because the fixture never reached the engine.

Everything here is invented: one made-up ticker, a seeded random walk for prices,
flat implied volatility, a flat 4 % rate and earnings dates outside the trade
window. No value comes from a real market or account.

Two choices keep these folders valid when planned changes land:

- The folder carries a treasury file and a known future earnings date. D40
  point 12 plans "a refusal in place of the 5% rate fallback", and D40 point 3
  removes "a company with no known earnings date" from a live rank; a folder
  without them would then produce no row, and every test built on it would fail
  for the wrong reason.
- ``isolate_data_root`` points ``SWE_DATA_ROOT`` at an empty folder. The
  connector's dividend-PIT and macro-calendar panels are read from
  ``SWE_DATA_ROOT`` (``BroadPullLoader()``'s default), not from the connector's
  own ``data_dir`` (``engine/data_connector.py`` ``_load_dividend_pit_panel``,
  ``_load_macro_calendar_panel``), so without it a synthetic test run on a
  machine that holds the data would read the real broad-pull panels.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine.data_connector import OPTION_PREMIUM_COLUMNS, MarketDataConnector
from engine.wheel_runner import WheelRunner

TICKER = "ZZSYN"
AS_OF = "2025-03-14"  # a Friday
PUT_QUOTE = (1.00, 1.20)  # bid, ask of every synthetic put
CALL_QUOTE = (3.20, 3.40)  # bid, ask of every synthetic call: distinct from the puts
RATE_PCT = 4.0  # the treasury file is in percent, as the connector expects


@dataclass(frozen=True)
class SyntheticMarket:
    """A written synthetic data folder and the facts a test compares against."""

    folder: Path
    spot: float  # the last close the builder wrote
    as_of: str
    dates: pd.DatetimeIndex


def isolate_data_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Point SWE_DATA_ROOT at an empty folder for this test (see the module docstring)."""
    empty = tmp_path / "empty_data_root"
    empty.mkdir(exist_ok=True)
    monkeypatch.setenv("SWE_DATA_ROOT", str(empty))
    return empty


def bars(n: int = 600, end: str = AS_OF, seed: int = 0) -> pd.DataFrame:
    """Daily bars with correctly labelled columns (open, high, low, close)."""
    dates = pd.bdate_range(end=end, periods=n)
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.012, n)))
    return pd.DataFrame(
        {
            "date": dates,
            "open": close * 1.002,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": 1_000_000,
        }
    )


def to_file_layout(b: pd.DataFrame, ticker: str = TICKER) -> pd.DataFrame:
    """Bars in the column layout ``MarketDataConnector.get_ohlcv`` reads today.

    The Bloomberg file's labels are rotated one place (file ``open`` holds the
    high, ``high`` the close, ``close`` the open; ``low`` is the low), and the
    reader renames them back (``engine/data_connector.py`` ``get_ohlcv``).
    """
    return pd.DataFrame(
        {
            "date": pd.to_datetime(b["date"]).dt.strftime("%Y-%m-%d"),
            "ticker": ticker,
            "open": b["high"].to_numpy(),
            "high": b["close"].to_numpy(),
            "low": b["low"].to_numpy(),
            "close": b["open"].to_numpy(),
            "volume": b["volume"].to_numpy(),
        }
    )


def vol_iv(dates: pd.DatetimeIndex, iv: float = 25.0, rv: float = 25.0) -> pd.DataFrame:
    """The vol_iv panel: implied (``hist_*_imp_vol``) and realized vol, in percent."""
    return pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "ticker": TICKER,
            "hist_put_imp_vol": iv,
            "hist_call_imp_vol": iv,
            "volatility_30d": rv,
            "volatility_60d": rv,
            "volatility_90d": rv,
            "volatility_260d": rv,
        }
    )


def fundamentals(iv: float = 25.0, rv: float = 25.0) -> pd.DataFrame:
    """The one-row fundamentals snapshot (no date axis), in percent."""
    return pd.DataFrame(
        [
            {
                "ticker": TICKER,
                "30day_impvol_100.0%mny_df": iv,
                "volatility_30d": rv,
                "eqy_dvd_yld_12m": 0.0,
                "gics_sector_name": "Information Technology",
            }
        ]
    )


def treasury(dates: pd.DatetimeIndex, rate_pct: float = RATE_PCT) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "rate_3m": rate_pct,
            "rate_6m": rate_pct,
            "rate_2y": rate_pct,
            "rate_10y": rate_pct,
        }
    )


def earnings(as_of: str, days: tuple[int, ...] = (-20, 70)) -> pd.DataFrame:
    """Announcements ``days`` from ``as_of``; the default pair lies outside the
    lockout window (35-day target plus the 5-day buffer) on both sides."""
    ref = pd.Timestamp(as_of)
    return pd.DataFrame(
        {
            "ticker": TICKER,
            "announcement_date": [(ref + pd.Timedelta(days=d)).strftime("%Y-%m-%d") for d in days],
            "announcement_time": "AMC",
        }
    )


def write_market(
    folder: Path,
    *,
    n: int = 600,
    end: str = AS_OF,
    seed: int = 0,
    iv: float = 25.0,
    rv: float = 25.0,
    ohlcv: pd.DataFrame | None = None,
    vol: pd.DataFrame | None = None,
    fund: pd.DataFrame | None = None,
    rates: pd.DataFrame | None = None,
    earn: pd.DataFrame | None = None,
    with_treasury: bool = True,
    with_earnings: bool = True,
) -> SyntheticMarket:
    """Write a complete synthetic folder; any part can be replaced or left out."""
    folder.mkdir(parents=True, exist_ok=True)
    b = bars(n=n, end=end, seed=seed)
    dates = pd.DatetimeIndex(b["date"])
    (to_file_layout(b) if ohlcv is None else ohlcv).to_csv(folder / "sp500_ohlcv.csv", index=False)
    (vol_iv(dates, iv, rv) if vol is None else vol).to_csv(
        folder / "sp500_vol_iv_full.csv", index=False
    )
    (fundamentals(iv, rv) if fund is None else fund).to_csv(
        folder / "sp500_fundamentals.csv", index=False
    )
    if with_treasury:
        (treasury(dates) if rates is None else rates).to_csv(
            folder / "treasury_yields.csv", index=False
        )
    if with_earnings:
        (earnings(end) if earn is None else earn).to_csv(folder / "sp500_earnings.csv", index=False)
    return SyntheticMarket(folder=folder, spot=float(b["close"].iloc[-1]), as_of=end, dates=dates)


def option_chain(
    spot: float,
    as_of: str = AS_OF,
    *,
    put: tuple[float, float] = PUT_QUOTE,
    call: tuple[float, float] = CALL_QUOTE,
    expiry_days: tuple[int, ...] = (21, 28, 35, 42, 49),
) -> pd.DataFrame:
    """One end-of-day snapshot dated ``as_of``, in the rail's parquet contract
    (``OPTION_PREMIUM_COLUMNS``): every whole-dollar strike from 60 % to 110 % of
    spot, a put and a call at each, weekly expiries around the 35-day target."""
    snap = pd.Timestamp(as_of)
    rows = []
    for days in expiry_days:
        expiry = snap + pd.Timedelta(days=days)
        for strike in np.arange(round(spot * 0.6), round(spot * 1.1) + 1, 1.0):
            for right, (bid, ask) in (("put", put), ("call", call)):
                mid = (bid + ask) / 2
                rows.append(
                    {
                        "date": snap,
                        "expiration": expiry,
                        "dte": days,
                        "strike": float(strike),
                        "right": right,
                        "bid": bid,
                        "ask": ask,
                        "mid": mid,
                        "close": mid,
                        "volume": 50,
                        "open_interest": 500,
                    }
                )
    return pd.DataFrame(rows, columns=list(OPTION_PREMIUM_COLUMNS))


def publish_chain(rail: Path, chain: pd.DataFrame, ticker: str = TICKER) -> None:
    rail.mkdir(parents=True, exist_ok=True)
    chain.to_parquet(rail / f"{ticker}.parquet", index=False)


def rank(
    market: SyntheticMarket, as_of: str | None = None, *, live: bool = False, **kwargs
) -> pd.DataFrame:
    """The real puts ranker on the synthetic folder (EVEngine.evaluate inside).

    Dated at ``market.as_of`` unless ``as_of`` is given; ``live=True`` ranks with
    ``as_of=None``, the live path, for a folder written to end on the last
    business day (``last_business_day``)."""
    return WheelRunner(data_dir=market.folder).rank_candidates_by_ev(
        tickers=[TICKER],
        as_of=None if live else (market.as_of if as_of is None else as_of),
        top_n=5,
        min_ev_dollars=-1e9,
        include_diagnostic_fields=True,
        **kwargs,
    )


def last_business_day() -> str:
    """The latest weekday up to today, for folders a live rank reads."""
    return pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=1)[0].strftime("%Y-%m-%d")


def drops_for(out: pd.DataFrame, ticker: str = TICKER) -> list[dict]:
    return [d for d in out.attrs.get("drops", []) if d.get("ticker") == ticker]


def drop_reasons(out: pd.DataFrame, ticker: str = TICKER) -> str:
    """Every reason the name was dropped for, in lower case, to search for the right one."""
    return " | ".join(str(d.get("reason", "")) for d in drops_for(out, ticker)).lower()


# ---------------------------------------------------------------------------
# The builders' own tests
# ---------------------------------------------------------------------------


@pytest.fixture
def market(tmp_path, monkeypatch) -> SyntheticMarket:
    isolate_data_root(monkeypatch, tmp_path)
    monkeypatch.setenv("SWE_OPTION_PREMIUM_DIR", str(tmp_path / "no_rail"))
    return write_market(tmp_path / "data")


def test_the_synthetic_market_ranks_one_model_priced_row(market):
    out = rank(market)
    assert len(out) == 1, f"the synthetic folder must produce a row; drops={drops_for(out)}"
    row = out.iloc[0]
    assert row["ticker"] == TICKER
    assert row["premium_source"] == "synthetic_bsm"
    assert row["spot"] == pytest.approx(market.spot)
    assert row["iv"] == pytest.approx(0.25)
    assert 0.0 < row["strike"] < market.spot


def test_the_file_layout_round_trips_through_the_reader(market):
    b = bars()
    served = MarketDataConnector(data_dir=str(market.folder)).get_ohlcv(TICKER)
    assert len(served) == len(b)
    for col in ("open", "high", "low", "close"):
        assert served[col].to_numpy() == pytest.approx(b[col].to_numpy())


def test_the_market_carries_a_rate_and_a_known_future_earnings_date(market):
    conn = MarketDataConnector(data_dir=str(market.folder))
    assert conn.get_risk_free_rate(market.as_of) == pytest.approx(RATE_PCT / 100)
    nxt = conn.get_next_earnings(TICKER, market.as_of)
    assert nxt is not None
    assert nxt["announcement_date"] == pd.Timestamp(market.as_of) + pd.Timedelta(days=70)


def test_the_chain_reaches_the_ranker_as_the_market_mid(market, tmp_path, monkeypatch):
    rail = tmp_path / "rail"
    publish_chain(rail, option_chain(market.spot))
    monkeypatch.setenv("SWE_OPTION_PREMIUM_DIR", str(rail))
    out = rank(market)
    assert len(out) == 1
    row = out.iloc[0]
    assert row["premium_source"] == "market_mid"
    assert row["premium"] == pytest.approx(sum(PUT_QUOTE) / 2)


def test_isolate_data_root_points_the_broad_pull_panels_at_an_empty_folder(tmp_path, monkeypatch):
    from data.broad_pull_loaders import BroadPullLoader

    empty = isolate_data_root(monkeypatch, tmp_path)
    assert BroadPullLoader().data_dir == (empty / "data" / "bloomberg" / "broad_pull").resolve()
