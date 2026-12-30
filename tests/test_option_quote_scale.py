"""No ranking may rest on a stored option price that does not fit the stock price.

The stored quotes are raw; the stock prices are adjusted for splits, stock dividends and
spin-offs. Where only one of the two is adjusted, a cheap call looks dear: HON on 2026-03-16
ranked with +$21,787 for one contract. ``_usable_real_premium`` compares the stock price the
day's quotes show (strike + call - put) with the ranker's spot and refuses the quote when
they are more than 3% apart; the ranker then keeps its calculated price.

Every quote here is made up and goes through the real loader, so these tests need no data.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pandas as pd
import pytest

from engine.data_connector import OPTION_PREMIUM_COLUMNS, MarketDataConnector
from engine.option_pricer import black_scholes_price
from engine.wheel_runner import WheelRunner, _usable_real_premium

DAYS = pd.bdate_range("2022-01-03", periods=800)
DAY = DAYS[-1]
IV, RATE = 0.30, 0.04
SPOT = 100.0


@cache
def _history() -> pd.DataFrame:
    """A calm stock that closes at exactly 100 on the last day."""
    steps = np.random.default_rng(7).normal(0.0, 0.009, len(DAYS))
    close = np.exp(np.cumsum(steps))
    close = close * SPOT / close[-1]
    return pd.DataFrame(
        {"open": close, "high": close * 1.004, "low": close * 0.996, "close": close}, index=DAYS
    )


@cache
def _quotes(scale: float = 1.0, unit: float = 1.0, sides=("call", "put")) -> pd.DataFrame:
    """One day's chains, sound in themselves, of a stock at ``SPOT * scale``.

    ``scale`` is a missed split or spin-off; ``unit`` = 100 gives premiums in cents.
    """
    rows = []
    for dte in range(7, 71, 7):
        for strike in np.arange(60.0, 160.5, 0.5):
            for right in sides:
                mid = unit * black_scholes_price(
                    S=SPOT * scale, K=strike, T=dte / 365.0, r=RATE, sigma=IV, option_type=right
                )
                rows.append((DAY, DAY + pd.Timedelta(days=dte), dte, strike, right, mid))
    df = pd.DataFrame(rows, columns=["date", "expiration", "dte", "strike", "right", "mid"])
    df["bid"], df["ask"] = df["mid"] * 0.99, df["mid"] * 1.01
    return df.reindex(columns=OPTION_PREMIUM_COLUMNS).fillna(0.0)


class _Conn(MarketDataConnector):
    """The real connector with a made-up stock; the stored quotes go through its own code."""

    def get_ohlcv(self, ticker, start_date=None, end_date=None):
        return _history().copy()

    def get_fundamentals(self, ticker, as_of=None):
        return {"implied_vol_atm": IV, "volatility_30d": IV, "dividend_yield": 0.0}

    def get_risk_free_rate(self, as_of=None):
        return RATE

    def get_iv_history(self, ticker, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_next_earnings(self, ticker, as_of=None):
        return None

    def get_next_dividend(self, ticker, as_of=None):
        return None

    def get_corporate_actions(self, ticker, *args, **kwargs):
        return pd.DataFrame()


@pytest.fixture
def conn(tmp_path, monkeypatch):
    """Returns a function: a connector that holds the given quotes for TEST, or none at all."""

    def make(quotes: pd.DataFrame | None = None) -> _Conn:
        monkeypatch.setenv("SWE_OPTION_PREMIUM_DIR", str(tmp_path))
        if quotes is not None:
            quotes.to_parquet(tmp_path / "TEST.parquet", index=False)
        return _Conn(str(tmp_path))

    return make


_REGIMES: dict = {}  # the same history every time, so its regime model is fitted once


def _runner(connector) -> WheelRunner:
    runner = WheelRunner()
    runner._connector, runner._hmm_regime_cache = connector, _REGIMES
    return runner


def _rank(kind: str, connector) -> pd.DataFrame:
    runner = _runner(connector)
    common = {"as_of": DAY.date().isoformat(), "min_ev_dollars": -1e9, "use_event_gate": False}
    if kind == "put":
        # use_credit_regime would ask FRED over the network.
        return runner.rank_candidates_by_ev(tickers=["TEST"], use_credit_regime=False, **common)
    if kind == "call":
        return runner.rank_covered_calls_by_ev(ticker="TEST", shares_held=100, top_n=99, **common)
    return runner.rank_strangles_by_ev(ticker="TEST", use_timing_gate=False, top_n=99, **common)


def _legs(kind: str) -> list[str]:
    return ["put_", "call_"] if kind == "strangle" else [""]


KINDS = pytest.mark.parametrize("kind", ["put", "call", "strangle"])


@KINDS
@pytest.mark.parametrize("scale", [4.0, 3.0, 2.0, 1.33, 1.06, 1.04, 0.96, 0.9, 0.5])
def test_a_quote_on_another_scale_is_refused(kind, scale, conn):
    calculated = _rank(kind, conn())  # before the quotes are written
    ranked = _rank(kind, conn(_quotes(scale=scale)))
    assert len(ranked) and len(ranked) == len(calculated)
    for leg in _legs(kind):
        assert set(ranked[f"{leg}premium_source"]) == {"synthetic_bsm"}
        assert set(ranked[f"{leg}premium_check"]) == {"refused_scale"}
    # Nothing of the refused quote is left: every other value is the calculated one.
    checks = [c for c in ranked if c.endswith("premium_check")]
    pd.testing.assert_frame_equal(ranked.drop(columns=checks), calculated.drop(columns=checks))
    # The result says what was refused, and why.
    refused = ranked.attrs["quote_refusals"]
    assert len(refused) == len(ranked) * len(_legs(kind))
    assert {r["right"] for r in refused} <= {"put", "call"}
    for r in refused:
        assert r["options_show"] == pytest.approx(SPOT * scale, rel=0.01)
        assert r["spot"] == SPOT and r["distance"] > 0.03 and r["date"] == DAY.date().isoformat()


@KINDS
@pytest.mark.parametrize("unit", [100.0, 10.0, 0.1, 0.01])
def test_premiums_in_a_wrong_unit_are_refused(kind, unit, conn):
    ranked = _rank(kind, conn(_quotes(unit=unit)))
    assert len(ranked)
    for leg in _legs(kind):
        assert set(ranked[f"{leg}premium_check"]) == {"refused_scale"}


@pytest.mark.parametrize("strikes", [3, 5, 40])
@pytest.mark.parametrize(("unit", "fits"), [(1.0, True), (100.0, False), (0.01, False)])
def test_a_wrong_unit_is_found_on_very_dense_strikes(unit, fits, strikes, conn):
    # One expiration, strikes 0.025% of the price apart, as for a stock at 4,000 dollars with
    # one dollar between strikes: near the money call and put differ too little to show it.
    rows = []
    for strike in SPOT + 0.025 * (np.arange(strikes) - strikes // 2):
        for right in ("call", "put"):
            mid = unit * black_scholes_price(
                S=SPOT, K=strike, T=35 / 365.0, r=0.0, sigma=IV, option_type=right
            )
            rows.append((DAY, DAY + pd.Timedelta(days=35), 35, strike, right, mid))
    dense = pd.DataFrame(rows, columns=["date", "expiration", "dte", "strike", "right", "mid"])
    dense = dense.reindex(columns=OPTION_PREMIUM_COLUMNS).fillna(0.0)
    distance = conn(dense).option_quote_scale("TEST", DAY, SPOT)[1]
    assert (distance < 0.001) if fits else (distance > 0.9)


@KINDS
@pytest.mark.parametrize("scale", [1.0, 1.02, 0.98])
def test_a_quote_that_fits_is_used(kind, scale, conn):
    quotes = _quotes(scale=scale)
    ranked = _rank(kind, conn(quotes))
    assert len(ranked) and ranked.attrs["quote_refusals"] == []
    held = set(quotes["mid"].round(3))
    for leg in _legs(kind):
        assert set(ranked[f"{leg}premium_source"]) == {"market_mid"}
        assert set(ranked[f"{leg}premium_check"]) == {"ok"}
        assert set(ranked[f"{leg}premium"]) <= held


@KINDS
@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_numbers_stored_as_text_are_read_as_numbers(kind, scale, conn):
    quotes = _quotes(scale=scale)
    expected = _rank(kind, conn(quotes))
    text = quotes.astype({"dte": str, "strike": str, "mid": str})
    pd.testing.assert_frame_equal(_rank(kind, conn(text)), expected)


def test_text_that_is_no_number_does_not_stop_a_ranking(conn):
    ranked = _rank("put", conn(_quotes().assign(dte="unknown")))
    assert len(ranked) and set(ranked["premium_check"]) == {"none"}


def test_a_quote_that_cannot_be_compared_is_used_and_says_so(conn):
    ranked = _rank("put", conn(_quotes(sides=("put",))))
    assert set(ranked["premium_source"]) == {"market_mid"}
    assert set(ranked["premium_check"]) == {"not_checked"}


@KINDS
def test_without_a_quote_the_result_says_none(kind, conn):
    ranked = _rank(kind, conn())
    assert len(ranked) and ranked.attrs["quote_refusals"] == []
    for leg in _legs(kind):
        assert set(ranked[f"{leg}premium_source"]) == {"synthetic_bsm"}
        assert set(ranked[f"{leg}premium_check"]) == {"none"}


def test_the_grid_of_one_stock_passes_refusals_on(conn):
    grid = _runner(conn(_quotes(scale=2.0))).explore_ticker(
        "TEST",
        (0.25,),
        (28, 35),
        as_of=DAY.date().isoformat(),
        use_event_gate=False,
        use_credit_regime=False,
    )
    assert len(grid) == 2 and set(grid["premium_check"]) == {"refused_scale"}
    assert [r["dte"] for r in grid.attrs["quote_refusals"]] == [28, 35]


class _Stub:
    """One valid quote, and a chosen answer of the scale check."""

    def __init__(self, distance=None, error=None):
        self.distance, self.error = distance, error

    def list_option_expirations(self, ticker, as_of=None, **kwargs):
        return [(DAY + pd.Timedelta(days=35)).date().isoformat()]

    def get_option_premium(self, ticker, strike, expiry, right="put", as_of=None, **kwargs):
        return {"date": DAY, "expiration": expiry, "dte": 35, "strike": strike, "mid": 1.0}

    def option_quote_scale(self, ticker, date, spot):
        if self.error:
            raise self.error
        return None if self.distance is None else (spot * (1 + self.distance), self.distance)


def _use(connector):
    refusals: list[dict] = []
    quote, said = _usable_real_premium(
        connector,
        "TEST",
        (DAY + pd.Timedelta(days=35)).date(),
        95.0,
        "put",
        DAY.date().isoformat(),
        spot=SPOT,
        spot_date=DAY,
        dte_target=35,
        refusals=refusals,
    )
    return quote is not None, said, len(refusals)


@pytest.mark.parametrize(
    ("distance", "expected"),
    [
        (0.0, (True, "ok", 0)),
        (abs(97.0 / 100.0 - 1.0), (True, "ok", 0)),  # exactly 3%, a hair more in binary
        (0.0301, (False, "refused_scale", 1)),
        (None, (True, "not_checked", 0)),
    ],
)
def test_the_limit_is_three_percent(distance, expected):
    assert _use(_Stub(distance)) == expected


def test_an_error_in_the_check_is_not_hidden():
    with pytest.raises(ZeroDivisionError):
        _use(_Stub(error=ZeroDivisionError()))


@pytest.mark.parametrize(
    ("actions", "factor"),
    [
        ([("Stock Dividend", 3.0)], 4.0),  # NVDA 2021: three shares added to each old one
        ([("Stock Dividend", 2.0)], 3.0),  # CSX 2021
        ([("Stock Dividend", 0.03)], 1.03),
        ([("Stock Split", 10.0)], 10.0),
        ([("Stock Dividend", 3.0), ("Stock Split", 10.0)], 40.0),
        ([("Spin-Off", 1.5)], 1.0),  # no price factor is known: left alone, then refused
    ],
)
def test_the_two_names_of_a_split_rescale_old_quotes(actions, factor, conn, monkeypatch):
    connector = conn(_quotes(scale=factor))
    after = DAY + pd.Timedelta(days=1)
    table = pd.DataFrame(actions, columns=["action_type", "ratio"]).assign(effective_date=after)
    monkeypatch.setattr(connector, "get_corporate_actions", lambda *a, **k: table)
    shown, distance = connector.option_quote_scale("TEST", DAY, SPOT)
    assert shown == pytest.approx(SPOT, rel=0.01) and distance < 0.01


def test_a_split_leaves_later_quotes_alone(conn, monkeypatch):
    connector = conn(_quotes())
    table = pd.DataFrame({"action_type": ["Stock Dividend"], "ratio": [3.0], "effective_date": DAY})
    monkeypatch.setattr(connector, "get_corporate_actions", lambda *a, **k: table)
    assert connector.option_quote_scale("TEST", DAY, SPOT)[1] < 0.01
