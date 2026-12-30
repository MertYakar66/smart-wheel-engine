"""Upcoming stock-bar, implied-volatility and rate feeds (synthetic data only).

DECISIONS.md D40 point 2: the first update refreshes stock bars, interest rates
and volatility series; point 18: frozen files stay as they are and "one chained
reader serves frozen rows up to 2 July 2026 and new rows after"; point 3: the
rotated price file gets a converted copy and a changed reader. These tests feed
synthetic bars, volatility panels and rate files with the faults such a refresh
can carry (rows out of order, overlapping seams, a header-only file, a missing
column, a stale frontier, a unit change, a correctly labelled file where a
rotated one is expected) through ``MarketDataConnector`` and the real puts
ranker. Builders: ``tests/test_upcoming_fixtures.py``.

``xfail(strict=True)`` marks a defect or a planned change at ``f81f8e7``
(2026-11-24); each marker comes off with its fix. A refusal counts only by
its exact gate or drop, so a rejection for something else cannot satisfy one. Two
of them are planned changes, not reading errors: the engine sees that the data is
stale or missing, and then falls back. They are
D40 point 12's own words for what lands "before the first live rank on new
data": "A name on stale implied volatility drops, with a reason, rather than use
the snapshot" and "A refusal in place of the 5% rate fallback". The dated-``as_of``
case of the snapshot-IV fallback is already pinned by
``tests/test_held_finding_iv_fallback_lookahead.py`` and is not repeated here.
"""

from __future__ import annotations

import pandas as pd
import pytest

from engine.data_connector import MarketDataConnector
from tests.test_upcoming_fixtures import (
    TICKER,
    bars,
    drops_for,
    fundamentals,
    isolate_data_root,
    last_business_day,
    rank,
    to_file_layout,
    vol_iv,
    write_market,
)

_KEY = ("spot", "strike", "premium", "iv", "ev_dollars", "prob_profit")
# What the engine writes today when a name has no usable implied volatility.
_NO_IV_TODAY = ("data", "IV missing or non-positive")


def _check_refusal(out: pd.DataFrame, gate: str) -> None:
    """The name is refused, once, by exactly this gate.

    Still priced is an ``AssertionError``: the rule is not built, the expected failure.
    Refused by anything else is a plain failure, not an expected one, so it shows. The
    gate is compared as a whole; words in a reason can always be met by another sentence.
    No such gate exists yet: whoever builds the rule uses the name or changes it here."""
    assert len(out) == 0, f"still priced: iv={out.iloc[0]['iv']}"
    gates = [d.get("gate") for d in drops_for(out)]
    if gates != [gate]:
        pytest.fail(f"refused by {gates}, not by {gate!r} alone: {drops_for(out)}")


@pytest.fixture
def folder(tmp_path, monkeypatch):
    isolate_data_root(monkeypatch, tmp_path)
    monkeypatch.setenv("SWE_OPTION_PREMIUM_DIR", str(tmp_path / "no_rail"))
    return tmp_path / "data"


def _row(out: pd.DataFrame) -> tuple:
    assert len(out) == 1, f"expected one row; drops={out.attrs.get('drops')}"
    r = out.iloc[0]
    return tuple(round(float(r[k]), 9) for k in _KEY)


def _outcome(out: pd.DataFrame) -> tuple:
    """A row's key numbers, or the drop: both are valid outcomes to compare."""
    if len(out) == 0:
        return ("no row",)
    r = out.iloc[0]
    return tuple(round(float(r[k]), 9) for k in _KEY)


@pytest.fixture
def reference(folder):
    return _row(rank(write_market(folder)))


# ---------------------------------------------------------------------------
# Shapes the reader handles today (pins)
# ---------------------------------------------------------------------------


def test_rows_out_of_order_give_the_same_row(folder, reference):
    shuffled = to_file_layout(bars()).sample(frac=1.0, random_state=7)
    assert _row(rank(write_market(folder, ohlcv=shuffled))) == reference


def test_an_exchange_suffix_on_the_ticker_gives_the_same_row(folder, reference):
    b = bars()
    dates = pd.DatetimeIndex(b["date"])
    v = vol_iv(dates)
    v["ticker"] = f"{TICKER} UN"
    f = fundamentals()
    f["ticker"] = f"{TICKER} UN"
    market = write_market(folder, ohlcv=to_file_layout(b, ticker=f"{TICKER} UN"), vol=v, fund=f)
    assert _row(rank(market)) == reference


def test_bars_after_the_as_of_date_change_nothing(folder, reference):
    """No look-ahead: wild bars dated after ``as_of`` (a chained reader's new
    rows, seen from a dated replay) must not move the row."""
    b = bars()
    after = pd.DataFrame(
        {
            "date": pd.bdate_range(start=b["date"].iloc[-1] + pd.Timedelta(days=1), periods=30),
            "open": 500.0,
            "high": 600.0,
            "low": 400.0,
            "close": 550.0,
            "volume": 1,
        }
    )
    both = pd.concat([to_file_layout(b), to_file_layout(after)], ignore_index=True)
    assert _row(rank(write_market(folder, ohlcv=both))) == reference


def test_a_header_only_price_file_drops_the_name_with_a_reason(folder):
    empty = to_file_layout(bars()).iloc[0:0]
    out = rank(write_market(folder, ohlcv=empty))
    assert len(out) == 0
    assert any(d["gate"] == "data" and "no OHLCV" in d["reason"] for d in drops_for(out))


def test_a_price_file_without_a_close_column_drops_the_name_with_a_reason(folder):
    out = rank(write_market(folder, ohlcv=to_file_layout(bars()).drop(columns=["close"])))
    assert len(out) == 0
    assert any(d["gate"] == "data" for d in drops_for(out))


def test_a_frontier_more_than_thirty_days_old_drops_the_name_with_a_reason(folder):
    market = write_market(folder, end="2025-02-04")
    out = rank(market, as_of="2025-03-14")
    assert len(out) == 0
    assert any("beyond latest data" in d["reason"] for d in drops_for(out))


def test_an_absurd_implied_vol_drops_the_name_with_a_reason(folder):
    out = rank(write_market(folder, iv=5000.0))
    assert len(out) == 0
    assert any("IV degenerate" in d["reason"] for d in drops_for(out))


# ---------------------------------------------------------------------------
# Defects and planned changes (xfail strict)
# ---------------------------------------------------------------------------

_DUPLICATES = (
    "2026-11-24: the monolith read keeps duplicate (ticker, date) bars "
    "(engine/data_connector.py _load drops duplicates only on the deep-history path), "
    "so a seam where two files overlap serves both bars and the file order decides "
    "the spot and the return history. Remove with the fix."
)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=_DUPLICATES)
def test_the_reader_serves_one_bar_per_day(folder):
    b = bars()
    twin = to_file_layout(b).iloc[[-1]].copy()
    for col in ("open", "high", "low", "close"):
        twin[col] = twin[col] * 1.5
    write_market(folder, ohlcv=pd.concat([to_file_layout(b), twin], ignore_index=True))
    served = MarketDataConnector(data_dir=str(folder)).get_ohlcv(TICKER)
    assert served.index.is_unique, f"{int(served.index.duplicated().sum())} day(s) served twice"


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=_DUPLICATES)
def test_overlapping_bars_do_not_make_the_row_depend_on_file_order(folder, tmp_path):
    b = bars()
    clean = to_file_layout(b)
    twin = clean.iloc[[-1]].copy()
    for col in ("open", "high", "low", "close"):
        twin[col] = twin[col] * 1.5
    outcomes = []
    for i, rows in enumerate(
        (pd.concat([clean, twin]), pd.concat([clean.iloc[:-1], twin, clean.iloc[[-1]]]))
    ):
        outcomes.append(_outcome(rank(write_market(tmp_path / f"order_{i}", ohlcv=rows))))
    assert outcomes[0] == outcomes[1], f"file order decides the row: {outcomes}"


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="2026-11-24: get_ohlcv renames the rotated Bloomberg labels "
    "unconditionally; a correctly labelled file is served with close = the day's "
    "high on every bar, and _validate_ohlcv_invariants only logs (once per process). "
    "D40 point 3 plans a converted copy and a changed reader. Remove with the fix.",
)
def test_served_bars_are_internally_consistent_or_not_served(folder):
    """A file whose labels do not match the reader's expectation must not be
    served as prices: every served bar has low <= open, close <= high."""
    b = bars()
    canonical = pd.DataFrame(
        {
            "date": b["date"].dt.strftime("%Y-%m-%d"),
            "ticker": TICKER,
            "open": b["open"],
            "high": b["high"],
            "low": b["low"],
            "close": b["close"],
            "volume": b["volume"],
        }
    )
    write_market(folder, ohlcv=canonical)
    served = MarketDataConnector(data_dir=str(folder)).get_ohlcv(TICKER)
    bad = (served["high"] < served[["open", "close"]].max(axis=1)) | (
        served["low"] > served[["open", "close"]].min(axis=1)
    )
    assert not bad.any(), f"{int(bad.sum())} of {len(served)} served bars break low <= o,c <= high"


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="2026-11-24: an implied-vol series in decimal units (0.40) is "
    "nulled by the percent band (engine/data_connector.py _IV_LOW_FLOOR = 3.0), then "
    "the puts ranker falls back to fundamentals['volatility_30d'], realized volatility, "
    "and prices with it as if it were implied (engine/wheel_runner.py, the IV fallback "
    "after _resolve_pit_atm_iv). Remove with the fix.",
)
def test_a_live_rank_never_prices_with_realized_vol_in_place_of_implied(folder):
    live = last_business_day()
    b = bars(end=live)
    dates = pd.DatetimeIndex(b["date"])
    market = write_market(
        folder,
        end=live,
        vol=vol_iv(dates, iv=0.40, rv=15.0),
        fund=fundamentals(iv=0.40, rv=15.0),
    )
    out = rank(market, live=True)
    if len(out):
        assert out.iloc[0]["iv"] == pytest.approx(0.40), "not priced with its implied vol"
    else:
        dropped = [(d.get("gate"), d.get("reason")) for d in drops_for(out)]
        if dropped != [_NO_IV_TODAY]:
            pytest.fail(f"refused by {dropped}, not for its implied volatility alone")


def test_a_live_rank_prices_with_the_implied_series_when_it_is_in_percent(folder):
    """The control for the test above: the same folder in percent units."""
    live = last_business_day()
    dates = pd.DatetimeIndex(bars(end=live)["date"])
    market = write_market(
        folder,
        end=live,
        vol=vol_iv(dates, iv=40.0, rv=15.0),
        fund=fundamentals(iv=40.0, rv=15.0),
    )
    out = rank(market, live=True)
    assert len(out) == 1
    assert out.iloc[0]["iv"] == pytest.approx(0.40)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="D40 point 12 (agreed, not yet built): 'A name on stale implied volatility "
    "drops, with a reason, rather than use the snapshot.' Today a live rank whose IV "
    "history ends 60 sessions before the price frontier prices with the snapshot IV. "
    "Remove when it lands.",
)
def test_a_live_rank_drops_a_name_on_stale_implied_vol(folder):
    live = last_business_day()
    b = bars(end=live)
    dates = pd.DatetimeIndex(b["date"])
    market = write_market(
        folder,
        end=live,
        vol=vol_iv(dates[:-60], iv=40.0),
        fund=fundamentals(iv=25.0),
    )
    out = rank(market, live=True)
    _check_refusal(out, "stale_iv")


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="D40 point 12 (agreed, not yet built): 'A refusal in place of the 5% rate "
    "fallback.' Today a live rank with no treasury data prices at 5% "
    "(engine/wheel_runner.py risk_free_rate = 0.05). Note for the fix: "
    "tests/test_data_to_engine.py::test_dividend_yield_reaches_bsm_carry builds a "
    "folder with no treasury file. Remove when it lands.",
)
def test_a_live_rank_refuses_when_no_rate_is_known(folder):
    live = last_business_day()
    out = rank(write_market(folder, end=live, with_treasury=False), live=True)
    _check_refusal(out, "risk_free_rate")


def test_only_the_exact_gate_counts_as_a_planned_refusal():
    """The control for the two refusals: another rejection is a plain failure."""

    def refused_by(*gates: str) -> pd.DataFrame:
        out = pd.DataFrame()
        why = "missing IV, risk-free rate available"  # words that fit, about something else
        out.attrs["drops"] = [{"ticker": TICKER, "gate": g, "reason": why} for g in gates]
        return out

    for gate in ("stale_iv", "risk_free_rate"):
        _check_refusal(refused_by(gate), gate)
        for other in ((), ("data",), ("event",), (gate, "data"), (gate, gate)):
            with pytest.raises(pytest.fail.Exception, match="refused by"):
                _check_refusal(refused_by(*other), gate)
        with pytest.raises(AssertionError, match="still priced"):
            _check_refusal(pd.DataFrame({"iv": [0.25]}), gate)


def test_a_live_rank_with_a_rate_file_prices(folder):
    """The control for the test above."""
    live = last_business_day()
    assert len(rank(write_market(folder, end=live), live=True)) == 1
