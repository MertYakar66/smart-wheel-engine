"""More shapes a new feed could send to the read path (synthetic data only).

The other upcoming-feed tests do not write these shapes: a placeholder in a YYYYMMDD integer date
column, bars whose prices sit a rounding hair apart, copies of a bar equal in price
but not in another column, a date stamped at UTC midnight, and date tokens no
calendar holds. These tests write each shape into a synthetic folder and assert
what a careful reader does. Builders: ``tests/test_upcoming_fixtures.py``.

``xfail(strict=True)`` marks a shape the reader at ``f81f8e7`` gets wrong
(2026-11-25); each marker comes off with its fix. Two tests are plain pins of shapes
it reads correctly and a careless change to the reader would break.
"""

from __future__ import annotations

import pandas as pd
import pytest

from engine.data_connector import MarketDataConnector
from tests.test_upcoming_fixtures import (
    AS_OF,
    TICKER,
    bars,
    drops_for,
    isolate_data_root,
    rank,
    to_file_layout,
    write_market,
)

ANNOUNCEMENT = pd.Timestamp(AS_OF) + pd.Timedelta(days=20)  # inside the trade window


@pytest.fixture
def folder(tmp_path, monkeypatch):
    isolate_data_root(monkeypatch, tmp_path)
    monkeypatch.setenv("SWE_OPTION_PREMIUM_DIR", str(tmp_path / "no_rail"))
    return tmp_path / "data"


def _locked_out(out: pd.DataFrame) -> bool:
    return len(out) == 0 and any(d.get("gate") == "event" for d in drops_for(out))


# ---------------------------------------------------------------------------
# Earnings dates
# ---------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="2026-12-23: the reader takes an integer date for nanoseconds since 1970, so "
    "20260115 becomes a day in 1970, the announcement is lost and the lockout is disarmed. "
    "The placeholder beside it is there for the fix: it must not make a repaired reader "
    "give up on the whole column. Remove with the fix.",
)
@pytest.mark.parametrize("placeholder", [0, 99991231], ids=["zero", "far-future"])
def test_a_placeholder_in_an_integer_date_column_does_not_disarm_the_lockout(folder, placeholder):
    earn = pd.DataFrame(
        {
            "ticker": TICKER,
            "announcement_date": [int(ANNOUNCEMENT.strftime("%Y%m%d")), placeholder],
            "announcement_time": "AMC",
        }
    )
    out = rank(write_market(folder, earn=earn))
    assert _locked_out(out), f"the announcement was lost: rows={len(out)}, drops={drops_for(out)}"


@pytest.mark.xfail(
    strict=True,
    raises=(AssertionError, TypeError),
    reason="2026-11-25: a date-only value stamped "
    "at UTC midnight ('...T00:00:00Z') means that calendar date; at f81f8e7 the "
    "zone-aware value raises in the lookup (TypeError), and read as New York time it "
    "becomes 20:00 on the day before, so the event is registered a day early. Remove "
    "with the fix.",
)
def test_an_announcement_stamped_at_utc_midnight_is_read_as_its_date(folder):
    earn = pd.DataFrame(
        [
            {
                "ticker": TICKER,
                "announcement_date": ANNOUNCEMENT.strftime("%Y-%m-%d") + "T00:00:00Z",
                "announcement_time": "AMC",
            }
        ]
    )
    market = write_market(folder, earn=earn)
    nxt = MarketDataConnector(data_dir=str(market.folder)).get_next_earnings(TICKER, AS_OF)
    assert nxt is not None, "the announcement was not found"
    got = pd.Timestamp(nxt["announcement_date"])
    if got.tzinfo is not None:
        got = got.tz_convert(None)
    assert got.normalize() == ANNOUNCEMENT, f"read as {got}, not {ANNOUNCEMENT.date()}"


# ---------------------------------------------------------------------------
# Bars
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "prices",
    [
        pytest.param((32.5, 33.333333, 32.0, 33.333334), id="close-a-hair-above-the-high"),
        pytest.param((32.5, 33.0, 32.0, 31.999999), id="close-a-hair-below-the-low"),
    ],
)
def test_a_near_equal_bar_is_served_with_its_true_close(folder, prices):
    """A pin of what works: these bars, in the held files' layout, are served with their true
    close. A reader that decides the column order without a tolerance would take the open
    for the close of the first (a 2.5% wrong spot) and refuse the second."""
    b = bars()
    last = len(b) - 1
    b.loc[last, ["open", "high", "low", "close"]] = prices
    write_market(folder, ohlcv=to_file_layout(b))
    served = MarketDataConnector(data_dir=str(folder)).get_ohlcv(TICKER)
    day = pd.Timestamp(b["date"].iloc[last]).normalize()
    on_day = served[pd.to_datetime(served.index).normalize() == day]
    assert len(on_day) == 1, f"{len(on_day)} bar(s) served for the near-equal day"
    assert float(on_day["close"].iloc[0]) == pytest.approx(prices[3], abs=1e-9)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="2026-11-25: two copies of a bar that "
    "agree on every price but not on volume are one day's bar; f81f8e7 serves both "
    "(the monolith read keeps duplicates), and refusing both ends the history a day "
    "early. Remove with the fix.",
)
def test_copies_equal_in_price_give_one_bar_for_the_day(folder):
    b = bars()
    layout = to_file_layout(b)
    twin = layout.iloc[[-1]].copy()
    twin["volume"] = twin["volume"] * 2
    write_market(folder, ohlcv=pd.concat([layout, twin], ignore_index=True))
    served = MarketDataConnector(data_dir=str(folder)).get_ohlcv(TICKER)
    day = pd.Timestamp(b["date"].iloc[-1]).normalize()
    on_day = served[pd.to_datetime(served.index).normalize() == day]
    assert len(on_day) == 1, f"{len(on_day)} bar(s) served for the copied day"
    assert float(on_day["close"].iloc[0]) == pytest.approx(float(b["close"].iloc[-1]), rel=1e-12)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="2026-11-25: a price file whose older rows are in the held "
    "(rotated) layout and whose newest rows are canonical, D40 point 18's seam if a "
    "refreshed feed is canonical and read through the same table. At f81f8e7 every bar "
    "is rotated, so the newest rows carry wrong prices; a reader that serves only the "
    "majority order can drop the newest rows and still rank the name on an older spot. "
    "Every bar must be served with its true close, or the name refused for its price "
    "data. Remove with the fix.",
)
def test_a_canonical_refresh_after_the_held_rows_is_served_true_or_refused(folder):
    b = bars()
    n_new = 3  # a few days of a refreshed feed
    old, new = b.iloc[:-n_new], b.iloc[-n_new:]
    canonical = pd.DataFrame(
        {
            "date": pd.to_datetime(new["date"]).dt.strftime("%Y-%m-%d"),
            "ticker": TICKER,
            "open": new["open"].to_numpy(),
            "high": new["high"].to_numpy(),
            "low": new["low"].to_numpy(),
            "close": new["close"].to_numpy(),
            "volume": new["volume"].to_numpy(),
        }
    )
    market = write_market(
        folder, ohlcv=pd.concat([to_file_layout(old), canonical], ignore_index=True)
    )
    served = MarketDataConnector(data_dir=str(market.folder)).get_ohlcv(TICKER)
    true_close = pd.Series(b["close"].to_numpy(), index=pd.to_datetime(b["date"]).dt.normalize())
    got = pd.Series(served["close"].to_numpy(), index=pd.to_datetime(served.index).normalize())
    served_true = len(got) == len(true_close) and bool(
        ((got - true_close.reindex(got.index)).abs() < 1e-9).all()
    )
    out = rank(market)
    # refused for its price data, not for some other gate
    refused = len(out) == 0 and any(d.get("gate") == "data" for d in drops_for(out))
    assert served_true or refused, (
        f"{len(got)} of {len(true_close)} bars served, "
        f"{int(((got - true_close.reindex(got.index)).abs() < 1e-9).sum())} with the true close; "
        f"rank rows {len(out)}"
    )


def _with_token(folder, token: str):
    b = bars()
    layout = to_file_layout(b)
    bad = layout.iloc[[len(layout) // 2]].copy()
    bad["date"] = token
    market = write_market(folder, ohlcv=pd.concat([layout, bad], ignore_index=True))
    return b, market


@pytest.mark.parametrize("token", ["2025Q3", "2025", "99999999", "20251399"])
def test_a_bad_date_token_neither_moves_the_frontier_nor_invents_a_day(folder, token):
    """A pin of what works: a row whose date no calendar holds has no date, so the price
    frontier stays the real last day and no real day gains a bar. A reader that accepts
    partial dates ('2025Q3' as 2025-07-01, '2025' as 2025-01-01) would move the frontier
    and invent bars."""
    b, market = _with_token(folder, token)
    conn = MarketDataConnector(data_dir=str(market.folder))
    frontier = conn.get_data_frontier()
    assert frontier is not None and pd.Timestamp(frontier).normalize() == market.dates[-1]
    served = conn.get_ohlcv(TICKER)
    dated = pd.to_datetime(served.index)
    dated = dated[~dated.isna()].normalize()
    valid = set(pd.to_datetime(b["date"]).dt.normalize())
    assert set(dated) <= valid, f"invented days: {sorted(set(dated) - valid)[:3]}"
    assert dated.is_unique, "a real day gained a second bar"


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="2026-11-25: a row whose date no calendar holds ('20251399', "
    "month 13) is served by get_ohlcv as a bar dated NaT, carrying another day's "
    "prices; a dated rank filters it out, but any reader of 'the last bar' by position "
    "gets it. Remove when such rows are dropped (or refused) with a reason.",
)
def test_a_row_with_an_impossible_date_is_not_served_as_a_bar(folder):
    b, market = _with_token(folder, "20251399")
    served = MarketDataConnector(data_dir=str(market.folder)).get_ohlcv(TICKER)
    assert not pd.to_datetime(served.index).isna().any(), "a bar dated NaT is served"
    assert len(served) == len(b)
