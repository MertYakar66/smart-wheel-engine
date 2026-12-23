"""Upcoming earnings-date feeds and the earnings lockout (synthetic data only).

DECISIONS.md D40 point 2 refreshes earnings dates, and point 3 settles that "in a
live rank, a company with no known earnings date is removed, with a stated
reason". The lockout reads ``sp500_earnings.csv`` through
``MarketDataConnector.get_next_earnings`` / ``get_recent_earnings``; the date
column is parsed with ``pd.to_datetime(errors="coerce")`` and compared with a
date without a time zone. These tests write the same announcement, 20 days
after ``as_of`` and so inside the 35-day trade window, in the formats a new
feed can use, and check that the name is locked out each time. Builders:
``tests/test_upcoming_fixtures.py``.

``xfail(strict=True)`` marks formats that disarm the lockout at ``f81f8e7``
(2026-11-24). The ranker fails open on a lookup error by design
(``engine/wheel_runner.py`` ``_fetch_next_earnings``: "an error is not evidence
of an event"), and a date that parses into the past simply finds no future
announcement; either way the name is ranked through its earnings. A feed in day-first
form (``03/04/2025`` for 3 April) is read month-first and cannot be told apart
from a real 4 March by the reader; that is an open point for the feed's
contract, not a test here.
"""

from __future__ import annotations

import pandas as pd
import pytest

from engine.data_connector import MarketDataConnector
from tests.test_upcoming_fixtures import (
    AS_OF,
    TICKER,
    drops_for,
    isolate_data_root,
    rank,
    write_market,
)

ANNOUNCEMENT = pd.Timestamp(AS_OF) + pd.Timedelta(days=20)  # inside the window


@pytest.fixture
def folder(tmp_path, monkeypatch):
    isolate_data_root(monkeypatch, tmp_path)
    monkeypatch.setenv("SWE_OPTION_PREMIUM_DIR", str(tmp_path / "no_rail"))
    return tmp_path / "data"


def _with_announcement(folder, value) -> object:
    earn = pd.DataFrame(
        [{"ticker": TICKER, "announcement_date": value, "announcement_time": "AMC"}]
    )
    return write_market(folder, earn=earn)


def _locked_out(out: pd.DataFrame) -> bool:
    return len(out) == 0 and any(d.get("gate") == "event" for d in drops_for(out))


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(ANNOUNCEMENT.strftime("%Y-%m-%d"), id="iso-date"),
        pytest.param(ANNOUNCEMENT.strftime("%Y-%m-%d") + " 20:00", id="iso-date-and-time"),
        pytest.param(ANNOUNCEMENT.strftime("%m/%d/%Y"), id="month-first"),
    ],
)
def test_an_announcement_inside_the_window_locks_the_name_out(folder, value):
    out = rank(_with_announcement(folder, value))
    assert _locked_out(out), f"not locked out; drops={drops_for(out)}"


def test_an_announcement_outside_the_window_leaves_the_name_ranked(folder):
    later = (pd.Timestamp(AS_OF) + pd.Timedelta(days=70)).strftime("%Y-%m-%d")
    assert len(rank(_with_announcement(folder, later))) == 1


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="2026-11-24: an all-digit YYYYMMDD column is read as integers "
    "and pd.to_datetime turns them into nanoseconds after 1970, so no future "
    "announcement is found and the lockout is not armed. Remove with the fix (or with "
    "D40 point 3's removal of names with no known earnings date).",
)
def test_a_yyyymmdd_integer_announcement_still_locks_the_name_out(folder):
    out = rank(_with_announcement(folder, int(ANNOUNCEMENT.strftime("%Y%m%d"))))
    assert _locked_out(out), "ranked through its earnings"


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="2026-11-24: an ISO timestamp with a zone ('...T20:00:00Z') parses "
    "to a tz-aware column; get_next_earnings then raises TypeError against the naive "
    "as_of, and the ranker fails open (logged warning, lockout not armed). Remove with "
    "the fix.",
)
def test_a_tz_aware_announcement_still_locks_the_name_out(folder):
    value = ANNOUNCEMENT.strftime("%Y-%m-%d") + "T20:00:00Z"
    out = rank(_with_announcement(folder, value))
    assert _locked_out(out), "ranked through its earnings"


def test_the_tz_aware_announcement_is_a_lookup_error_not_a_missing_date(folder):
    """Pins where the tz-aware case fails, so the fix lands in the right place."""
    value = ANNOUNCEMENT.strftime("%Y-%m-%d") + "T20:00:00Z"
    market = _with_announcement(folder, value)
    with pytest.raises(TypeError):
        MarketDataConnector(data_dir=str(market.folder)).get_next_earnings(TICKER, AS_OF)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="2026-11-24: a column that mixes the frozen file's ISO dates with a "
    "new feed's rows in another form (as one chained reader over both would give, D40 "
    "point 18) loses the new rows: pandas takes the format from the first value and "
    "turns the rest into NaT, silently, so the lockout is not armed. Remove with "
    "the fix.",
)
@pytest.mark.parametrize(
    "new_form",
    [
        pytest.param(lambda d: d.strftime("%Y-%m-%d") + "T20:00:00Z", id="zone-aware"),
        pytest.param(lambda d: d.strftime("%Y%m%d"), id="yyyymmdd-string"),
    ],
)
def test_a_seam_of_two_date_forms_still_locks_the_name_out(folder, new_form):
    earlier = (pd.Timestamp(AS_OF) - pd.Timedelta(days=20)).strftime("%Y-%m-%d")
    earn = pd.DataFrame(
        {
            "ticker": TICKER,
            "announcement_date": [earlier, new_form(ANNOUNCEMENT)],
            "announcement_time": "AMC",
        }
    )
    out = rank(write_market(folder, earn=earn))
    assert _locked_out(out), "ranked through its earnings: the new row's date was lost"
