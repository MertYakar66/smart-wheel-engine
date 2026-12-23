"""Upcoming option-chain feeds through the option-premium rail (synthetic data only).

DECISIONS.md D40 point 2 adds new option chains for 0 to 45 days. Today the path
from a chain to a ranked row is the option-premium rail: per-ticker parquet files
in ``SWE_OPTION_PREMIUM_DIR`` (contract ``OPTION_PREMIUM_COLUMNS``), served by
``MarketDataConnector.get_option_premium_chain`` / ``get_option_premium`` /
``list_option_expirations`` (``engine/data_connector.py``), picked by
``engine/wheel_runner.py`` ``_resolve_real_premium`` and priced by
``EVEngine.evaluate`` inside ``WheelRunner.rank_candidates_by_ev``, where the
quote's mid replaces the model premium (``premium_source == "market_mid"``).

These tests feed synthetic chains with the faults a new vendor feed or a new
producer can carry, and check what reaches the ranked row. Builders:
``tests/test_upcoming_fixtures.py``.

Tests marked ``xfail(strict=True)`` record defects found at ``f81f8e7`` by
2026-11-24: the rail checks a file's columns only, and the ranker
checks only ``mid > 0``, the quote's session and its days to expiry, then the
``premium > 0.05`` floor; so a quote no market can show is priced as real. On
the synthetic folder a clean quote gives an EV of about $31 a contract; prices
in cents give a $110 premium on an $81 put, an EV of about $7,500 and a
``prob_profit`` of 1.0. Each marker comes off with the
fix; ``raises=AssertionError`` keeps a crash from passing for the defect.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from engine.data_connector import OPTION_PREMIUM_COLUMNS, MarketDataConnector
from tests.test_upcoming_fixtures import (
    AS_OF,
    CALL_QUOTE,
    PUT_QUOTE,
    TICKER,
    isolate_data_root,
    option_chain,
    publish_chain,
    rank,
    write_market,
)

PUT_MID = sum(PUT_QUOTE) / 2

RAIL_SERVES_INVALID_QUOTES = (
    "2026-11-24: the rail serves a quote no market can show and the "
    "ranker prices from it (engine/data_connector.py get_option_premium_chain checks "
    "columns only; wheel_runner._resolve_real_premium checks mid>0, session, DTE). "
    "Remove this marker with the fix."
)


@pytest.fixture
def market(tmp_path, monkeypatch):
    isolate_data_root(monkeypatch, tmp_path)
    rail = tmp_path / "rail"
    rail.mkdir()
    monkeypatch.setenv("SWE_OPTION_PREMIUM_DIR", str(rail))
    m = write_market(tmp_path / "data")
    return m, rail


def _market_rows(out: pd.DataFrame) -> pd.DataFrame:
    """The rows priced from a quote. No row at all is a valid refusal too, so this
    asserts nothing: an ``AssertionError`` in the tests below can only come from
    their own check on the served premium (the clean-feed test guards the fixture)."""
    if len(out) == 0:
        return out
    return out[out["premium_source"] == "market_mid"]


def _scaled(chain: pd.DataFrame, factor: float) -> pd.DataFrame:
    chain = chain.copy()
    for col in ("bid", "ask", "mid", "close"):
        chain[col] = chain[col] * factor
    return chain


def _put_above_strike(chain: pd.DataFrame) -> pd.DataFrame:
    chain = chain.copy()
    puts = chain["right"] == "put"
    for col, k in (("bid", 1.50), ("ask", 1.60), ("mid", 1.55), ("close", 1.55)):
        chain.loc[puts, col] = chain.loc[puts, "strike"] * k
    return chain


# ---------------------------------------------------------------------------
# The reference: a clean feed reaches the row (else every refusal test is vacuous)
# ---------------------------------------------------------------------------


def test_without_a_feed_the_row_is_model_priced(market):
    m, _ = market
    out = rank(m)
    assert len(out) == 1
    assert out.iloc[0]["premium_source"] == "synthetic_bsm"


def test_a_clean_feed_is_priced_from_the_put_quote(market):
    m, rail = market
    publish_chain(rail, option_chain(m.spot))
    mm = _market_rows(rank(m))
    assert len(mm) == 1, "the synthetic chain must reach the ranker"
    assert mm.iloc[0]["premium"] == pytest.approx(PUT_MID)


# ---------------------------------------------------------------------------
# Quotes no market can show must never become the premium
# ---------------------------------------------------------------------------


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=RAIL_SERVES_INVALID_QUOTES)
@pytest.mark.parametrize(
    "fault",
    [
        pytest.param(lambda c: _scaled(c, 100.0), id="prices-in-cents"),
        pytest.param(_put_above_strike, id="put-priced-above-its-strike"),
    ],
)
def test_a_put_premium_at_or_above_its_strike_is_never_served(market, fault):
    """A put is worth less than its strike; a quote that says otherwise is a unit
    or labelling error, and pricing from it books the error as edge."""
    m, rail = market
    publish_chain(rail, fault(option_chain(m.spot)))
    mm = _market_rows(rank(m))
    assert (mm["premium"] < mm["strike"]).all(), (
        f"premium {mm['premium'].tolist()} at or above strike {mm['strike'].tolist()}"
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="2026-11-24: a cheap put quoted in cents (0.45/0.55 as 45/55) stays "
    "below its strike, so a check against the strike alone passes it; the rail serves it "
    "and the ranker books about $3,400 of EV. A bound needs the spot or the model price "
    ". Remove with the fix.",
)
def test_a_cheap_put_quoted_in_cents_is_never_served(market):
    """The cents case the strike bound cannot see: the scaled premium (50) is under
    the strike (about 81), yet it is a hundred times the market."""
    m, rail = market
    publish_chain(rail, option_chain(m.spot, put=(45.0, 55.0)))
    mm = _market_rows(rank(m))
    assert mm.empty, f"a quote in cents was priced as the market: {mm['premium'].tolist()}"


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=RAIL_SERVES_INVALID_QUOTES)
def test_the_premium_lies_within_the_quoted_bid_and_ask(market):
    """A feed's own ``mid`` (or a mark) outside its bid and ask is not the market."""
    m, rail = market
    chain = option_chain(m.spot)
    chain["mid"] = chain["ask"] * 3
    publish_chain(rail, chain)
    mm = _market_rows(rank(m))
    assert ((mm["premium"] >= PUT_QUOTE[0]) & (mm["premium"] <= PUT_QUOTE[1])).all(), (
        f"premium {mm['premium'].tolist()} outside the quoted {PUT_QUOTE}"
    )


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=RAIL_SERVES_INVALID_QUOTES)
@pytest.mark.parametrize(
    "bid,ask",
    [
        pytest.param(1.40, 1.00, id="crossed"),
        pytest.param(-0.50, 1.20, id="negative-bid"),
        pytest.param(float("nan"), 1.20, id="no-bid"),
        pytest.param(1.00, float("nan"), id="no-ask"),
    ],
)
def test_a_quote_that_is_not_a_two_sided_market_is_never_served(market, bid, ask):
    m, rail = market
    chain = option_chain(m.spot)
    puts = chain["right"] == "put"
    chain.loc[puts, "bid"] = bid
    chain.loc[puts, "ask"] = ask
    chain.loc[puts, "mid"] = 1.10  # what a careless producer would carry over
    publish_chain(rail, chain)
    mm = _market_rows(rank(m))
    assert mm.empty, f"a bid {bid} / ask {ask} quote was priced as the market mid"


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=RAIL_SERVES_INVALID_QUOTES)
def test_conflicting_duplicate_quotes_do_not_depend_on_row_order(market, tmp_path, monkeypatch):
    """D40 point 18 serves frozen and new rows through one chained reader; where
    they overlap, the same contract on the same day can arrive twice. The served
    premium must not depend on which copy the file happens to list first."""
    m, rail = market
    clean = option_chain(m.spot)
    other = _scaled(clean, 5.0)
    premiums = []
    for i, rows in enumerate(
        (pd.concat([clean, other], ignore_index=True), pd.concat([other, clean], ignore_index=True))
    ):
        r = tmp_path / f"rail_{i}"
        publish_chain(r, rows)
        monkeypatch.setenv("SWE_OPTION_PREMIUM_DIR", str(r))
        out = rank(m)
        if len(out) == 0:  # a refusal that drops the name is order-free too
            premiums.append(("no row",))
        else:
            row = out.iloc[0]
            premiums.append((row["premium_source"], round(float(row["premium"]), 6)))
    assert premiums[0] == premiums[1], f"order decides the premium: {premiums}"


def test_a_zero_bid_quote_is_priced_from_its_mid(market):
    """Pinned as decided, not as a defect. D40 point 13d's "No premium comes from a
    zero-bid quote" sits among the profit tests' fill rules, so it is read as not
    binding the live ranker, which keeps serving such quotes. Refusing one would hand
    the row the model premium, which on a wide far-out market is the higher one
    (here 0.20 served against about 0.96 from the model)."""
    m, rail = market
    publish_chain(rail, option_chain(m.spot, put=(0.0, 0.40)))
    mm = _market_rows(rank(m))
    assert len(mm) == 1
    assert mm.iloc[0]["premium"] == pytest.approx(0.20)


# ---------------------------------------------------------------------------
# Feeds the rail cannot read degrade to the model and never raise
# ---------------------------------------------------------------------------


def _tz_aware(c):
    c = c.copy()
    c["date"] = pd.to_datetime(c["date"]).dt.tz_localize("UTC")
    c["expiration"] = pd.to_datetime(c["expiration"]).dt.tz_localize("UTC")
    return c


def _expiry_at_1600(c):
    c = c.copy()
    c["expiration"] = pd.to_datetime(c["expiration"]) + pd.Timedelta(hours=16)
    return c


def _rights(mapping):
    def f(c):
        c = c.copy()
        c["right"] = c["right"].map(mapping)
        return c

    return f


def _strikes_x1000(c):
    c = c.copy()
    c["strike"] = c["strike"] * 1000
    return c


def _swap_put_call_labels(c):
    return _rights({"put": "call", "call": "put"})(c)


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param(_tz_aware, id="tz-aware-dates"),
        pytest.param(_expiry_at_1600, id="expiry-with-a-time"),
        pytest.param(_rights({"put": "P", "call": "C"}), id="rights-P-C"),
        pytest.param(_rights({"put": "PUT", "call": "CALL"}), id="rights-upper"),
        pytest.param(_strikes_x1000, id="strikes-in-thousandths"),
        pytest.param(lambda c: c.iloc[0:0], id="empty-file"),
        pytest.param(lambda c: c.drop(columns=["mid"]), id="missing-column"),
    ],
)
def test_an_unreadable_feed_falls_back_to_the_model_and_never_raises(market, fault):
    """Safe today: each shape is ignored whole and the row is model-priced. If a
    reader learns one of these shapes, the row may become market-priced, but
    only ever from the put quote. Open point for the Operator: a whole feed ignored this way shows only in ``premium_source``."""
    m, rail = market
    publish_chain(rail, fault(option_chain(m.spot)))
    out = rank(m)
    assert len(out) == 1
    row = out.iloc[0]
    if row["premium_source"] == "market_mid":
        assert row["premium"] == pytest.approx(PUT_MID)
    else:
        assert row["premium_source"] == "synthetic_bsm"


def test_swapped_put_and_call_labels_are_priced_from_the_mislabelled_rows(market):
    """Pins a limit no reader can see: a feed that labels calls as puts is served
    as given (the rail has no moneyness check). Here the mislabelled calls carry
    a higher price, so the row's premium is the call mid. Kept as a pin so a
    plausibility check, if one is added, shows up here."""
    m, rail = market
    publish_chain(rail, _swap_put_call_labels(option_chain(m.spot)))
    row = rank(m).iloc[0]
    assert row["premium_source"] == "market_mid"
    assert row["premium"] == pytest.approx(sum(CALL_QUOTE) / 2)


@pytest.mark.xfail(
    strict=True,
    raises=TypeError,
    reason="2026-11-24: _load_option_premium promises that 'all three "
    "accessors stay raise-free', but on a tz-aware date column list_option_expirations "
    "raises TypeError (the as_of comparison, and the wall-clock subtraction when as_of "
    "is None); the ranker's try/except hides it (see the fallback test above). "
    "get_option_premium_chain and get_option_premium return empty/None. Remove with the fix.",
)
@pytest.mark.parametrize("as_of", [AS_OF, None], ids=["dated", "live"])
def test_listing_expirations_does_not_raise_on_tz_aware_dates(tmp_path, monkeypatch, as_of):
    isolate_data_root(monkeypatch, tmp_path)
    rail = tmp_path / "rail"
    publish_chain(rail, _tz_aware(option_chain(100.0)))
    conn = MarketDataConnector(data_dir=str(tmp_path / "none"))
    conn._option_premium_dir = rail
    conn.list_option_expirations(TICKER, as_of=as_of)


def test_the_chain_and_quote_accessors_return_nothing_on_tz_aware_dates(tmp_path, monkeypatch):
    isolate_data_root(monkeypatch, tmp_path)
    rail = tmp_path / "rail"
    publish_chain(rail, _tz_aware(option_chain(100.0)))
    conn = MarketDataConnector(data_dir=str(tmp_path / "none"))
    conn._option_premium_dir = rail
    expiry = (pd.Timestamp(AS_OF) + pd.Timedelta(days=35)).strftime("%Y-%m-%d")
    assert conn.get_option_premium_chain(TICKER, expiry, as_of=AS_OF).empty
    assert conn.get_option_premium(TICKER, expiry, 80.0, "put", as_of=AS_OF) is None


# ---------------------------------------------------------------------------
# Properties of the accessors that hold today (hypothesis)
# ---------------------------------------------------------------------------

_EXPIRY = pd.Timestamp(AS_OF) + pd.Timedelta(days=40)
_PROP = settings(
    max_examples=40,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)


def _small_chain(snapshot_offsets, strikes=(95.0, 100.0, 105.0), labels=("put", "call")):
    rows = []
    for off in snapshot_offsets:
        snap = pd.Timestamp(AS_OF) + pd.Timedelta(days=int(off))
        for k in strikes:
            for label in labels:
                rows.append(
                    {
                        "date": snap,
                        "expiration": _EXPIRY,
                        "dte": (_EXPIRY - snap).days,
                        "strike": float(k),
                        "right": label,
                        "bid": 1.0,
                        "ask": 1.2,
                        "mid": 1.1,
                        "close": 1.1,
                        "volume": 10,
                        "open_interest": 100,
                    }
                )
    return pd.DataFrame(rows, columns=list(OPTION_PREMIUM_COLUMNS))


def _connector_on(chain: pd.DataFrame, folder: Path) -> MarketDataConnector:
    rail = folder / "rail"
    publish_chain(rail, chain)
    conn = MarketDataConnector(data_dir=str(folder / "none"))
    conn._option_premium_dir = rail  # the rail folder, read at construction otherwise
    return conn


@_PROP
@given(
    offsets=st.lists(st.integers(-30, 30), min_size=1, max_size=6, unique=True),
    staleness=st.integers(0, 14),
)
def test_the_chain_is_point_in_time_and_bounded_in_age(tmp_path, monkeypatch, offsets, staleness):
    """Never a snapshot after ``as_of``, never one older than the staleness bound,
    and always the latest one that qualifies."""
    isolate_data_root(monkeypatch, tmp_path)
    with tempfile.TemporaryDirectory() as td:
        conn = _connector_on(_small_chain(offsets), Path(td))
        chain = conn.get_option_premium_chain(
            TICKER, _EXPIRY.strftime("%Y-%m-%d"), as_of=AS_OF, max_staleness_days=staleness
        )
        qualifying = [o for o in offsets if o <= 0 and -o <= staleness]
        if not qualifying:
            assert chain.empty
        else:
            assert chain["date"].nunique() == 1
            assert chain["date"].iloc[0] == pd.Timestamp(AS_OF) + pd.Timedelta(days=max(qualifying))


@_PROP
@given(
    labels=st.lists(
        st.sampled_from(["put", "call", "P", "C", "PUT", "Call", "x"]),
        min_size=1,
        max_size=5,
        unique=True,
    ),
    strike=st.floats(80.0, 120.0, allow_nan=False),
    side=st.sampled_from(["put", "call", "p", "c"]),
)
def test_a_served_quote_is_always_on_the_requested_side(
    tmp_path, monkeypatch, labels, strike, side
):
    isolate_data_root(monkeypatch, tmp_path)
    with tempfile.TemporaryDirectory() as td:
        conn = _connector_on(_small_chain([0], labels=tuple(labels)), Path(td))
        q = conn.get_option_premium(TICKER, _EXPIRY.strftime("%Y-%m-%d"), strike, side, as_of=AS_OF)
        want = {"p": "put", "c": "call"}.get(side, side)
        assert q is None or q["right"] == want


@_PROP
@given(
    strike=st.floats(50.0, 150.0, allow_nan=False),
    tol=st.floats(0.0, 20.0, allow_nan=False),
)
def test_a_served_quote_is_within_the_strike_tolerance(tmp_path, monkeypatch, strike, tol):
    isolate_data_root(monkeypatch, tmp_path)
    with tempfile.TemporaryDirectory() as td:
        conn = _connector_on(_small_chain([0]), Path(td))
        q = conn.get_option_premium(
            TICKER, _EXPIRY.strftime("%Y-%m-%d"), strike, "put", as_of=AS_OF, strike_tol=tol
        )
        if q is not None:
            assert abs(q["strike"] - strike) <= tol + 1e-9
        else:
            nearest = min(abs(k - strike) for k in (95.0, 100.0, 105.0))
            assert nearest > tol or math.isclose(nearest, tol)


def test_the_property_fixture_is_not_empty(tmp_path, monkeypatch):
    """Guards the three properties against a builder that serves nothing."""
    isolate_data_root(monkeypatch, tmp_path)
    conn = _connector_on(_small_chain([0]), tmp_path)
    q = conn.get_option_premium(TICKER, _EXPIRY.strftime("%Y-%m-%d"), 100.0, "put", as_of=AS_OF)
    assert q is not None and q["strike"] == 100.0 and q["right"] == "put"
    assert np.isclose(q["mid"], 1.1)
