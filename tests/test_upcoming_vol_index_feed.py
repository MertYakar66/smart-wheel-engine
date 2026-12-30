"""Upcoming volatility-index feeds and reviewer R11 (synthetic data only).

DECISIONS.md D40 point 2 refreshes the volatility indexes, and point 8 keeps the
VIX family as R11's input. R11 (``engine/candidate_dossier.py``,
``EnginePhaseReviewer.review``) downgrades a high-confidence candidate to review
when the market-wide VIX level is above 25; with no level attached it does
nothing, by design (``tests/test_r11_elevated_vol.py::test_r11_noop_when_vix_absent``
pins the verdict). D40 point 12 lists, among what lands before the first live
rank on new data: "R11's new wording: it says so when the volatility index it
reads is stale or not stored, rather than skip in silence."

``xfail(strict=True)`` marks what R11 does not yet do at ``f81f8e7``
(2026-11-24); each marker comes off with its change. Both tests hand a level to
the reviewer directly; no feed is read here. The first is the agreed rule, for
both forms a missing index takes: NaN, which ``get_vix_regime`` returns when the
file is not there, and None, when there is no connector. The second is a
proposed warning that nobody has agreed yet. The stale case needs the
index's date on the dossier, which it does not carry today, so it is not tested
here. Each test asserts only R11's note, never a verdict the change might choose.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from engine.candidate_dossier import CandidateDossier, EnginePhaseReviewer
from engine.chart_context import ChartContext

REVIEWER = EnginePhaseReviewer()

# The start of the note the agreed rule must write. No such note exists yet: whoever builds
# the rule uses these words or changes them here.
NO_INDEX_NOTE = "R11: no volatility index"


def _dossier(vix_level, prob_profit=0.95):
    """A proceed-state, top-bin candidate (as in tests/test_r11_elevated_vol.py)."""
    return CandidateDossier(
        ticker="ZZVIX",
        ev_row={
            "ticker": "ZZVIX",
            "strike": 100.0,
            "premium": 2.0,
            "ev_dollars": 50.0,
            "iv": 0.25,
            "dte": 30,
            "spot": 100.0,
            "prob_profit": prob_profit,
            "cvar_5": -5000.0,
        },
        chart_context=ChartContext(
            ticker="ZZVIX",
            timeframe="1D",
            captured_at=datetime(2026, 4, 25, 12, 0, 0),
            screenshot_path=Path("synthetic.png"),
            visible_price=100.0,
            visible_indicators={},
            source="test",
        ),
        vix_level=vix_level,
    )


def test_r11_fires_on_an_elevated_index_in_points():
    """The reference: the index in points (30) above 25 triggers R11's note."""
    verdict, _reason, notes = REVIEWER.review(_dossier(30.0))
    assert verdict == "review"
    assert any(n.startswith("R11") for n in notes)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="D40 point 12 (agreed, not yet built): R11 'says so when the volatility index "
    "it reads is ... not stored, rather than skip in silence'. Today a dossier without "
    "a VIX level gets no R11 note. Remove when it lands.",
)
@pytest.mark.parametrize("level", [None, float("nan")], ids=["none", "nan"])
def test_r11_says_so_when_no_index_is_stored(level):
    _verdict, _reason, notes = REVIEWER.review(_dossier(level))
    r11 = [n for n in notes if n.startswith("R11")]
    assert r11, f"R11 skipped in silence: {notes}"
    if not all(n.startswith(NO_INDEX_NOTE) for n in r11):
        # a plain failure, not the expected one: R11 speaks, but about something else
        pytest.fail(f"R11 does not say that the index is missing: {r11}")


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Proposed 2026-11-24, not agreed: a plausibility warning. A level below any the "
    "index has printed (about 9), such as 0.30 for 30, is a unit error R11 could name; "
    "today it counts as a calm market and R11 says nothing. Remove when it lands, or drop "
    "the test if the warning is refused.",
)
def test_r11_names_an_index_level_no_market_has_printed():
    _verdict, _reason, notes = REVIEWER.review(_dossier(0.30))
    assert any("R11" in n for n in notes), f"R11 read 0.30 as a calm market: {notes}"
