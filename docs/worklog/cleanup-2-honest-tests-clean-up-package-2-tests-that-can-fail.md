---
id: cleanup-2-honest-tests
title: "Clean-up package 2: tests that can fail, and a list of the feed shapes the engine reads wrongly"
kind: verification
status: in-flight
terminal: desktop
decisions: [D29, D40]
date: 2026-12-23
headline: 25 test files repaired where a check could never fail or passed on nothing, and one that broke on Windows; 73 new data-feed checks, 30 of them strict expected failures that name defects and rules not yet built
surface: [tests/, TESTING.md, FILE_MANIFEST.md]
---

The second of five clean-up packages. Only tests and their registry rows change. No engine, data or script file
is touched.

## Goal

A green test run must mean something. Some tests could not fail: they checked a result only `if` there was one,
swallowed an error, or asserted something that is always true. Others passed on an empty table when no data was
there. One file broke on Windows because it wrote its fixtures in the PC's own text encoding.

## How we fixed it

- **Checks that now run.** Conditions around assertions became assertions about the condition itself: no
  recommended roll, no rate column, no score or no phase now fails the test.
- **Real behaviour in place of "does not crash".** Examples: the implied-volatility solver returns `None` for
  three impossible prices; the EDGAR client waits for the rest of its interval; the heavy-tail penalty halves a
  positive EV, on a sample whose tail does count as heavy.
- **Tests that need data say so** (`requires_data`), so without data they skip with a reason and do not pass on
  nothing.
- **Windows.** The working-structure fixtures are read and written as UTF-8.
- **One defect found and marked.** `optimize_position_weights` can return a weight above `max_weight`
  (0.507 for a maximum of 0.5). The test now states the promise and is `xfail(strict)`, for that
  failure only.
- **Six new files, `tests/test_upcoming_*.py`.** They feed the read path made-up files in the shapes a new data
  feed could send. 43 checks pass. 30 are `xfail(strict)`: 25 name a shape the engine handles wrongly today; 4 name
  rules D40 point 12 agreed but nobody built, where the engine sees the gap and falls back or says nothing; 1 names a
  proposed warning.
- **After Codex's check.** Five repaired checks still accepted a wrong result: a rate divided by 100 twice, a 5%
  bonus that was never added, a wait 59 seconds too short, one bound in place of two, and candidates lost before the
  EV floor. Each now names the exact result. Three neighbours with the same weakness (the volatility loader, the 1.30
  and the 0.70 multiplier) are repaired too. The EV-floor check runs on a made-up market, so it needs no data. An
  expected refusal counts only by its exact gate name (`stale_iv`, `risk_free_rate`) or by the engine's own drop for a
  missing implied volatility. A list of words can always be met by another sentence. Refused by anything else is a
  plain failure, not an expected one; a control test holds that. The two gate names are proposals: no such gate
  exists yet. R11's note on a missing index counts only by its exact start, `R11: no volatility index`, a proposal too.

## Evidence

- `python -m pytest tests/test_upcoming_*.py -q`: 43 passed, 30 xfailed.
- Each wrong result Codex described was put into the engine in memory: the old check passed and the new one fails.
- The fast lane before and after, in separate copies of the repository, is in the pull request.

## Unresolved / handoff

- **The 30 markers are open work, not noise.** The two that matter most before new data arrives: some
  earnings-date formats disarm the earnings lockout, and the option-premium rail serves quotes no market can
  show. Remove a marker only with its fix.
- The tests marked `requires_data` were not run here: this package was tested with an empty data folder.
- Two launch-blocker tests have the same weakness, and their change needs the Operator's own sign-off, so it is not
  in this package. `test_kelly_size_exceeded_shape_via_direct_log_check` (`tests/test_ev_authority_log_schema.py`)
  checks a log entry the test itself wrote, not one of the tracker's.
  `test_empty_ranker_output_returns_empty_outcomes` (`tests/test_ranker_tracker_wire.py`) passes without data for a
  reason of its own: the ranker is then empty whatever the filter does.
