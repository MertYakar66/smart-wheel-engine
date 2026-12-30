---
id: cleanup-2-honest-tests
title: "Clean-up package 2: tests that can fail"
kind: verification
status: merged
terminal: desktop
pr: 634
decisions: [D29]
date: 2026-12-23
headline: 20 test files repaired where a check could never fail or passed on nothing, and one that broke on Windows; the tests of data-feed shapes and five more repaired files come later, on their own
surface: [tests/, docs/deadlines.md]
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
  three impossible prices; the heavy-tail penalty halves a positive EV, on a sample whose tail does count as heavy.
- **Tests that need data say so** (`requires_data`), so without data they skip with a reason and do not pass on
  nothing.
- **Windows.** The working-structure fixtures are read and written as UTF-8.
- **After Codex's first check.** Three of these checks still accepted a wrong result: a rate divided by 100 twice, a 5%
  bonus that was never added, and one bound in place of two. Each now names the exact result. Three neighbours with
  the same weakness (the volatility loader, the 1.30 and the 0.70 multiplier) are repaired too.
- **Another sample in two files.** The heavy-tail test and two compression tests use other made-up prices than on
  `main`: with the old ones the check was never reached.

## Evidence

- Each wrong result Codex's first check described was put into the engine in memory: the old check passed and the new
  one fails.
- The fast lane before and after, in separate copies of the repository, is in the pull request.

## Unresolved / handoff

- **Five files of feed-shape tests are set aside, not dropped.** They feed the engine made-up files in the shapes a new
  data feed could send, and state 30 times what it does not do yet. Codex named a new fault in them at each check, so
  they get a review of their own. They are on the desktop branch `claude/feed-shape-tests`, and at `36f5550` in #634,
  and come as their own pull request before any new data feed is connected (`docs/deadlines.md`).
  The two findings that matter most:
  - some formats of an earnings date (a number such as 20260115, a time with a zone) switch the earnings lockout off;
  - option quotes no market can show (prices in cents, a bid above the ask, one side missing) are accepted and priced.
    This one could also touch the quotes held today: nobody has counted yet whether they hold such rows.
- **Five repaired files are set aside too,** and are here as they are on `main`. A second Codex reviewer found faults
  in four of them, and one in the made-up market the fifth needs (#630, messages 7 and 8). The repaired versions are on the
  same desktop branch and at `c5e1e04` in #634:
  - `tests/test_theta_connector_v3.py`: a call's volatility in place of the put's, or swapped wings, would pass;
  - `tests/test_external_data_edgar.py`: a limiter that notes the time before it sleeps would pass;
  - `tests/test_risk_manager.py`: the expected failure accepts any failed assertion, not only the one it names;
  - `tests/test_wheel_tracker_suggest_call_rolls.py`: it asks on another day, and so leaves out the old day's case, in
    which no roll beats holding;
  - `tests/test_consume_ranker_row_anchor.py`, with `tests/test_upcoming_fixtures.py`: a comment there named the wrong
    spot when a caller brings its own prices. Until they return, the EV-floor check passes on nothing where there is
    no data.
- **A defect of the engine that no test names yet:** `optimize_position_weights` can return a weight above
  `max_weight` (0.507 for a maximum of 0.5). Its test, in the third file, accepts any weight up to 1.
- The tests marked `requires_data` were not run here: this package was tested with an empty data folder.
- Two launch-blocker tests have the same weakness, and their change needs the Operator's own sign-off, so it is not
  in this package. `test_kelly_size_exceeded_shape_via_direct_log_check` (`tests/test_ev_authority_log_schema.py`)
  checks a log entry the test itself wrote, not one of the tracker's.
  `test_empty_ranker_output_returns_empty_outcomes` (`tests/test_ranker_tracker_wire.py`) passes without data for a
  reason of its own: the ranker is then empty whatever the filter does.
