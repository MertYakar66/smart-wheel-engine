---
id: cleanup-3-unused-code
title: "Clean-up package 3: code nothing calls"
kind: refactor
status: in-flight
terminal: desktop
decisions: [D10, D29]
date: 2026-12-23
headline: 72 functions and classes with no surviving caller removed from data/ (55) and engine/ (17), and four package files stop re-exporting; no calculation, data read or model changes
surface: [data/, engine/features/, engine/external_data/, engine/performance_metrics.py, engine/data_connector.py, engine/risk_manager.py, utils/]
---

The third of five clean-up packages. It removes code inside files. Files that nothing uses are not deleted here:
that needs the Operator's own yes and is prepared as separate patches.

## Goal

Less to read and less to keep true. An unused function still has to be understood, and it can mislead: a method
such as `check_freshness` suggests a check that never runs.

## How we fixed it

- **Functions and classes with no surviving caller, 72 in all: 55 in `data/`, 17 in `engine/`.** Two of them
  (`get_all_options`, `get_all_spot_prices`) were called by a third, `build_trade_universe`; all three go. `data/`: the 27 `load_<name>` wrappers (`load(name)` does
  the same), six accessors, seven pipeline methods, four feature-store methods, five quality functions, six
  schema classes. `engine/`: thirteen feature methods, three report functions and one connector helper.
- **Package files that re-exported names nobody imported from them:** `data`, `utils`, `engine.features` and
  `engine.external_data`. Import from the module itself. The ranker's chain-quality gate imports
  `data.quality`; it no longer loads the whole data package with it.
- **Three parameters no function read:** `opportunity_zone`, `strike_pct` and `proposed_trade`. No caller passed
  them, apart from two inside the same file. A parameter that is accepted and ignored is a trap.
- **Two tests:** one only checked that the removed wrappers existed; the other had the same body as its
  neighbour.

## Evidence

- Each removed name was searched for on the day in code, tests, scripts, workflows, notebooks and documents. What
  is left are mentions in the archive, in old worklog records and in `docs/TESTED_SURFACE_MAP.md`, a generated
  page.
- Every module of `engine`, `data`, `utils` and `config` imports: 77 of 77.
- The pull request gives the results of the fast lane before and after, and says that the ranked table of a made-up
  universe is identical. The table itself is not there.

## Unresolved / handoff

- **Three safety checks exist that nothing in the engine calls. Whether they should be called is the Operator's
  question.** `check_freshness`, removed here, was the only check in `data/quality.py` of a data date against the
  clock. `check_stale_quotes` in the same file stays; one test calls it. `RiskManager.check_limits`
  (`engine/risk_manager.py`) stays; its tests and one smoke script call it, and its removed parameter
  `proposed_trade` suggested a check before a trade that the body never made.
- Loaded or written, but never read since this package: `_macro_df` and `_vix_term_df` in
  `data/consolidated_loader.py`, and the lineage file `FeatureStore.save_lineage` writes. They were left, because
  taking them out changes what is read from or written to disk.
- A private script outside this repository that imports one of these names would break. None was searched.
- The three core files (`ev_engine`, `wheel_runner`, `candidate_dossier`) were left alone.
