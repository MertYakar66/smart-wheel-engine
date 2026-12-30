---
id: remove-unused-files-2026-12-30
title: Remove 169 unused files, engine unchanged
kind: docs
status: merged
terminal: desktop
pr: 631
decisions: []
date: 2026-12-30
headline: 169 finished or replaced files leave the current version; 13 of the 182 listed stay because something still leans on them
surface: [docs/, scripts/, staging/, archive/, dashboard/src/components/ui/, FILE_MANIFEST.md, MODULE_INDEX.md]
---

## Goal
Make the current files easier to find by removing the ones nothing uses, without changing what the engine does.
The starting point was a list of 182 files that a text search had marked as unused.

## What we tried
- Search every listed file by name, by folder and by import in the code, tests, CI and live documents.
- Open each file briefly, and read the passages of the live plans that name one.
- Compare each replaced puller with the script said to replace it.

## What worked
- Removing in two steps (documents, then scripts and the rest), each with its `FILE_MANIFEST.md` rows, so that each
  commit passes the manifest check.
- One section in `archive/README.md` that says how to read a removed file. Dated reports keep their old links: they are
  records, and that section answers them all.

## What didn't
A search for file names is not enough. Thirteen listed files stay:
- `docs/CODEBASE_AUDIT_2026-07-15.md` and its proposals: most of its findings have no recorded outcome.
- `staging/integrate_phase1b.py`: `DECISIONS.md` names it.
- `campaign_2026-05-31/`: `i1`, `i6` and `i9`, which `docs/REBASELINE_D19_D21_RECAL_SCOPE.md` runs again; the two
  modules they need, and their `.gitignore`; `i11` and its output, the evidence of rule R11 (D23).
- `docs/PAPER_TRADING_PANEL_HANDOFF.md`: the screen it describes is not built.
- `staging/iv_surface/pull_iv_surface.py`: it made the file `data/broad_pull_loaders.py` reads.
  `scripts/pull_iv_surface.py` has the same name and another layout (`360d` for `365d`, filled gaps).

## How we fixed it
See `CHANGELOG.md`, 2026-12-30. `docs/PHASE2_SKEW_EXECUTION_SPEC.md` now says that Phase 1's fix #378 landed, in place of
its link to the finished Phase 1 plan.

## Evidence
- `python scripts/check_manifest_coverage.py`, `gen_worklog_index.py --check`, `check_working_structure.py`,
  `check_doc_currency.py`: green after each step.
- `python -m pytest tests/ -m "not backtest_regression" -q --collect-only`: 3,907 tests before and after.
- `tsc` on the dashboard before and after: no errors, same output.
- The full test run on the final commit is compared test by test with `main` at `73cacac`; its result is in the pull
  request.

## Unresolved / handoff
- `backtests/capacity_curve.py` still names the removed `r10_strict_driver.py` in a comment, as a style example.
