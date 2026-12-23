---
id: cleanup-1-safety
title: "Clean-up package 1: the manifest guard and three setup pages"
kind: fix
status: in-flight
terminal: desktop
decisions: [D29, D31, D40]
date: 2026-12-23
headline: the data manifest covers only named folders and refuses account and credential names in them; the readiness page says the engine is not cleared for real trades; the laptop page no longer sends a reader to data that is not in git
surface: [scripts/data_manifest.py, scripts/session_open.py, docs/DATA_POLICY.md, docs/PRODUCTION_READINESS.md, docs/LAPTOP_SETUP.md]
---

The first of five clean-up packages. It adds one safety check and corrects pages that a person could act on
and be harmed by. No calculation, data read or model changes.

## Goal

D40 point 19 allows a weekly `build` of `data/DATA_MANIFEST.json` only once the walker skips every folder that
holds account files and every credential-named file, with a test that proves it. The manifest is public, so a
listed name is a leak even without the bytes. The pages `docs/PRODUCTION_READINESS.md`,
`docs/LAPTOP_SETUP.md` and `docs/DATA_POLICY.md` still said things that stopped being true.

## How we fixed it

- **The guard** (`scripts/data_manifest.py`) has two locks. First a list, `LISTED`: `build` and `check --extra`
  look only into the folders of today's rows, and a new store is added by name. Then the names: inside those
  folders a path is refused when any part of it has an account word, an account id, a credential word or a key
  suffix. Capitals, digits and separators split words, and a copy, a backup or a packed file is judged by its
  original's name. Links and junctions are never followed.
- **What it says and refuses.** `build` counts what it left out by reason, never by name. It refuses to write a
  manifest that names a private path as a row, as a row's `git_path` or in the frontier, and every command refuses
  to use one. No command takes a root inside the account folder or the private folder.
- **The hint** in `scripts/session_open.py` no longer tells a reader to run `build`.
- **The pages.** `docs/PRODUCTION_READINESS.md` opens with "Not cleared for real trades: #625 is open" and a note
  on what the validation phase contradicts. `docs/LAPTOP_SETUP.md` no longer says the Bloomberg files are in git,
  that Theta can be pulled again, or that broker credentials are needed. `docs/DATA_POLICY.md` and
  `docs/BLOOMBERG_TERMINAL_NEXT_SESSION.md` say that `build` waits for the Operator's word, and the policy's
  refresh table no longer reads as a routine: two of its sources are gone.

## Evidence

- `python -m pytest tests/test_data_manifest_guard.py tests/test_data_manifest.py tests/test_session_open.py -q`:
  277 passed. The guard's tests use made-up folders only.
- The committed manifest's 144 paths, with their `git_path` and the frontier, pass both locks (a test holds it).

## Unresolved / handoff

- Inside a listed folder the guard goes by names. A private file with an ordinary name is not caught there, nor is
  a hard link to one. A data file whose name only looks private is left out and counted. The per-ticker files of
  the tickers KEY and KEYS are let through by name.
- Words that market data also uses stay public on purpose: "holding", "transactions", "margin", "session",
  "statement", "trades", "orders" and a bare "1099".
- The guard gives no permission to run `build`. D40's work adds its new stores to the list.
- `scripts/check_working_structure.py` still prints the old hint. It is a check that GitHub runs, so its change
  needs the Operator's own yes.
