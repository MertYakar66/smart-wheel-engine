---
id: cleanup-1-safety
title: "Clean-up package 1: the manifest guard and three setup pages"
kind: fix
status: merged
terminal: desktop
pr: 628
decisions: [D29, D31, D40]
date: 2026-12-23
headline: the data manifest covers only named folders and refuses the account and credential names it knows in them; the readiness page says the engine is not cleared for real trades; the laptop page no longer sends a reader to data that is not in git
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
  look only into the folders of today's rows (of the feature shards, the AAPL sample), and a new store is added
  by name. Then the names: inside those
  folders a path is refused when any part of it has an account word, an account id, a credential word or a key
  suffix in a usual form. Capitals and separators split words, and a copy, a backup or a packed file with a usual
  ending is judged by its original's name. Digits split words too, but not for the key words, "env" and the names of
  two words. When they look for files, `build` and `check --extra` follow no link and no junction below the root;
  `check`, `census` and `materialize` do, for the rows the manifest has.
- **What it says and refuses.** `build` counts what it left out by reason, never by name. It refuses to write a
  manifest that names a private path as a row, as a row's `git_path` or `git_source`, as a name or a `path` in the
  frontier or as the name of a git source, and every command refuses to use one. No command takes a root inside an
  account folder it knows by name.
- **The values too.** The same refusal holds for an account id as a value under `drive` or in a field of the
  frontier, for a frontier date that is not exactly YYYY-MM-DD and a real date, and for a git source that is not 40
  characters 0-9 and a-f. The message says which kind and how many, never the value. The account-id check is not
  used on commit ids: it takes 5.6 % of this repository's own 1,607 for account ids.
- **No row is lost in silence.** When files of rows in the list it writes over are behind a link, left out or not
  in the root, `build` says how many, names the first 20 and writes nothing. `--drop-absent` drops the rows whose
  file is gone, on purpose, and their dates in the frontier, but none when another row would be lost too. Before
  this package, `build` dropped an absent file's row without a word. With a new `--out` there is no old list, and `build` starts from nothing.
- **A damaged manifest is never written over.** When the manifest is there but does not open, is not valid JSON, has a
  name twice in one object, has another schema, its `files` is not a list of rows with a path or lists a file
  twice, or its frontier, git sources or `drive` is not an object (an empty value, 0, false or null counts as absent), `build` stops,
  leaves it byte for byte as it was, and says to restore it. Before, `build` took it for "none yet", and its
  rows, sources and dates were lost. The new list is also made whole before the old one is opened for writing.
- **The hint** in `scripts/session_open.py` no longer tells a reader to run `build`.
- **The pages.** `docs/PRODUCTION_READINESS.md` opens with "Not cleared for real trades: #625 is open" and a note
  on what the validation phase contradicts. `docs/LAPTOP_SETUP.md` no longer says the Bloomberg files are in git,
  that Theta can be pulled again, or that broker credentials are needed. `docs/DATA_POLICY.md` and
  `docs/BLOOMBERG_TERMINAL_NEXT_SESSION.md` say that `build` waits for the Operator's word, and the policy's
  refresh table no longer reads as a routine: two of its sources are gone.

## Evidence

- `python -m pytest tests/test_data_manifest_guard.py tests/test_data_manifest.py tests/test_session_open.py -q`:
  1018 passed. The guard's tests use made-up folders only.
- Two faults that Codex named on #630 are repaired: a file dropped on purpose left its date behind, and a file listed
  twice lost a row in a rebuild. Their tests failed before the repair. One older test expected the date to stay;
  it now expects it to go.
- The committed manifest's 144 paths, with their `git_path` and the frontier, pass both locks, and its values pass
  their checks (a test holds it).
- Before those two repairs, the guard was broken on purpose in 301 ways, one at a time, and the first two test files were run each time: 292
  made a test fail. The other 9 change nothing, because another rule covers the same names or dates; the broken and
  the whole guard gave the same answers on 278,698 made-up names and 81,475 made-up dates.

## Unresolved / handoff

- Inside a listed folder the guard goes by the usual private names, not by every one. A private file it does not
  know ("bankholdings.csv", "stuff.csv") becomes a row, and so does a hard link to a private file under an ordinary
  name. A person reads the new rows before a manifest is committed. A data file whose name only looks private is
  left out and counted. Price files of four tickers are the exception, by their exact names: those of KEY and KEYS
  pass in every listed folder, those of IBKR and FLEX only in `data_raw/ohlcv` and `data_raw/yfinance/options`.
- Some private-looking names pass as ordinary data: "key2.txt", "my.keys2.txt", "api_key2.txt",
  "theta_key_2026.txt", "realized_pl2026.csv", "positionsreport.csv" and "server.pem_old". So does an account id in
  an unusual spelling, for example with a colon after its letter. Whether to refuse these too is a choice to make
  before the first real `build`.
- A `drive` value nested about a thousand levels deep ends in a traceback in place of one line. It shows no value
  and writes nothing.
- Smaller points stay open. A file renamed only in capitals stops `build` on Windows. A dated IBKR file name
  passes in both per-ticker stores, though only one of them uses dates. Names such as "key_ratios.txt" and
  "env_notes.txt" are left out and counted, though they are not private. `materialize` writes a
  missing file behind a linked folder too. `build` accepts `--manifest` and does not use it.
- `scripts/session_open.py` reads the manifest's frontier without these checks.
- Words that market data also uses stay public on purpose: "holding", "transactions", "margin", "session",
  "statement", "trades", "orders" and a bare "1099".
- The guard gives no permission to run `build`. D40's work adds its new stores to the list.
- `scripts/check_working_structure.py` still prints the old hint. It is a check that GitHub runs, so its change
  needs the Operator's own yes.
