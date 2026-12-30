# Changelog

A human-readable summary of meaningful changes to Smart Wheel Engine,
grouped by month and theme. For per-commit detail, run
`git log --oneline` or `git log --grep "<keyword>"`.

This file is the public-history companion to:
- `PROJECT_STATE.md` — current state of the world
- `DECISIONS.md` — the *why* behind structural choices
- `ROADMAP.md` — what is intentionally next

Format: `Added` / `Changed` / `Fixed` / `Deprecated` / `Docs` /
`Infra`. Each entry carries the commit SHA where the change shipped.

---

## 2026-12-30 — stored option prices on another scale are refused (desktop)

**Fixed** — `engine/wheel_runner.py`, `engine/data_connector.py`: before a ranking uses a stored option price, the engine
compares the stock price that day's options show with its own. More than 3% apart: the stored price is refused, the
calculated one is used, and the result says so (`premium_source`, `premium_check`, `quote_refusals`), for puts, covered
calls and strangles. Option prices in a wrong unit, a factor of 3 or
more, are refused too. The old quotes of NVDA and CSX are rescaled for their splits of 2021. On seven past days a price
on a wrong scale held 60 of the 70 best covered-call places and 26 of the 70 best strangle places; now none. The check
does not judge a single quote, and the calculated price has its own error (work record `quote-scale`). `docs/TRADER_500K_RELIABILITY_2026-07.md` names the two
saved runs not to rely on. Tests: `tests/test_option_quote_scale.py`.

## 2026-12-30 — the close after #636 (desktop)

**Docs** — `PROJECT_STATE.md`: `main` at `d0b3e3a`; #636's removal recorded under Done with its checks. The worklog fragment
for #636 is marked merged.

## 2026-12-30 — the close after #634 (desktop)

**Docs** — `PROJECT_STATE.md`: `main` at `c46980f`; #634's tests recorded under Done with their checks; #623's record of
the dashboard's install comes in. `docs/deadlines.md`: the dashboard's row is closed; three open points are named: the
14 stocks whose stored option prices do not fit the stock price, three short price histories, and Berkshire's option
prices, which the engine never finds. The worklog fragments for #634 and #623 are marked merged.

## 2026-12-30 — the close after #628 (desktop)

**Docs** — `PROJECT_STATE.md`: `main` at `6714aee`; #628's guard recorded under Done with its checks and what is open
before any `build`. `docs/deadlines.md`: a conditional row for that decision. The worklog fragment for #628 is
marked merged.

## 2026-12-30 — the close after #631 (desktop)

**Docs** — `PROJECT_STATE.md`: `main` at `8459829`; #631's removal recorded under Done with its checks; #628's two
open faults and the four waiting packages under Next action. The worklog fragment for #631 is marked merged.

## 2026-12-30 — 169 unused files removed (desktop)

**Removed** — 118 finished documents and test outputs under `docs/`, 14 old `scripts/`, 12 one-time or replaced
`staging/` files, 4 dashboard parts no screen used, and 21 `archive/` files no current file named. No program,
test, CI step or live plan uses them. No Python file that stays was changed: `engine/`, `data/` and `tests/` are as they
were. `archive/README.md` lists the groups and says how to read a removed file from git.

## 2026-12-23 — clean-up package 3: code nothing calls (desktop)

**Removed** — 72 functions and classes in `data/` and `engine/` that no code left there calls (outside the three core files);
three parameters no function read (`opportunity_zone`, `strike_pct`, `proposed_trade`); two tests that
checked nothing else.

**Changed** — `data`, `utils`, `engine.features` and `engine.external_data` re-export nothing: import from the
module itself. No calculation, data read or model changes.

## 2026-12-23 — clean-up package 2: honest tests (desktop)

**Fixed** — 20 test files where a check could never fail or passed on an empty table, and one that broke on
Windows. Five more repaired files, and new tests of the shapes a data feed could send, are set aside for a review of
their own (`docs/deadlines.md`).

## 2026-12-23 — clean-up package 1: safety (desktop)

**Added** — `scripts/data_manifest.py`: a guard for the data manifest (D40 point 19). `build` looks only into the
folders of a named list and refuses the account and credential names it knows inside them, and every command
refuses a manifest that names such a path in its rows, frontier or git sources, holds an account id among its Drive
or frontier values, or has a frontier date that is not a real one or a git source that is not a 40-character commit
id. A rebuild refuses to lose a row
(`--drop-absent` is the way to drop one on purpose, and its date with it) and to write over a manifest it cannot
read or that lists a file twice. Its tests are
`tests/test_data_manifest_guard.py`. It does not authorize a `build`.

**Fixed** — `docs/PRODUCTION_READINESS.md` opens with "Not cleared for real trades: #625 is open" and names what
the validation phase contradicts. `docs/LAPTOP_SETUP.md`, `docs/DATA_POLICY.md`,
`docs/BLOOMBERG_TERMINAL_NEXT_SESSION.md` and the hint in `scripts/session_open.py` no longer send a reader to
data that is not in git, to a lapsed subscription, or to a routine manifest `build`.

## 2026-12-04 — `next` 16.4.6 installed where the dashboard runs (desktop)

**Infra** — the repository's main clone on the Operator's desktop, the checkout the dashboard runs from, is
fast-forwarded to `main` (`73cacac`), and its dashboard packages are installed again from the lock file with
`npm ci --ignore-scripts` (#620, after #621). `next` is 16.4.6 there. The `better-sqlite3` binary was carried
over and loads; the type check, the lint and the build pass. No tracked file changed, no install script ran,
and the dashboard was not started. The record is
`docs/worklog/dashboard-install-the-desktop-install-of-next-16-4-6.md`.

## 2026-12-04 — the close after #621 (desktop)

**Docs** — `PROJECT_STATE.md`: `main` at `9a2bfd7`; #620's upgrade recorded under Done, with its checks, what
they do not show, and a wrong line in the pen's prompt; the plan's approval under Authorized; six proposed
follow-ups. `docs/deadlines.md`: a conditional row, the dashboard's packages are installed again before it
next runs. The worklog fragment for #621 is marked merged.

## 2026-12-03 — the dashboard's `next` moves from 16.1.6 to 16.4.6 (desktop)

**Changed** — `dashboard/package.json`: `next` 16.1.6 → 16.4.6, for security (#620). No other version in the
file changes; `eslint-config-next` stays 16.1.6, and `react` and `react-dom` stay 19.2.3.
`dashboard/package-lock.json` is made again from it with `npm install --package-lock-only --ignore-scripts`:
41 packages change (`sharp` 0.34.5 → 0.35.6 among them), 8 are added and 2 removed. On the desktop,
`npm ci --ignore-scripts`, the type check, the lint and the build pass on the unchanged tip and with the
change. CI has no npm step, so those four ran on the desktop only. The dashboard was not started.

## 2026-11-17 — the update on #606, and plans 4 and 5 (desktop)

**Docs** — `PROJECT_STATE.md`: the update on #606 recorded under Done (comment 6954708713, posted on the
Operator's yes to its trimmed text, and read back); plans 4 and 5, for BLS and for the cookie values in the
run's record, recorded under Proposed as shown and not approved, with the Operator's four points for the BLS
plan. `docs/deadlines.md`: a conditional row, both plans come again before the next weekly dated copy.

## 2026-11-17 — the close after #616 (desktop)

**Docs** — `PROJECT_STATE.md`: `main` at `9bb6538`; the first weekly dated copy recorded under Done, with its
check; what is open with the Operator (BLS's two files, the text for #606); five proposed follow-ups.
`docs/deadlines.md`: the Drive sign-in row records the read of 2026-11-17, and the data-dates row the first
copy. The worklog fragment for #616 is marked merged.

## 2026-11-17 — the first weekly dated copy (desktop)

**Docs** — `docs/worklog/dated-copy-2026-11-17-the-first-weekly-dated-copy-2026-11-17.md`, the record of
the first weekly dated copy (D29, amended 2026-11-17), copy date 2026-11-17, list `schedules`. Six of the
eight release-schedule files are saved under the data root in `data_raw/macro_schedule/date=2026-11-17/`
and copied to `swe-data/`, the same both ways by checksum; the fragment gives each file's name, size and
sha256. BLS refused both of its addresses (HTTP 403), so there is no BLS copy for this date. The manifest's
144 files kept their sizes and `data_raw/sp500_constituents_current.csv` kept its sha256. No re-hash and no
`build` ran. The script's test file passed on Windows for the first time: 155 passed (#616, `9bb6538`).

## 2026-11-17 — the close after #613 and #614 (desktop)

**Docs** — `PROJECT_STATE.md`: `main` at `8037636`; the copy script (#613) and D40 (#614) recorded under Done,
with the checks made; what comes next under plan 1 and plan 3; the follow-ups #613's checks proposed. The
worklog fragment for #613 is marked merged. The two entries below gain their pull request and commit.

## 2026-11-17 — D40: the data track reopens (desktop)

**Docs** — `DECISIONS.md`: D40 written on the Operator's word-for-word yes and their `CLAUDE.md` §6 yes. It
ends the park of D29 ruling 8 with no source named, makes the data list Track A's sourcing document, sets the
order of work, and records the tests set in advance, before any profit test runs. One pointer line each
under D2, D29, D31 and D39. `ROADMAP.md`: Track A's status and the order of work; slots for whole-book
measuring, the join, the filter numbers, the freeze, the company measures and the later families; two
out-of-scope lines marked with the consent D40 records. `PROJECT_STATE.md`: the direction, the next action
and what the Operator authorized. D40 itself buys nothing, pulls nothing and builds nothing, and no other
rule-book line changes (#614, `8037636`).

## 2026-11-17 — the weekly dated copies: the script, its tests and its page (remote sandbox)

**Added** — `scripts/copy_dated_sources.py`, the script that takes the weekly dated copy D29's amendment of
2026-11-17 allows, with `tests/test_copy_dated_sources.py` and the pen's page `docs/DATED_COPIES.md`. It
saves, as served, the eight release-schedule files and, once released, the S&P 500 members page with
`members.csv` built from it, each under its copy date in the data root. It has no default list, refuses
without `SWE_DATA_ROOT` (exit 3) or on a date that is not today's in UTC (exit 5), never writes over a file,
follows a redirect only over https to the same host or its `www` form, names itself by the repository and
never as a browser, and uses only the standard library. No copy has been taken yet: this run fetched none of
the sources and opened no data. The tests use a fake fetch function, hand-made pages and a temporary root:
155 pass with no network and no data, on Python 3.11, 3.12 and 3.13. Fast lane, with no data root:
3628 passed, 273 skipped, 8 deselected, 6 xfailed (#613, `de8603a`).

## 2026-11-17 — D29 amended: the weekly dated copies (desktop)

**Docs** — `DECISIONS.md`: D29 amended on the Operator's word-for-word yes. One exception to ruling 8 before
D40: a weekly dated copy of the official economic release schedules and of the S&P 500 members list, with
pointers under D29's, D31's and D33's headings; `docs/DATA_INVENTORY.md` §C: one line after the routine's
item 6 (#611, `6e33373`). No copy has been taken yet. `PROJECT_STATE.md`: this close; plan 1 (#606) and plan 2
(#604's D40 draft) recorded as approved, with what each authorizes; the Portfolio Manager handoff recorded
done (#610 on `Risk_Management`, `22dc437`). `docs/deadlines.md`: the Drive sign-in row names the first weekly
copy as the next Drive run, and the data-dates table gains a row for the dated copies.

## 2026-11-15 — the reply on #605 recorded (desktop)

**Docs** — `PROJECT_STATE.md`: the reply on #605, approved word for word (v4) and posted as comment
6895466436, recorded under Done, Next action and Authorized; `main`'s content unchanged since `c7601c0`.

## 2026-11-15 — the close after #607 (desktop)

**Docs** — `PROJECT_STATE.md`: `main` at `c7601c0`; the standing rule recorded under Done and Authorized;
the reply on #605 and the Portfolio Manager handoff wait for the Operator; a proposed follow-up for a
Windows-only test encoding defect.

## 2026-11-15 — the Operator's standing rule for every agent (desktop; #607, `c7601c0`)

**Docs** — `CLAUDE.md` §1, §3 and §4, the `AGENTS.md` Appendix and review guidelines, `OPERATING_MODEL.md`,
`docs/PROMPTING_STANDARD.md`, `DECISIONS.md` (D32 amended; a D35 pointer) and `TESTING.md` (scenarios 8 and
10–29): one ten-point intake rule for every agent that takes the Operator's requests, with two lanes, a
bounded premise check, a plan of about ten lines, and repairs limited to what the approved objective needs.
Approved word for word on 2026-11-15; answers #605.

## 2026-10-20 — the close after #602 (desktop)

**Docs** — `PROJECT_STATE.md`: `main` at `7301a05`; the next-phase plan's questions answered on 2026-10-19
(one answer kept off GitHub); D40, the decision to reopen the data track, waits to be drafted.

## 2026-10-20 — the IBKR account number masked (desktop; #602, `7301a05`)

**Docs** — `docs/DASHBOARD_TRADES.md`, `docs/DASHBOARD_TERMINAL.md` and `docs/DATA_INVENTORY.md`: the
account number reads `U********`; the account figures in `docs/DASHBOARD_TERMINAL.md` and one trade's
figures in `docs/DASHBOARD_TRADES.md` are described in general terms.

## 2026-10-19 — the close after #599 and #600, and the Drive tidy (desktop; #601, `a95db9a`)

**Docs** — `PROJECT_STATE.md`: `main` at `6759e7c`; D31's last gap closed (#600); the Operator's Drive tidy
(old copies into `_old/` folders, ids kept, read back by the pen). `docs/DATA_INVENTORY.md` §C.3: the
tidy's record. `FILE_MANIFEST.md`: the three staging folder rows say where their CSVs live now. The staging
card's fragment: merged, PR 600.

## 2026-10-19 — the 20 staging data CSVs untracked (desktop; #600, `6759e7c`)

the 20 staging CSVs are untracked; their copies stay in the data root and swe-data

**Changed** — git no longer tracks the 20 data CSVs under `staging/`: 15 in `staging/blue_chips/`, 4 in
`staging/casy/` and 1 in `staging/fundamentals_pit/`, 7,152,880 B in all. This closes D31's last gap.
Each has a byte-identical copy at the same path in the data root, 20 of 20 by git blob id, and so in
`swe-data/`. `.gitignore` now ignores `staging/**/*.csv`. The 25 scripts and notes under `staging/` stay
tracked. Nothing on disk changed and no history was rewritten. A checkout that moves to this `main` loses
its own copies of the 20; `staging/integrate_phase1b.py` runs with the data root as its working folder.
**Docs** — `docs/worklog/staging-untrack-untrack-the-20-staging-data-csvs-d31-s-last-gap.md`.

## 2026-10-19 — the close after #596, #597 and #598 (desktop; #599, `428f6a9`)

**Docs** — `PROJECT_STATE.md`: `main` at `f8be3e7`; D39's day-bot card done and checked by a context
that did not write it (PR #598 comment 6265472083). `docs/deadlines.md`: the sign-in row. The card's
fragment: merged, PR 598.

## 2026-10-19 — D39's day-bot card: the day-bot project's last files and the document home (desktop; #598, `f8be3e7`, campaign #544)

the day-bot project's last files are home and in swe-data: 624 files the same both ways

**Docs** — `docs/worklog/d39-daybot-desktop-card-for-d39-the-day-bot-project-s-last.md`, the record of
D39's day-bot card (campaign #544, D39's second amendment), and its record in `docs/DATA_INVENTORY.md`
§C. One desktop run, with the tool at blob `6903c9c8…` (its `sums` and `filters`, and its
`credential_shaped` check) and rclone v1.74.4. Into `swe-data/` it went by copies only, with no move,
sync or delete there; on the desktop, the one move of a data file was step 4's rename of the 624 from
the staging folder into the root, and the one removal its empty staging folders:
- The day-bot project's 623 files outside `_local_archive/` and `ticks/` (302,044,316 B) are home under
  `data_archive/drive-legacy/day-bot-project/`, and `Options Intelligence Engine.docx` (77,054 B) under
  `data_archive/drive-legacy/OptionsEngine_Project/`, each at its own path: 624 of 624 with Drive's
  size, MD5 and SHA-256 where Drive has one.
- The root's `SHA256SUMS` now lists 150,209 files (sha256 `8629fbc5…`): the 149,585 lines before this
  card unchanged, and the 624 added with the SHA-256 taken at home.
- Into `swe-data/`: the two folders (624 new), `SHA256SUMS` (replaced in place, the same Drive id) and
  this run's own folder (23 new, checked), with 0 errors.
- The check of the two folders both ways by MD5: 624 the same, 0 on one side only, 0 differ. End
  check "no finding"; the manifest 144/0/0 by full hash.

## 2026-10-19 — D39 amended again: the day-bot project's last files (desktop; #597, `623e638`)

**Docs** — `DECISIONS.md` D39, the second amendment (point 1): the pen's read-only sweep found 623
files (302,044,316 B) in the day-bot's project folder outside `_local_archive/` and `ticks/`, and
`Options Intelligence Engine.docx` in `OptionsEngine_Project`, on Drive only; they come home, each
at its own path, and into `swe-data/`. The Operator: "yes, bring them all home", then "Yes
(Recommended)" to the text.

## 2026-10-19 — the routine's credential check for single files (desktop; #595, `f9aaa93`; its close #596, `e579979`)

**Docs** — `docs/DATA_INVENTORY.md` §C, the routine: a changed file sent by `copyto` (item 3) and a
single file checked alone (item 5) first have their name checked against the credential patterns,
since neither applies the filters; a changed log goes by item 3; §C.3's root count is dated. Answers
Codex's P1 on #593. `PROJECT_STATE.md`: the close after #594 and #595, and the stray file in
`swe-data/`, trashed by the Operator and confirmed gone by the pen.

## 2026-10-19 — the close after #591 and #593; D39 points 1 and 2 done and checked (desktop; #594, `625c180`)

**Docs** — `PROJECT_STATE.md`: `main` at `37758a4`; D39's last card checked by a context that did
not write it (PR #593 comment 6256417642), and merged by the pen while the Operator was away (D35);
what is open: the stray file in `swe-data/`, the routine's wording (Codex's P1), and D39 point 5.
`docs/deadlines.md`: the sign-in row. The last card's fragment: merged, PR 593.

## 2026-10-18 — D39's last card: the 50 files, SHA256SUMS, _logs and the whole-root check (desktop; #593, `37758a4`, campaign #544)

D39 points 1 and 2 are done and checked: 150,121 files the same both ways

**Docs** — `docs/worklog/d39-finish-desktop-card-for-d39-the-last-50-files-sha256sum.md`, the record
of D39's last card (campaign #544), and `docs/DATA_INVENTORY.md` §C, where D33 point 8's routine is
now written. One desktop run, with the tool at blob `6903c9c8…` (its `sums` and `filters`, and its
`credential_shaped` check) and rclone v1.74.4. Into `swe-data/` it went by copies only, with no
move, sync or delete there; on the desktop, the one move was step 4's rename of the 50 from the
staging folder into the root, and the one removal its empty staging folders:
- The 50 files of the day-bot's `_local_archive/` that no census had covered (`data_store/`'s 49
  and a manifest text file; 177,171 B) are home under `data_archive/drive-legacy/day-bot-local-archive/`,
  each at its own path: 50 of 50 with Drive's size, MD5 and SHA-256.
- The root's `SHA256SUMS` now lists 149,585 files (sha256 `ff8362bb…`): card 2c's 147,810 lines
  unchanged, and D39's 1,725 copies and the 50 added with the SHA-256 their source gave them.
- Into `swe-data/`: the 50 (50 new), `SHA256SUMS` (replaced in place, the same Drive id), the root's
  `_logs/` (535 new, 3.848 GiB) and this run's own folder (22 new, checked), with 0 errors.
- The check of the whole root both ways by MD5: 150,121 the same, 0 on one side only, 0 differ. One
  known 3-byte stray file in `swe-data/`, a checker's upload by mistake, is counted apart and waits
  for the Operator's yes to remove. End check "no finding"; the manifest 144/0/0 by full hash.

## 2026-10-18 — the close after #590; D39's last card authorized (desktop; #591, `4d9c17d`)

**Docs** — `PROJECT_STATE.md`: `main` at `34b8053`; D39's last card ("yes, merge it and write the
card") and the pen's merge of its PR while the Operator is away recorded under Authorized.

## 2026-10-18 — the close after #587 and #588, and D39's amendment (desktop; #590, `34b8053`)

**Docs** — the records after D39's card.
- `PROJECT_STATE.md`: the close after #587 and #588; D39's card done and checked by a context
  that did not write it (PR #588 comment 6249441948); what remains of D39 points 1 and 2.
- `DECISIONS.md`: D39 amended (point 1). The check of #588 found 50 files in `_local_archive/`
  (177,171 B) that no census had covered. The Operator: "Bring them home (Recommended)" to "The 50
  uncounted day-bot files (177 KB): bring them home too, like data_raw?", then "Yes (Recommended)"
  to "Adopt this amendment to D39, as worded above?" (2026-10-18).
- `docs/DATA_INVENTORY.md` §C.3: `data_raw` home, the 50 files, and what `swe-data/` lacks.
- `docs/deadlines.md`: the sign-in row names the next D39 card.
- The D39 card's worklog fragment: merged, PR 588.

## 2026-10-17 — D39: the day-bot's data_raw home and into swe-data (desktop; #588, `534fb04`, campaign #544)

data_raw is home and in swe-data: 1,725 files, 34,816,381 B

**Docs** — `docs/worklog/d39-data-raw-desktop-card-for-d39-the-day-bot-s-data-raw-home.md`, the
record of D39 point 1, and point 2 for its new subtree (campaign #544). One desktop run read the
day-bot's Drive folder `_local_archive/data_raw`, added its files to the root under
`data_archive/drive-legacy/day-bot-local-archive/data_raw/` and to the same path in `swe-data/`,
by copies only, with no move, sync or delete, with the tool at blob `6903c9c8…` and rclone v1.74.4.
- The census of `data_raw` (4,946 objects; 3,306 files, 35,125,927 B) matched rclone's own listing,
  every id included, and card 1's census exactly. The plan matched card 1's (copy 1,725,
  34,816,381 B; duplicate 1,581; folder 1,640) and left 0 byte checks pending.
- The copy home: 1,725 copied and verified, 0 not; the verify: 1,725 ok, 0 missing, 0 mismatched.
- The upload into `swe-data/`: 1,725 new, 0 errors. The check both ways by MD5: 1,725 the same,
  0 on one side only, 0 differ.
- The end check: the root outside `_logs` gained the plan's 1,725 copies and nothing else
  (147,812 to 149,537 files), and the manifest read 144 ok, 0 missing, 0 mismatched by full hash.
- Next: the pen checks the run, then writes D33 point 8's routine into `docs/DATA_INVENTORY.md` §C
  and runs it once for the root's `_logs/`, which finishes D39 point 2.

## 2026-10-17 — D39: the day-bot's `data_raw` comes home, `swe-data/` keeps everything the desktop holds, card 3 parked (desktop; #587, `78a2116`)

**Docs** — the Operator's "yes, adopt D39" (campaign #544).
- `DECISIONS.md`: D39, with a line under D33 (point 8's routine), D34 (point 3 superseded) and D37
  (parked).
- `PROJECT_STATE.md`: the close after #586; card 3a's proof and its independent check; card 3 parked;
  the next actions under D39.
- `docs/deadlines.md`: the sign-in row records the sign-in of 2026-10-16, which ends about 2026-10-23.
- Card 3a's fragment: "every file", not "every object", has both copies, and every folder is
  accounted for (Codex's review of #586).

## 2026-10-16 — card 3a: the proof for the hand trash (desktop; #586, `9e5bca6`, campaign #544)

the proof is made: sha256 0ae2d62dcff86179135441f05b997f6a4700f99c88996c8b1d0051e8b29a07d9

**Docs** — `docs/worklog/card3a-desktop-card-3a-the-proof-for-the-hand-trash-d37.md`, the record
of D37 point 2 (campaign #544). One desktop run read Drive only and wrote only the root's new
`_logs\card3a\`, with the tool at blob `6903c9c8…` (#576).
- The census of `swe-data/` (279,862 objects; 147,811 files, 18,644,236,641 B) and of card 2b's six
  areas (327,825 objects) each matched rclone's own listing, every id included. The plan left 0
  files to copy home and 0 byte checks pending.
- `trashlist`'s verdicts: `swe-local-only`, `SmartWheelData` and `smart-wheel-engine` each read
  "clear to trash by hand: yes", with 0 blockers and sharing with the owner alone.
- The end check: the root outside `_logs` unchanged (147,812 files), the proof's bytes hashing to
  the sha256 above, and the manifest 144 ok, 0 missing, 0 mismatched by full hash.
- At the Operator's word, the run paused after the census of `swe-data/` for a fresh Drive
  sign-in, checked again before the census of the six areas.
- Next (D37 point 3): a context that did not write the card checks the proof, then the Operator
  says yes to its sha256. The writer pause stays until the check after the trash.

## 2026-10-15 — card 3's code run: census owners, `swe-data/` by id, `trashlist` and `recount` (desktop; #576, `9cd074f`, campaign #544)

**Added** — `scripts/drive_consolidate.py`, for D37, the middle route (the Operator's choice of
2026-10-15). Nothing in it deletes, moves, trashes or uploads on Drive, and this run read no
Drive at all.
- The census records each object's owner (`owned`), from `backend query` with
  `--drive-auth-owner-only`, which no other command gets (rclone v1.74.4 only adds the
  owners field there; `lsjson` and `size` would drop objects). `SCHEMA` is 5: documents of an
  older schema are refused.
- The `census` command reads `swe-data/` by its id, `13h0HIy_kLjsN431YJFRewJ8FAZGjxe3b`, in
  OptionsEngine_Project, never by its name, and stops if it is missing, trashed or not a
  folder. It records the chain My Drive › The_Works › Projects › OptionsEngine_Project, and
  the sharing of each link, of `swe-data/` and of each area folder (`backend query -M`), with
  no name or email address. The re-census of `copy` and `bytecheck` reads none of it. The
  plan's "a top-level swe-data already exists" warning is gone; the plan says where
  `swe-data/` is.
- `DEFAULT_AREAS` puts `swe-local-only` and `smart-wheel-engine-git` in OptionsEngine_Project,
  as `docs/DATA_INVENTORY.md` §C.3's rows 1 and 3 now record.
- `trashlist`: every object of the three consolidate areas, and each area folder, is
  `listed`, `folder` or `blocker`; the proof `trashlist.json` (canonical JSON; its sha256 is
  of its exact bytes), `trashlist.csv`, `kept.csv`, `sharing.json` and a summary with a
  "clear to trash by hand" verdict per area, all in a new folder under the root's `_logs/`.
- `recount`: on the day of the trash, whether anything in the areas checked changed since the
  proof, the desktop twins hashed again and the `swe-data/` twins read again. It reads only.
- `recount` also holds to the proof's own root, and the census records each area folder's name
  as Drive lists it (both from the fresh-context review of #576).
- Fix round 1 (the pen's five-lens review of #576):
  - a verdict is "yes" only when every row of the area, its folder's own among them, is `listed`
    or `folder`; `recount` fails closed the same way;
  - `recount` takes a census from the 24 hours before it, and prints and records its time;
  - (its one-folder-per-query census, withdrawn in fix round 2, below);
  - the fake rclone records every call of the session, which is checked against the allowlist,
    and a source scan checks every `run_cmd(` and process call;
  - `sharing.json` names each area folder as Drive does.
- Fix round 2 (the pen's three-lens re-check):
  - each area of a census is checked against rclone's own listing, `lsjson -R --disable
    ListR`, one folder per query: the count and bytes of its files with an MD5, and the ids of
    its files, Google-format files and folders; any difference stops the census and names the
    ids. It replaces the `rclone size` check, and the one-folder-per-query walk, which would
    have cost about 150,000 rclone calls a pass. `trashlist` refuses a census without the
    record, and `recount` says no for one. rclone's verbs are now `version`, `backend query`,
    `lsjson` and `backend copyid`;
  - the census records `started`; `recount` counts the 24 hours, and the later-than-the-proof
    rule, from it, and prints the start and the end;
  - `census --preset card2b|consolidate|swe-data` names card 3's area sets, refused with
    `--areas`;
  - tests pin recount's "no row for its folder", `kept.csv`, the session's verb check run
    alone, a sentinel for `dc.RCLONE` outside the fake, and the scan of `shell=` and a joined
    `RCLONE`.
- Fix round 3 (the pen's final check, one blocking gap):
  - same-name sibling folders: rclone's walk goes by path and its directory cache keeps the last
    folder listed for a path, so it lists one twin twice and never the other's contents. The
    cross-check now stops when rclone's listing gives one path to two folder ids; the census
    records each area's same-name sibling folders; `trashlist` blocks each of them and all
    they hold; `recount` says no for an area holding one;
  - `INCOMPLETE` on `lsjson`'s stderr fails the listing; `trashlist` refuses a `--swe-census`
    without its cross-check; recount's "finished before its start" is pinned; the docstring's
    card 3 sequence has `bytecheck`; `census --only <area>` keeps named areas of a set.
- Fix round 4 (the pen's check of round 3, nothing blocking):
  - the census records the other folders named like each area folder in its parent
    (`same_name_siblings`); `trashlist` names them in a WARNING beside the area's verdict,
    "trash by the id link only", and the verdict does not change (D37: by id);
  - any line rclone logs at ERROR or above fails `lsjson`'s listing, an entry it drops
    ("Entry doesn't belong in directory") among them; rclone runs without the variables
    that would move or hide those lines (`RCLONE_LOG_FILE`, `RCLONE_LOG_LEVEL` and five more);
  - the docstring: one area takes `--only` on the census and `--area` on recount; recount
    reads the proof from trashlist's `--out` folder; the one-path check on rclone's listing
    is the guard that decides, since rclone's path comes from ToStandardName.
- Fix round 5 (the pen's check of round 4, nothing blocking):
  - rclone also runs without `RCLONE_PROGRESS`, which sends its log to stdout, and without
    its filter variables (`RCLONE_EXCLUDE*`, `RCLONE_INCLUDE*`, `RCLONE_FILTER*`,
    `RCLONE_FILES_FROM*`, `RCLONE_METADATA_*`, the size, age and depth limits, and the Drive
    options that narrow a listing), which would leave entries out silently;
  - `recount` names, beside its verdict, the folders its fresh census finds named like a
    checked area folder: trash by the id link only; the verdict does not change;
  - a test pins that a non-zero exit fails `lsjson`'s listing.
- `tests/test_drive_trashlist.py`, new (218 tests); the fake rclone keeps owners, permissions
  and a trash, and lists by path, as rclone does; a folder reached by a second path only
  with `FAKE_SIZE_BY_PATH`.

## 2026-10-15 — D38: the Portfolio Manager / Risk Engineer above the engine (desktop; #580, `e042f5b`)

**Docs** — PM1 Part 5 from the `Risk_Management` branch, on the Operator's "1. yes 2. yes 3. yes 4.
they": yes to the `OPERATING_MODEL.md` §7 change, D38 and the `pm-request` label.
- The pen's rule-book commit (`d203cdd`): `DECISIONS.md` D38. `CLAUDE.md` §1–§3 and the `AGENTS.md`
  Appendix now have six roles, two of them above the engine, and the pen answers `pm-request`
  issues. `OPERATING_MODEL.md` gains Leg 4 and §7's sentence on where account data lives.

**Changed** — `scripts/session_open.py`: the pen's "other branches" leaves out exactly
`Risk_Management` and the heads under `rm/`, the PM/RE's branches, which never merge into `main`.
Names that only look alike (`rm`, `rmx`, `rm-x`, `Risk_Management2`, `risk_management`,
`claude/rm/x`, `RM/x`, `claude/Risk_Management`) still count; `tests/test_session_open.py` pins
each one, with no network.
`tests/test_check_working_structure.py`'s Appendix sentinel is now "Six roles:". The repository
has a `pm-request` label.

## 2026-10-15 — D37: card 3 trashes the old Drive folders by hand, after a proof (desktop; #577, `82e1fd3`)

**Docs** — the Operator's "yes, go with the middle route" and "yes, adopt D37" (campaign #544).
- `DECISIONS.md`: D37. Card 3a proves every object in `swe-local-only`, `SmartWheelData` and
  `smart-wheel-engine`; `recount` re-proves them on the day; the Operator trashes each clear folder
  by hand; Drive's trash is the 30-day undo. D36 points 1, 2, 4 and 5 and D33 are marked partly
  superseded; `scripts/drive_trash.py` and card 3b are dropped.
- `CLAUDE.md` §2 and the `AGENTS.md` Appendix: the pen's read while D37's undo-window row is open
  replaces D36's. No row is open yet.
- `PROJECT_STATE.md`: the middle route, and the code run (#576) changed to `trashlist` and `recount`.

## 2026-10-15 — D36: card 3 moves approved files into a holding folder, then trashes it once (desktop; #574, `67f4b24`)

**Docs** — the Operator's yes of 2026-10-15 ("yes to D36. adopt D36"), campaign #544.
- `DECISIONS.md`: D36, the text of #544 comment 6168812067, its pin naming card 3's design
  version 6 as addenda B and C amend it; D33 marked partly superseded (`swe-data/`'s place, and
  "the design copies, never moves").
- `CLAUDE.md` §2 and the `AGENTS.md` Appendix: while D36's undo-window row is open, the pen
  reads the project's Drive folders by id at session-open and reports on them. No row is open
  yet. `CLAUDE.md`'s footer records §2 amended (D36).
- `PROJECT_STATE.md`: the close after #573; addendum C posted on #544 without a Codex review, at
  the Operator's word; four record fixes from the fresh-context check posted on #574.

## 2026-10-12 to 2026-10-14 — card 3's design recorded, versions 2 to 6 (cloud and desktop; #567–#573)

**Docs** — records and closes, campaign #544. Each touched `PROJECT_STATE.md`; nothing else
changed but the files named.
- #567 (`15d6145`): the already-home counts corrected to 115,310 archive matches and 59,084
  root matches, with `docs/DATA_INVENTORY.md`; card 3's design version 2.
- #568 (`ad73e3f`), #569 (`4ee1aaa`) and #570 (`e9a2d2a`): versions 3, 4 and 5 posted, and
  Codex's reviews recorded; #569 and #570 are also the closes after #568 and #569.
- #571 (`e734c87`): the close after #570; the project's Drive folders moved into
  `OptionsEngine_Project`, with `docs/DATA_INVENTORY.md` and a `docs/deadlines.md` row.
- #572 (`f85354f`): the close after #571; version 6 posted; `docs/deadlines.md`'s sign-in row
  records that the app is in Testing.
- #573 (`04cd2e4`): the close after #572; what the Operator agreed to on 2026-10-14
  corrected; addendum B and D36's draft posted for Codex.

## 2026-10-11 — D33 card 2d addendum: the evidence, and the fragment corrected (desktop; #565, `cfcaf5c`)

**Docs** — campaign #544, the addendum the pen's evaluation of #556 asked for.
- `docs/worklog/d33-card2d-desktop-card-2d-the-duplicate-folder-and-card-2c.md`: seventeen
  replacements, the evaluation's (a) to (g) in nine and A1 to A9 in eight on the Operator's yes
  to G1, each narrowing a statement to what the record shows; and a new last section,
  `## Addendum (2026-10-11): the evidence`.
- **The evidence card 2d's Run Summary lacked**, gathered read-only and pasted whole on the pull
  request: the session's own background time-limit line, and that card 2d's was asked for in chat
  alone; one surviving tripwire line in 1 of 10 background output files of the span;
  `swe-card2d-run7b.sh` at sha256 `88cf7410…`, this card's figure to the character, with its step 2
  and step 7 lines the card's blocks byte for byte, and `swe-card2d-run7b.log` (652,840 B) holding
  `swe-card2d-step7b.txt` byte for byte from byte 343; and four of the six blocks run from files
  byte for byte, the other two differing by a shortened definitions line and, for step 7's rule, a
  closing stanza that prints the restart time, and for step 10, four dropped comments.
- **The event logs**, with their queries and UTC bounds: 399 System events for
  2026-10-07T15:30:00Z to 2026-10-08T07:45:00Z, the window that does cover the first outage's
  15:42:17Z onset, among them a Time-Service id 134 warning of a DNS resolution error; two System
  events for `a5`'s burst; and **0 events** in `Microsoft-Windows-WLAN-AutoConfig/Operational` in
  either window, though that log reaches back to 2026-08-22. No change of the Wi-Fi connection's
  state was logged; a Wi-Fi fault that changes none is not ruled out, and the cause stays open. A
  second name-resolution failure, from a client other than rclone, falls in the same window.
- Nothing was deleted or moved, and nothing was written outside this run's own `%TEMP%` files and
  the two documents in the checkout; Drive and the data root were not touched.
- The pen corrected the addendum section's wording at the close (#565's checks): the PR is named,
  the counts and the definitions line are fixed, and the Wi-Fi conclusion is narrowed.

## 2026-10-11 — D35: the pen may merge while the Operator is away, within limits (cloud; #563, `bea255d`)

**Docs** — the Operator's rulings of 2026-10-10 and 2026-10-11 (campaign #544).
- `OPERATING_MODEL.md` §3.1: one exception to the hard-blocked list. While the Operator is
  away, the pen may merge work the Operator authorized by name, with CI green and a check by
  another context. The diff must touch none of the decision layer and its guards, CI or
  environment configuration, data or the rule-books, and must delete nothing. §2 Leg 2 and §5
  point to it; §5 no longer says "The Operator alone merges".
- `CLAUDE.md` §6 and the `AGENTS.md` Appendix: the pen's overnight merge follows §3.1, and an
  Executor never merges while the Operator is away.
- `DECISIONS.md`: D35, and D29 marked as amended by D32 and D35.
- `PROJECT_STATE.md`: card 3's design posted for review; card 2d's addendum blocked at step 2
  by the desktop's permission check; the next-phase plan under Proposed.

## 2026-10-09 — data_manifest: materialize names the bundle restore, not deleted branches (cloud; #561, `a0e59a0`)

**Fixed** — `scripts/data_manifest.py materialize` no longer tells anyone to `git fetch origin
<branch>` for the four data branches D31 step 6 deleted (campaign #544).
- A missing object from a branch other than `main` now names the full-history bundle, restored
  into a repository of its own and passed as `--repo` (`docs/DATA_POLICY.md`, first fill); one
  from `main` names `git fetch origin main` or the restored bundle. Its logic and exit codes are
  unchanged; the module docstring, its usage line and two stale code notes now say the same.
- `tests/test_data_manifest.py`: the renamed message test (fails on the old script), a test for
  the `main` hint, and `test_materialize_from_a_restored_bundle`, the documented procedure end to
  end (`wrote 3`, then `3 ok, 0 missing, 0 mismatched`). Fast lane: 3245 passed, 273 skipped.

## 2026-10-09 — D31 step 6: the four data branches deleted; main untouched (desktop; #559, `6b75aee`)

**Docs** — GitHub no longer carries the four data branches (D33 point 7; `main`'s history keeps
its own data until the purge the Operator decides later). They were deleted in one atomic push
with a lease on each, on the Operator's `yes` at the run's one gate (campaign #544). Nothing
else was deleted anywhere, and no history was rewritten.
- **The push, first and only attempt.** `git push --atomic --porcelain` with four
  `--force-with-lease=refs/heads/<branch>:<tip>` options and four `:refs/heads/<branch>` delete
  refspecs printed four `[deleted]` lines in name order, `Done` and `push exit 0`. Its own gate
  read `keep-refs: 4 of 4` and named the step 1 file and G1 record it had checked. The lease is
  what made this safe on a delete: upstream's release-gating test `t/t5533-push-cas.sh` at tag
  `v2.53.0` — the installed git is 2.53.0.windows.1 — asserts that a delete refspec with a stale
  lease is refused and the branch survives.
- **Exactly four refs went.** The remote advertised 532 refs before (1 `HEAD`, 5 `refs/heads/*`,
  526 `refs/pull/*`, 0 tags) and 528 after (1 `HEAD`, 1 `refs/heads/*`, 526 `refs/pull/*`, 0 tags).
  `main` is unmoved at `ed85e1d9193861f25931145202d20207b962640e`, and `refs/pull/507/head` still
  holds `24835719ffa6d83a2c5e1dce4a7605b356695ede` as D33 point 7 requires — now the only ref on
  GitHub pointing at any of the four tips.
- **Every premise checked before the gate, and two of the card's own found wrong.** The root read
  `checked 144 manifest files: 144 ok, 0 missing, 0 mismatched (size only)`; all four branches sat
  at their checked commits; the bundle read `1698024795 B, sha256 ee15dd9c…` and listed all four
  tips among its 9 heads; no pull request was open. An independent read-only audit in separate
  contexts (19 agents, no writes) then found the card's `<context>` wrong twice: a local branch
  *does* hold one of the four tips (`refs/heads/data/drive-migration`), and this checkout is a
  blobless partial clone, so its keep-refs hold the four commits but not 75 of the blobs at their
  trees. Both were put to the Operator before the gate's question.
- **Where the four commits live now.** In the full-history bundle (1,698,024,795 B, sha256
  `ee15dd9c…`) on the desktop and on Drive, restored `fsck`-clean in cards 1 and 2d, and in four
  never-pushed `refs/kept/d31-step6/<branch>` refs on the desktop. The data itself is untouched by
  any of this: all 144 manifest rows still resolve to a blob present in the checkout (0 missing),
  and the 57 rows sourced from the four branches are on the desktop root, verified by full sha256 —
  57 ok, 0 mismatched, 0 absent, 1,176,919,803 B.

## 2026-10-09 — D33 card 2d: the duplicate folder, and swe-data's checks (desktop; #556, `49c297f`)

**Docs** — the duplicate is cleared and the second copy is proven: `swe-data/` on Drive now
matches the desktop root both ways by checksum, equals it by count and bytes with no filter, and
both restore tests pass — so the evidence D31 step 6 and D33 point 7 require now exists (campaign
#544; the deletion of the four data branches is still a later card's, with the Operator's yes).
- **The duplicate, repaired once and read before and after.** Under `swe-data/`'s `ticker=FDX`,
  rclone's own `dedupe` merged the two folders named `expiration=20201113`: it kept the folder
  holding `data.parquet` (147,522 B) and moved the empty one to Drive's trash, recoverable for 30
  days. `ticker=FDX` then held 514 objects, each name once — one fewer than the 515 read before,
  and the same ids less the trashed folder. The gate G1 carried the Operator's `yes` with the dry
  run's line in front of them; `--max-delete 0` refused any file deletion, and the dry run was run
  again seconds before the repair. Nothing else on Drive was written, moved or deleted.
- **The copy is proven, three ways.** `147811 the same; 0 only in the root; 0 only in swe-data/;
  0 differ; 0 could not be checked` by MD5, both ways; `147811 files, 18,644,236,641 B` by
  `rclone size` with no filter, equal to the baseline's count and bytes; and both restore tests
  from Drive — the manifest's 144 files into an empty folder at `144 ok, 0 missing, 0 mismatched`,
  and the bundle at `1,698,024,795 B, sha256 ee15dd9c…`, fetched into an empty repository with
  `fsck exit 0`, no config tying it elsewhere, and all four data-branch tips present.
- **What it cost: two runs, six check attempts, and a name-resolution fault.** The first run lost
  38,780 folder listings to failed name lookups over 986.4 min, then spent two attempts on
  `rclone about exited 3221225794` (`0xC0000142`) and left `check/RUN-STOP-1.txt`. In the second
  run a clean 220.1-min check was thrown away when its count hit 900 name-lookup failures in
  eighty seconds. The cause is that rclone v1.74.4 never retries a failed name lookup, while it
  retries a failed connection about 100 times: the error chain ends at Go's `*net.DNSError`, which
  is neither a timeout nor temporary. The Operator set the desktop's DNS by hand, and Google's two
  API names were later pinned in the desktop's hosts file. The attempt that ran clean end to end
  had already begun about 36 minutes before that pin, so the clean result cannot be credited to it;
  what the evidence shows is that the hand-set DNS alone was not sufficient, and that no lookup
  failed again after the pin.
- **The root is untouched.** The end check read `gone 0, size changed 0, bytes changed 0 of 147811
  hashed, added 0` against card 2c's baseline and `== endstate: no finding`; the manifest check
  read 144/0/0 by full hash. `SHA256SUMS` is still card 2c's, sha256
  `e22d8579bed1ce7a81a90ccb1096d0397a29de8471f8b56f466f05f13f882989`. Nothing was deleted
  anywhere, on the desktop or on Drive, beyond the one empty folder the Operator authorised.

## 2026-10-07 — D33 card 2c: swe-data on Drive (desktop; #554, `c32b6ed`)

**Docs** — the second copy is on Drive, and one duplicate folder stopped the proof: `swe-data/`
at the top of My Drive now holds every file of the desktop root but `_logs/` and the
credential-shaped names, at the same paths, and 147,810 of the baseline's 147,811 files match the
root by MD5 — but a duplicate Drive folder left one file uncheckable, so the card stopped for the
pen before the count-and-bytes check and the two restore tests (D33 points 3 and 7, D31 step 6;
campaign #544).
- **The baseline, approved and pinned.** 147,811 files and 18,644,236,641 B: the root less
  `_logs/` and the one credential-shaped name, `data_processed/ibkr/flex_credentials.json`, which
  was excluded by name and never opened. rclone, given the tool's exclusions, saw exactly those
  147,811 files. `SHA256SUMS` was written into the root before the baseline was taken and lists
  147,810 files (the baseline but itself), 18,617,103,830 B, its own sha256
  `e22d8579bed1ce7a81a90ccb1096d0397a29de8471f8b56f466f05f13f882989` — the fingerprint D33 asks
  to be recorded in git.
- **The upload is complete.** `swe-data/` was made once at the top of My Drive and reached
  afterwards only by its pinned id. 147,811 files uploaded in this attempt, 147,811 in all
  attempts — no file sent twice — in 3,166.9 min (52.8 h, against a day and a half forecast:
  with the root's 132,053 folders each a Drive object too, the copy made ~279,864 objects at
  ~1.5 a second, against the card's model of 2). 0 errors, 0 "Removing failed copy" lines,
  0 retries: nothing was written over and nothing was deleted on Drive.
- **The check found one file it could not read.** `rclone check`, both ways by MD5, read 147,810
  matching files and then 1 missing, 1 difference and 1 error: Drive holds two folders named
  `expiration=20201113` under
  `data_archive/drive-legacy/SmartWheelData/data_processed/theta/option_history/ticker=FDX/`, and
  rclone ignored one, leaving the single `data.parquet` behind it unresolvable. The root holds
  that file intact and `SHA256SUMS` carries its hash; what is wrong is one redundant container on
  Drive. Clearing it needs a deletion on Drive, which this card forbids — the pen's decision,
  with the Operator's yes, in a later card.
- **What the stop cost.** `rclone size` of `swe-data/` with no filter never ran, so nothing extra
  or duplicated on Drive is yet ruled out by count and bytes; and neither restore test ran, so
  **D31 step 6 is not satisfied** and the four data branches must not be deleted on the strength
  of this run.
- **The root is untouched.** The end check read the root against the baseline — gone 0, size
  changed 0, bytes changed 0 of 147,811 hashed, added 0 — and its verdict is `no finding`; the
  manifest checks 144 ok, 0 missing, 0 mismatched by full hash. The run's record is under
  `_logs\d33-card2c\`, outside git.

---

## 2026-10-03 — D33 card 2b: the rest of Drive (desktop; #552, `88ff791`)

**Docs** — every Drive file home: all six D33 areas on Drive are now shown to have a
byte-identical copy on the desktop, which is the evidence card 3 needs before anything on Drive
may be deleted (D33, D34; campaign #544).
- **Card 1's plan is wholly home.** The 3,809 files and 47,691,144 B that cards 2a-i to 2a-iii
  could not reach — files sitting directly in big folders — came home into
  `data_archive/drive-legacy/`, exactly card 1's forecast for this card. `drive-legacy` now holds
  118,414 files and 10,681,985,499 B, which is card 1's entire `copy` class to the byte.
- **A whole-area census, not a chunk.** 327,825 Drive objects across the six areas (card 1's seven
  less the day-bot's `data_raw`, per D34), every area's counts equal to `rclone size`. The fresh
  plan was checked against card 1's before a byte moved: gone 1, new 0, changed 0 — the one gone
  being the credential-shaped file the pen trashed on 2026-09-26.
- **Coverage, verified by re-hashing.** Of 178,216 non-folder Drive objects in the plan: 3,809
  copied home, 174,394 already home, 13 byte-identical duplicates, 0 unresolved; the verify read
  `0 missing, 0 mismatched` and `0 missing or changed`. The claim is pinned to Drive as the plan's
  census saw it, with two later full censuses reading identical counts in every area.
- **One lost attempt, carried by the driver.** Copy attempt a1 died 312.7 min in on a transient
  DNS failure (`lookup www.googleapis.com: getaddrinfow`); the driver retried five minutes later
  and attempt a2 copied and verified all 3,809. Nothing was overwritten or deleted; Drive was only
  read. End check `no finding`; manifest 144/0/0 by full hash.

## 2026-10-01 — D33 card 2a-iii: the last three chunks of card 2a-ii (desktop; #550, `e45f359`)

**Docs** — every chunk home: card 2a-ii's last three chunks came home, each on its first attempt of
this run — 11,506 files, 581,529,511 B — so all 15 of its chunks are DONE at 112,382 files and
9,555,430,166 B (D33, D34; campaign #544).
- **All three Theta folders are now complete, at card 1b's counts to the byte**:
  `option_history` 65,802 files / 7,474,676,020 B (c01–c08), the banded backup 46,404 /
  1,971,068,860 (c09–c14), `option_history_deep365` 176 / 109,685,286 (c15). c13 and c14 closed the
  banded backup exactly: 35,074 + 9,997 + 1,333 = 46,404.
- `c13-banded-RCL-to-WBD` came home as attempt `a7`, after the six that died on an expired Drive
  credential in #548. c14 and c15 ran as `a1`. Every fresh census found Drive as card 1 saw it
  (`the same ids, paths, sizes and hashes`); every plan copied exactly card 1's copies not home yet;
  every verify read `0 missing, 0 mismatched`.
- **The credential probe card 2a-ii asked for shipped as step 2** — one read-only `rclone about`
  before anything else reads Drive. It passed, and no `Error 401` or `invalid_grant` appeared
  anywhere in the run.
- c15's duplicate count fell to 0 and its redundant count rose by exactly the same 700 files and
  92,979,972 B, the shift 2a-ii predicted; its verify byte-checked all 1,506 redundant objects
  against the copies already home (`1506 ok, 0 missing or changed`).
- End check `== endstate: no finding`, against a **baseline taken before any copy**: of the root's
  31,620 files at chunk 0's first inventory, 0 gone, 0 resized, 0 changed; 112,382 added, none
  outside this card's folders. Card 1's `plan.json` unchanged; no staging folder; manifest 144/0/0
  by full hash.
- Record outside git in `_logs\d33-card2a-ii\`, pinned by sha256 in the worklog fragment. c13's
  `a1`–`a6` and its two `RUN-STOP` marks are left in place beside `a7`.

---

## 2026-09-30 — D33 card 2a-ii: Drive's option_history trees, by ticker folder (desktop; #548, `14a2e06`)

**Docs** — 100,876 of card 1's 112,382 Drive-only Theta files (8,973,900,655 B) came home into
`data_archive/drive-legacy/SmartWheelData/data_processed/theta/`, 12 chunks of 15, each on its
first attempt; the run then stopped on an expired Drive OAuth credential, leaving c13-c15
(11,506 files, 581,529,511 B) for a later run (D33, D34; campaign #544).
- `option_history` is **complete**: 65,802 files, 7,474,676,020 B, matching card 1b to the byte.
  The banded backup stands at 35,074 of 46,404; `option_history_deep365` was never attempted.
- Every one of the twelve chunks' fresh censuses found Drive exactly as card 1 saw it
  (`the same ids, paths, sizes and hashes`), and every plan copied exactly card 1's
  copies not home yet. Each verify read `0 missing, 0 mismatched`.
- Step 2 left **nothing** for card 2b: no ticker folder failed the settle rules, and the two
  loose objects are already home.
- `c13-banded-RCL-to-WBD` failed six attempts across two runs, all with Drive
  `Error 401: Invalid Credentials` — a dead refresh token, not an outage. It published nothing:
  every download failed, no staging folder was left, and the copy logs record 0 files.
  Clearing it needs `rclone config reconnect gdrive:`, an interactive login outside the
  Executor's reach.
- End check `== endstate: no finding`: of the root's 31,620 files at chunk 0's first inventory,
  0 gone, 0 resized, 0 changed; 100,876 added, none outside this card's folders. Card 1's
  `plan.json` unchanged; manifest 144/0/0 by full hash.
- Record outside git in `_logs\d33-card2a-ii\`, pinned by sha256 in the worklog fragment.

---

## 2026-09-28 — Drive consolidation: an area name may hold one `key=value` part (for card 2a-ii; #545, `2bb626f`)

**Changed** — `scripts/drive_consolidate.py`: each folder name in an area name may hold
one `=` between two runs of letters, digits, `.`, `_` and `-` (`ticker=AAPL`), and nothing
else, so card 2a-ii can plan one Theta ticker folder at a time.
- A ticker area's plan can differ from card 1's plan of the whole `SmartWheelData` area in
  any field (class, natural path, destination), wherever card 1's outcome depended on
  something the chunk's plan does not see or decides on its own. For example:
  - objects and folders outside the chunk: a twin, a second parent, an ancestor, or a name
    that takes the path first;
  - a conflict, inside or outside the folder;
  - a path near the length limit.
  No list of these is complete, and the tool makes no promise that the two plans agree.
  Which differences stop a chunk is for card 2a-ii to define and have checked, starting
  from 2a-i's checks against card 1's plan (its driver's `prepare` and `check_plan`, in the
  card on #544). A chunk plan's `path_unique` and `deletable` must never be taken as
  card 1's, nor as a forecast for card 3.
- Every other rule is unchanged. A malformed name (`=AAPL`, `ticker=`, `a==b`, `a=b=c`,
  `ticker=A$B`, `ticker=/AAPL`) is still refused. The rule itself now also refuses a trailing
  newline, which the Windows-name check already refused. `sweep`'s destination follows the
  same rule.
- 64 new tests in `tests/test_drive_consolidate.py`; 14 of them fail against the old tool.
  Each of the 18 mutants that three independent checks found (of the rule, its message or
  sweep's check) fails at least one.

## 2026-09-28 — D33 card 2a-i: Drive-only Bloomberg and Theta files, chunk by chunk (desktop; #546, `ad97ad5`)

**Added** — c3 waits for 2a-ii: three of the four chunks came home and verified, and the
fourth was deferred by the card's own rule before any Drive read.
- 2,223 files, 1,078,864,189 B that existed only on Drive now sit under
  `data_archive/drive-legacy/SmartWheelData/` in the desktop root — `c0-bloomberg`
  (12 files, 484,917,228 B), `c1-index_reference` (1,261 files, 493,572,169 B) and
  `c2-option_history_delisted` (950 files, 100,374,792 B). Each on its first attempt,
  no retry, every `verify` reading `0 missing, 0 mismatched` and `0 object(s) still
  need a byte check`.
- `c3-option_history_deep365` is **DEFERRED**: all 700 of its duplicates repeat files in
  `data_processed/theta/option_history`, which 2a-ii brings home. Copying c3 now would
  have put those bytes under c3's path instead of the path card 1 chose.
- Every chunk copied only after its own fresh census, inventory and plan matched card 1's
  plan object for object — `the same ids, paths, sizes and hashes` in all three.
- The end check read `endstate: no finding`: 0 files gone, 0 changed in size, 0 changed in
  bytes of 29,396 hashed, and 0 of the 2,223 additions outside `drive-legacy/`. The
  manifest check read `144 ok, 0 missing, 0 mismatched` by full hash. Nothing was deleted,
  on the desktop or on Drive; Drive was only read.
- The record lives outside git, in `<SWE_DATA_ROOT>\_logs\d33-card2a-i\`, pinned by SHA-256
  per attempt. Card 1's `plan.json` was unchanged from `prepare` to the end check.

## 2026-09-26 — D34: Theta kept like Bloomberg; the Theta collection on Drive comes home (#542, `866a8ba`)

**Docs** — `DECISIONS.md` D34, confirmed by the Operator on 2026-09-26 after card 1's
census and card 1b's count (PR #538):
- Theta is kept like Bloomberg: nothing that holds it is deleted until the desktop
  copy and the Drive copy are both proven.
- Drive's `SmartWheelData/data_processed/theta` (132,862 files, holding the desktop's
  17,188 byte for byte) comes home into
  `data_archive/drive-legacy/SmartWheelData/data_processed/theta/`, never over the
  live tree, and counts as recovered only once verified.
- The day-bot's `data_raw` stays out of the consolidation.
- D33 is marked partly superseded in the two clauses D34 replaces.
  `PROJECT_STATE.md`, `docs/DATA_INVENTORY.md` and `docs/deadlines.md` carry the
  confirmed card 2 plan: 2a-i (the Bloomberg files and three Theta folders) now,
  2a-ii after a tool change lets an area name hold `=`.

## 2026-09-25 — D33 card 1: prove and plan (desktop; #538, `610f9c8`)

**Changed** — the desktop run that prepares D33's consolidation. Nothing was
deleted from the data root or from Drive, and nothing on Drive changed.
- The "SWE IBKR Morning Pull" scheduled task is exported (UTF-16, kept in
  `swe-data\_logs\d33-card1\ibkr_task_export.xml`) and unregistered, so it can no
  longer overwrite the root's `portfolio_snapshot.json`. Its restore command is in
  the worklog fragment.
- `main` is merged into `claude/data-home-desktop-round3`. The merge removes only
  the 87 checkout copies of data files, each proved byte-identical to the root's
  manifest copy first (87 match, 0 absent, 0 differ); of 235 untracked or ignored
  files, 0 went missing and 0 changed. `docs/worklog/INDEX.md` was regenerated, not
  taken from one side.
- `scripts/drive_consolidate.py` from `main` passes on Windows: 190 passed, 12
  skipped (9 links unavailable without Developer Mode, 1 Windows `..` case and 2
  `\\?\` path cases).
- The 20 git-tracked CSVs under `staging/` (the D31 gap) are now also in the root;
  git still tracks them. All 61 swe-ops data files were already in the root by bytes.
- The 1.7 GB history bundle restores into an empty bare repo — sha256 matched,
  `fsck` clean, no promisor or alternates, all four data-branch tips present.
- The Drive census (read-only) covers 7 areas and 332,772 objects, each area equal
  to `rclone size`. The plan is written and byte-checked: 120,139 files
  (10,716,801,880 B) to copy home, one unresolved row — the credential-shaped
  `flex_credentials.json`, named but never read. The root checks 144/0/0 before and
  after.
- Round 3 of the desktop (2026-09-23) lands in the same pull request: the
  full-history bundle, built from a full clone and proved by readback; `data_archive`
  and the bundle on Drive (0 differences, 33 matching); and every child of
  `swe-local-only` pulled home and checked. That was 12,072 files identical, 2 `ibkr`
  conflicts kept on both sides, and theta's 17,188 files with 0 differences.

## 2026-09-25 — the SmartWheelData area's Drive parent id (N-7 of #534; #536, `f26e785`)

**Docs** — `docs/DATA_INVENTORY.md` §C.3 records the folder that holds
SmartWheelData, OptionsEngine_Project (`1niufzSC5-C5fMJ0XZg8LSR53Tm1fp2-4`),
checked on Drive. Until now only the tool named it. The areas test in
`tests/test_drive_consolidate.py` now ties each built-in area's id, folder name
and parent to its own row of §C.3, with the parent in the "Folder (id)" cell. The D33 worklog fragment is marked merged (#533).

## 2026-09-24 — the D33 Drive consolidation tool (#534, `7bfa626`)

**Added** — `scripts/drive_consolidate.py`: the tool the D33 desktop cards run. It
has no command that deletes, moves or uploads anything.
- **census:** every object in the old Drive areas by raw query. Shortcuts are
  never followed. An empty answer over several parents is asked again one at a
  time, and the totals must equal `rclone size` listing one folder at a time.
- **plan:** classifies by bytes only (size, MD5 and SHA-256; a missing hash never
  matches), with collision-safe destinations under `data_archive/drive-legacy/`.
  Only bytes already in the root make a Drive object `deletable`, a forecast for
  card 3.
- **copy:** by Drive id into a staging folder beside the root. Each file is
  re-hashed, then published with a hard link that never overwrites. A failed batch
  is retried one object at a time. It runs a fresh census before the first
  download and again after the last, and neither fetches nor publishes anything
  that has moved or become unsafe since the plan. Each run writes its own new log.
- **sweep:** a local folder's data files whose bytes the root lacks, through the
  same staging folder, so a bad copy never reaches the root.
- **links:** a symbolic link or Windows junction in the root is never a home for
  Drive bytes. The inventory does not follow one, and nothing is placed on one.
- **verify:** re-hashes every copy and every root file a Drive object was matched
  to, so a root file changed since the inventory fails the check.
- **outputs:** never inside the root except under `_logs/`, and never through a
  link in the root, however the path reaches it.
- **also:** `bytecheck`, `sums` (`SHA256SUMS`) and `filters`.

`tests/test_drive_consolidate.py` has 202 tests against a fake Drive (one runs on Windows
only). Every safety rule was broken on purpose in turn, and all 144 breaks were
caught. Seven independent reviews (the last in five rounds) and twenty-one Codex reviews
of #534 found two blockers between them, and the last review of each kind found nothing;
the worklog lists every finding and what became of it.

---

## 2026-09-24 — D33: the data estate after the MacBook; Drive becomes a complete second copy (#533, `249f913`)

**Docs** — D33 recorded. The Operator said "yes" after two Codex reviews, all of
whose findings were accepted:
- the MacBook is outside the data estate, and Theta is collected again later;
- one Drive folder, `swe-data/`, is to mirror the desktop root, checked both ways;
- old Drive copies are removed only when proven identical, after the restore
  tests, from a named list;
- the four data branches go only after the history bundle restores from Drive,
  each still at its checked commit.

D31 gets a status line (step 2b abandoned). Also updated:
- `PROJECT_STATE.md` §0 A and B;
- `docs/DATA_INVENTORY.md`: §A steps 2b, 6 and 7, the §C tier rows, §C.1, the 32
  branch-only data versions, and a new §C.3 listing the four Drive areas with
  their ids;
- `docs/DATA_POLICY.md` §3 and §6;
- `docs/deadlines.md`: the Theta subscription row is closed.

**Fixed** — `docs/DATA_INVENTORY.md` §C's Tier R row showed an unrendered
placeholder (`{tot/1e6:.1f} MB`). It now reads 312.8 MB, and its backup column
records the Drive copy.

---

## 2026-09-23 — working structure v4: four roles, marks from commands, the close (D32; #531, `8cf6389`)

**Changed** — the working structure the Operator runs on the ORCA project,
adopted and fitted to this repository. There are now four roles: the Operator;
the pen (Claude Code in a chat); the Executor (Claude Code in the terminal); and
Codex as the read-only second opinion.

- Every session opens with a **mark** filled from commands
  (`scripts/session_open.py`). The pen's mark carries main, docs drift, other
  branches, **the data age** and the nearest deadline.
- The close ("close", and after every merge) writes the records back.
- Execution Prompts open with the run mode and the Operator's confirmed request.
- The Run Summary has twelve headings.

**Added** — `AGENTS.md` (the checklist for Codex, and review guidelines);
`docs/deadlines.md`; `scripts/session_open.py`;
`scripts/check_working_structure.py` (CI: checklist sync, main hash, deadlines,
data frontier, marks, cited paths); the data `frontier` in
`data/DATA_MANIFEST.json`; TESTING's governance scenarios.

**Docs** — `CLAUDE.md` is the checklist (it was a pointer). `OPERATING_MODEL.md`
is v4. `PROJECT_STATE.md` §0 is now the direction (A), the handoff (B) and the
recorded main commit. Also updated: `docs/PROMPTING_STANDARD.md`,
`DECISIONS.md` D32 (with D29 partly superseded), both session-start hooks,
README and FILE_MANIFEST.

## 2026-09-23 — data home: git tracks no market data (D31 step 5; #530, `f1c0066`)

**Changed** — the 87 tracked data files (the served Bloomberg panels, the
broad-pull datasets, the AAPL feature sample and its sidecars, the `data_raw/`
fixtures, the trade-universe snapshot) left the index with `git rm --cached`:
no history rewrite, so every earlier commit still holds them and
`scripts/data_manifest.py materialize` can still read them from the commits the
manifest names. Gate: the desktop's `checked 144 manifest files: 144 ok,
0 missing, 0 mismatched`. After a `git pull` of this change a checkout has no
data; the desktop root holds it. `.gitignore` carries one D31 block (only code,
the manifest and `*.md` docs stay trackable under the data trees).

**Infra** — CI now runs without data, so the `requires_data` tests skip there.
Per-file floors re-measured in the CI form on a checkout without data:
`engine/data_connector.py` 88 → 80 (measured 82.46), `engine/wheel_runner.py`
77 → 74 (76.84); the desktop lane measures them at 90.13 / 79.73 with the data.
New guard: `tests/test_data_manifest.py::test_git_tracks_no_market_data`.

**Fixed** — three tests read the checkout instead of the data root:
`TestDataFrontier.test_real_frontier_ge_expected` (its folder check passed on a
checkout that keeps `data/bloomberg/` for its guide, then failed; now
`requires_data` through `engine.paths`), the option-premium accessor's Theta
larder, and the paper book's real-IBKR-dir isolation proof. The last Windows
CRLF write in `tests/test_data_manifest.py` is bytes now. Thirty-one operator
scripts (the Theta pulls, the yfinance refreshes, the IBKR import and
snapshot, the validation runners, the feature backfill, the Bloomberg pull
and audit scripts) and the trader-500k regression harness resolve their data
paths through `engine.paths` — with
the data out of the checkout they would have read or written the wrong
tree (Codex review, #530).

**Docs** — `DATA_INVENTORY` §A (steps 2, 3, 5 done; step 6's two remaining
preconditions; step 2b from Drive, the data laptop being gone), §B, §C, §C.1
(the ticks' Drive copy); `DATA_POLICY` §1/§3/§6; `PROJECT_STATE`; the Bloomberg
runbook's post-pull tail; `FILE_MANIFEST` (the nine data rows go); D31 status.

## 2026-09-23 — data home: the desktop root verified; the manifest's two gaps closed (D31)

**Merged** — one bullet per merge that landed:
- #527 `fc03b94`: the desktop's report. The root was filled and proved at 99 of 99.
- #528 `ab89a16`: the manifest's two gaps were closed, making 144 rows.
- #529 `67b7134`: the desktop's re-proof at 144, the ticks on Drive, and the Windows test fix.

**Verified** — steps 2–3 ran on the Operator's desktop (#527): the root
`C:\Users\merty\Desktop\swe-data` holds all 99 manifest files, `check` reads
`99 ok, 0 missing, 0 mismatched` (confirmed by an independent three-way byte
audit), the local-only stores moved under it, the engine and the fast lane run
on it with zero `requires_data` skips.

**Fixed** — the desktop's audit found that `check` vouches only for rows the
manifest has, and two gaps behind that. `data/DATA_MANIFEST.json` now has 144
rows (1.74 GB): the 16 tracked `data/features/*/ticker=AAPL/{metadata,stats}.json`
sidecars (untracking them would have dropped the only copies), and
`data_archive/` — every distinct data file at the tip of a non-`main` branch that
no other row carries, 29 files / 313 MB, among them the only MOVE history before
2004 (from 1988), SKEW (from 1990) and JPMVXYG7 (from 1992)
(`docs/DATA_INVENTORY.md` §C.2). `scripts/data_manifest.py`: an archive row names
`git_path`, where `materialize` reads its bytes; the `archive` group;
`data_archive/` is walked by `build` / `--extra` and ignored by git. Two
Windows-only test failures fixed (`write_text` CRLF in the manifest fixture; a
POSIX-only absolute path in the resolver test). New guard: a tracked data file
without a manifest row fails `tests/test_data_manifest.py`.

**Docs** — `DECISIONS.md` D31 status note (step 5 waits for the desktop's
144-file line; step 6 also for a verified full-history bundle of every branch and
Drive copies; new step 2b: the data laptop's stores are not on the desktop);
`docs/DATA_INVENTORY.md` §A/§B/§C/§C.2; `docs/DATA_POLICY.md` §3/§6.

## 2026-09-18 — data home: the desktop data root, the checksum manifest, materialize-from-git (D31, steps 1–4)

**Added** — `engine/paths.py`: one resolver for the three data trees (`data/`,
`data_raw/`, `data_processed/`); `SWE_DATA_ROOT` re-roots them, unset keeps the
CWD-relative behaviour every caller had. `data/DATA_MANIFEST.json`: every dataset
the engine owns — 99 files, 1.43 GB — with size, sha256, dataset group and the
git object it was taken from (`main` @ `69bf3b9`, `deep-history/bloomberg-raw` @
`68a48b2`, `claude/daybot-bloomberg-pull` @ `2abf850`) plus the Drive folder ids.
`scripts/data_manifest.py`: `build` / `check` / `census` / `materialize` (fills a
root from git — creates only what is missing, verifies every byte, never
overwrites). `requires_data` marker + `conftest.py` skip hook for environments
without a data root. Tests: `tests/test_data_paths.py`, `tests/test_data_manifest.py`.

**Changed** — the connector, the consolidated / broad-pull loaders, the feature
store, the pipeline, `engine/data_integration.py`, the IBKR adapter, the paper
book, the regression harness, the Bloomberg loader / extraction module and
16 test modules resolve their data paths through `engine.paths` (the
decision-layer trio untouched; `WheelRunner`'s default is re-rooted by the
connector). The session-start hooks read the root.

**Docs** — `DECISIONS.md` D31 (the ruling, the six-step sequence, the accepted
consequence that CI and sandboxes hold no data); `docs/DATA_POLICY.md` §1/§3/§5/§6
rewritten around the data root (a refresh ends with a manifest commit, never a
data commit — supersedes the ROADMAP C1 "keep tracking" policy); `docs/DATA_INVENTORY.md`
§A–§C location map + the Tier-C Drive backup record salvaged from
`backup/drive-tier-c-2026-07-22`; `OPERATING_MODEL.md` §9.4 step 0;
`README.md`, `TESTING.md`, `PROJECT_STATE.md`. Untracking the data (step 5) and
deleting the data branches (step 6) are separate, held until the desktop
`check` passes.

## 2026-09-17 — local-AI integrations removed (R12); Track F structure cuts (PR #524); R2 becomes a note (D30)

**Deprecated / removed (Track F, Operator ruling "all the cuts except wheel_runner")** —
`advisors/` (10 files) with `GET /api/committee`, the dashboard `committee` action,
`tests/test_advisors.py`, the scorecard tests in `test_infrastructure.py` and the
committee section of `test_audit_viii_e2e.py`; `ml/` + `models/` with the
orchestrator's calibration stage, the DriftDetector tests and the `SWE_MODELS_DIR`
convention; `studies/premium_correction/` + its test (findings doc kept);
`src/backtest/wheel_backtest.py` + its test; `engine/regime_detector.py`,
`engine/signal_context.py`, `engine/signals.py`, `engine/portfolio_intelligence.py`,
`engine/dependency_check.py` + their tests and `engine/__init__.py` re-exports;
`engine/mcp_client.py`, the `MCPChartProvider` family in `engine/tradingview_bridge.py`,
`SWE_USE_MCP_CHART`, `tests/test_mcp_client.py` and the MCP tests in
`test_tv_dossier.py` / `test_dossier_invariant.py`; the `tradingview/` analyst
workspace (`CLAUDE.md`, `OVERVIEW.md`, the CDP launchers, the placeholders).

**Changed** — `src/features/` → `engine/features/` and `src/data/schemas.py` →
`data/schemas.py` with every importer repointed (`src/` is gone from the tree,
`pyproject.toml` and CI; D2 update). `engine/candidate_dossier.py` R2: a missing
or errored chart is a note, R3/R4 are skipped and the ladder continues to R5–R11
(D30; the `chart_context_missing` reason is retired). `build_default_provider` is
filesystem-first with optional Playwright. `main` stays unprotected (D29 ruling 13).

**Docs** — PR #523 merged (docs → `archive/` by vintage); `PROJECT_STATE.md` §3
narrative and the superseded news campaign doc archived under `archive/2026-09/`;
`FILE_MANIFEST.md` row-length policy; `docs/TRADINGVIEW_INTEGRATION.md` rewritten as
the single-role bridge guide (MCP contract archived); registries, READMEs,
`OPERATING_MODEL.md` §5/§7 (no protection) and §9.1/§9.2 updated; D30 added, D12/D13
superseded; `docs/TESTED_SURFACE_MAP.md` regenerated.

Earlier the same day:

**Deprecated / removed** — `local_agent/` (experimental browser agent: 29 files,
8,273 lines; Streamlit UI, ChromaDB memory, MCP server, its own tests);
`engine/trade_memo.py` (Ollama-driven memo generator) with `GET /api/memo`,
`GET /api/summary`, `GET /api/ollama_status` and `tests/test_trade_memo_ci.py`;
the dashboard's Ollama research chat (`/api/chat` route, chat panel, RESEARCH
command, "AI ONLINE/OFFLINE" status indicator, `chatSessions` / `messages`
tables) and the `ai`, `@ai-sdk/openai-compatible`, `ollama-ai-provider`
packages. Coverage omit list, `.env.example` (root and dashboard), READMEs,
MODULE_INDEX, TESTING, FILE_MANIFEST, REPO_MAP and OPERATING_MODEL §9.1
updated.

**Docs** — `DECISIONS.md` D29 addendum (answers 8–12: subscriptions deferred,
delta deferred, exit evaluator advisory, API prose, local-AI removal);
`docs/RESTART_PLAN_2026-09-16.md` re-ordered (Track F structure pass first,
Track A parked) with a new §7a candidate table; `ROADMAP.md` and
`PROJECT_STATE.md` §0 updated.

---

## 2026-09-16 — Operating Model v3 (one protocol), news stacks removed, restart rulings recorded

**Docs** — `OPERATING_MODEL.md` v3: the single working scheme (two equal
Strategists, Claude Code + Codex; main Executor Claude Code in VS Code; §3.1
Operator-away mode; writer/checker split; branch-protected `main`; §9.5
concurrency by declaration; allocator/board/cards/`Sn` retired). New
`docs/PROMPTING_STANDARD.md` (sharpening gate, Execution Prompt template,
short-form Run Summary on the PR, Claude Code/Codex parity). New
`docs/RESTART_PLAN_2026-09-16.md` (rulings → tracks A–E as Execution Prompts).
`DECISIONS.md` D29 records the rulings; D3/D18 carry update notes; `ROADMAP.md`
open-work table re-cut; `PROJECT_STATE.md` §0 addendum.

**Deprecated / removed** (Operator ruling R6) — `financial_news/` (34 files),
`news_pipeline/` (28), `morning_run.py`, `engine/news_sentiment.py`,
`scripts/pull_news_sentiment.py`, the `GET /api/news` + `POST /api/news/ingest`
endpoints and their in-memory buffer, the `use_news_sentiment` ranker parameter
and the `news_multiplier` / `news_sentiment` / `news_n_articles` row fields
(`combined_regime_mult` is now hmm × skew × credit), the news step of
`scripts/pull_all.py`, the news stage of `scripts/orchestrate.py`, nine news
test files (`test_financial_news`, `test_news_processing`, `test_news_pipeline`,
`test_news_sentiment`, `test_news_severance`, `test_adversarial_news`,
`test_recovery_{checkpoints,fallbacks,health}`) and the news-pipeline tests
inside `test_infrastructure.py`; `pyproject.toml` / `ci.yml` scopes trimmed.
Dashboard: the `(main)` news route group (10 files), nine news-only API routes, 14 news services, the news panel, the nav and the news cron boot hook are deleted (36 files); 18 files trimmed (terminal page/status bar/command line, shared types, the Drizzle schema down to `marketSnapshots` / `watchlists` / `events` / `chatSessions` / `messages`, `/api/watchlist` without the alert threshold, README, `.env.example`); `rss-parser`, `node-cron` and `@types/node-cron` uninstalled. Three pages remain: `/cockpit`, `/portfolio`, `/terminal`. `npx next build` and `npx eslint src` exit 0. Archived
old-protocol docs (`archive/2026-06/Claude_Prompting_Master_Guide.md`,
`archive/2026-06/SESSION_HANDOFF.md`) deleted.

**Infra** — session-start hooks print the v3 protocol reminder instead of the
board banner (no `gh issue view 113`); `.codex/hooks.json` uses a relative
path; PR template lane-claim block gains a `campaign:` line and drops the board
link.

---

## 2026-09-11 — restart brief after the summer break + reconciliation of 27 unrecorded merges

**Docs** — `docs/RESTART_BRIEF_2026-09-11.md` (branch
`claude/project-restart-ai-agents-kot5jr`): a two-part re-onboarding brief for
the Operator — Part 1 the product (decision path, models, data state, operator
surfaces, verified/refuted/open evidence, where work stopped, queue), Part 2 the
working schema (OPERATING_MODEL.md as written vs. as practised on #113 / #493 /
#494 / #517, drift table, remote-session assumptions, ranked proposals, Operator
decisions). Evidence basis: 8 specialist readers + 8 adversarial verifiers +
2 completeness critics over `origin/main` @ `ec1c5c5`, plus a sandbox runtime
check (provider `MarketDataConnector`; 5-ticker EV smoke 4 rows + 1 event-gate
drop; launch-blocker subset 118 passed; 3,720 tests collected). Worklog:
`docs/worklog/restart-2026-09-11-*.md`. `PROJECT_STATE.md` header refreshed with a
dated restart section; no code, data, or decision-layer change.

**Reconciliation** — the following merges landed between the 2026-07-08 section
above and the break, and had no CHANGELOG line (titles from `git log`; per-PR
detail in the PR bodies and, where one exists, the worklog fragment):

- 2026-07-12 `5e8fecf` docs(audit): record operator decisions closing the D28 parked list (#492)
- 2026-07-15 — the codebase weakness-audit fix wave (issues #493 / #494; register `docs/CODEBASE_AUDIT_2026-07-15.md`, proposals `docs/CODEBASE_AUDIT_2026-07-15_PROPOSALS.md`):
  `606af35` fix(api): exact-host CORS origin match (#495) ·
  `baf7002` fix(risk): correct gamma-dollars convexity scaling, drop erroneous /100 (#496) ·
  `98d1eeb` fix(rates): explicit fallback for get_current_risk_free_rate (#497) ·
  `82074cb` fix(stress): Student-t variance scaling + per-day theta (#498) ·
  `e8328ad` fix(rolls): remove phantom entry commission from roll-suggester hold_ev (#499) ·
  `6d881e3` fix(runner): log resolved SWE_DATA_PROVIDER, warn on unknown value (#500) ·
  `c981f63` fix(runner,dossier): emit + read real contract count so soft-warns size correctly (#501, trio) ·
  `55904d0` fix(runner): thread point-in-time as_of into CC + strangle carry-q fundamentals (#502, trio) ·
  `226933e` fix(dossier): activate R6 dealer/regime downgrade wiring in EnginePhaseReviewer (#503, trio)
- 2026-07-17/18 — dashboard: `c39ff0c` feat(dashboard): Trades tab with full IBKR trade history (#504) ·
  `51e80b6` fix(dashboard): Portfolio Value shows deposit-adjusted history, TWR (#505) ·
  `d4431a4` docs(dashboard): correct Portfolio Value inception (#506)
- 2026-07-21 — audit follow-ups (CMD-numbered on #494): `cf4b9fa` fix(data-pull): fail loudly on dropped chunk + advance stale end_date (#508) ·
  `92c9902` fix(engine-api): surface tv_scan ranker errors + independent candidate param parse (#509) ·
  `2a4d395` fix(portfolio-tracker): atomic export_to_json (#510) ·
  `3caa823` test(survivorship): ungated CI coverage for terminal_spot + pit_universe (#511) ·
  `444d672` docs(audit): survivorship-delta backtest — ~60% of pinned NAV edge is survivor bias (#512) ·
  `2f2c3a2` fix(stress-testing): t-dist variance, per-name delta$, per-position rate (#513) ·
  `90891cc` fix(safety): non-finite-EV authority guard + D17 dossier held-book schema (#514) ·
  `ef7103b` docs(data): source-verified data-sufficiency review (#515) ·
  `1b328a3` test(held-findings): F1/F3/F4 xfail(strict) repros + fix designs (#516) ·
  `c75192e` feat(validation): V1–V6 validation-phase harnesses + findings (#518) ·
  `93478ef` docs(audit): 2026-07-15 weakness-audit register + pre-registered proposals (#519)
- 2026-07-28 — `3cdc0dc` docs(trader500k): $500k engine-reliability campaign, 11 windows + rail re-runs (#520) ·
  `d7e7553` docs(trader500k): traceability closure (#521) ·
  `ec1c5c5` docs(operating-model): consolidate governance into OPERATING_MODEL.md; CLAUDE.md becomes loader (#522)

**Open at the break (not merged):** PR #523 docs(structure) — classify 108 docs,
archive 20 (CI green 2026-07-29); draft PR #507 — migrate Bloomberg data off
GitHub to Google Drive (CI red by design until the `GDRIVE_SA_JSON` secret exists).

---

## 2026-07-08 — repository efficiency audit (D28): dead-code retirement + doc truth-pass

Four review-gated PRs (each squash-merged after the full `-m "not
backtest_regression"` suite went green) from a folder-by-folder, evidence-based
audit run under *observe accurately, dispose conservatively*. Full record + the
carried-forward parked list: `DECISIONS.md` D28.

- **Docs** — #487 (`93923a1`): doc/comment truth-pass — MODULE_INDEX dormancy
  fixes, 6 dated docs refreshed (the §5 lane-claim CI contract preserved),
  GOVERNANCE solo-trim, `THETA_PULL_SESSION_NOTES` folded into `THETA_USAGE.md`
  §20, `TESTED_SURFACE_MAP` regenerated. #488 (`f391b62`): three trio
  docstring/comment truth-fixes (lane-claimed).
- **Changed** — Batch C: retired `tests/test_new_modules.py` (Taleb + committee
  review/post-mortem coverage folded into `tests/test_advisors.py`; the
  duplicated cases dropped), removed two bare-pass no-op tests, added a
  parametric `make_gbm_ohlcv` conftest helper, dropped two zero-consumer fixtures.
- **Deprecated** — Batch D: nine verified-dead retirements —
  `engine/observability.py`, `engine/earnings_drift.py`,
  `data/feature_provenance.py`, `dashboard/web_vitals.py`,
  `data/bloomberg/sp500_iv_history.csv`, five `dashboard/public/*.svg` scaffold
  icons, `news_pipeline/browser_agents/grok_agent.py`,
  `local_agent/utils/efficiency.py`, `src/data/validators.py` — each with its
  FILE_MANIFEST / MODULE_INDEX / TESTING rows removed in the same commit.

---

## 2026-07-06 — Forward paper-trading book (simulated wheel loop)

**Added** — `engine/paper_book.py` + `scripts/run_paper_book.py` +
`tests/test_paper_book.py` (21 tests). Stands up the "simulation world": a
simulated wheel book the **real** engine ranks and manages day-by-day,
accumulating a live equity curve with **zero money at risk**, plus a continuous
calibration accumulator and SIM-only dashboard API slices. `seed` reuses the
caps-off, PIT-correct `_common.run_backtest` for a `backfill` (in-sample-ish)
curve; the idempotent daily `forward` append re-ranks `as_of` (clamped to the
data frontier) through the real ranker and opens up to N EV>0 positions on a
**caps-armed** `make_live_book_tracker` (R9 sector + R10 single-name), settling
due trades and appending exactly one genuinely-out-of-sample `forward` point.
The MC equity bands reuse `engine/sim_portfolio.py` (#483); the calibration
accumulator reuses `wilson`/`reliability` from `scripts/ibkr_ev_calibration`
(byte-match pinned). **Reporting-only and off the §2 decision path**:
`engine/paper_book.py` never imports the trio (AST-guarded), consumes ranker
output and never ranks, never mutates `ev_dollars`/`ev_raw`/`prob_profit`/a
verdict. All artifacts persist to the gitignored SIM namespace
(`$SWE_SIM_DATA_DIR` / `data_processed/sim/`), **never** `data_processed/ibkr/`
(Dashboard terminal, §6). New engine API slices
`/api/portfolio/{papertrade,montecarlo,calibration}` serve the SIM data
(`source: "simulated"`); the real-portfolio slices are byte-identical. Honesty
guards (synthetic BSM fills, backfill-vs-forward boundary, W3 top-bin
over-confidence, E1/E3/E5/D19/D21) carried on every report + the panel.
Frontend `(terminal)/paper/page.tsx` handed off to the Dashboard terminal
(`docs/PAPER_TRADING_PANEL_HANDOFF.md`). Runbook:
`docs/PAPER_TRADING_RUNBOOK.md`. Branch `claude/paper-trading-sim`, stacked on
#483. (SHA at merge.)

---

## 2026-07-06 — parameter-OOS validation gate (E5), review-only

`Added` — a committed, snapshot-locked **parameter-OOS** gate
(`backtests/parameter_oos.py`, `scripts/run_parameter_oos.py`,
`tests/test_parameter_oos.py`, `backtests/regression/snapshots/param_oos_regime_24t.json`,
`tests/fixtures/param_oos/rank_table_24t.csv`, `docs/PARAMETER_OOS.md`). Measures
how much of the reported rank edge survives **out-of-parameter** — the E5 gap
that S35 (out-of-*window*) does not close. One production ranker pass captures a
per-row rank table with `ev_raw`/`hmm_regime` diagnostics; the regime overlay is
then re-selected offline on a leakage-certified train/holdout split.
**Finding:** re-fitting the regime overlay on train manufactures ρ +0.11 that
collapses to +0.02 out-of-parameter (optimism gap +0.096; train-optimal weights
invert the shipped prior), and 24-name rank-ρ is unstable out-of-window (per-fold
−0.14..+0.12, pooled ≈0) — consistent with E1/E5/i9. Reporting-only, off the §2
decision path; **no production parameter default changed** and the decision-layer
trio is untouched (a re-selected value differing from shipped is a *finding*, not
a change to ship).

---

## 2026-07-06 — parameter-OOS 100-name replication (daily), review-only

`Added` — replicates the #484 parameter-OOS rank test on `UNIVERSE_100` at daily
cadence (`scripts/run_parameter_oos_100t.py`, `tests/test_parameter_oos_100t.py`,
`backtests/regression/snapshots/param_oos_regime_100t.json`,
`tests/fixtures/param_oos/rank_table_100t.csv`, new functions in
`backtests/parameter_oos.py`, `docs/PARAMETER_OOS.md` §7). **Finding: the 24-name null does
NOT blanket-generalize.** Across *all* ~48 candidates/day the pooled ρ ≈ 0
(holdout −0.077), but the tradeable **top tier** carries a real, out-of-window
rank edge that survives: HOLDOUT top-15 ρ **+0.371** (moving-block CI95 [0.25,
0.49], excludes zero), top-5 +0.597 — **stable out-of-sample** (train top-15
+0.354; CIs overlap heavily → no decay, and *not* an improvement),
**breadth** (leave-one-out [0.35, 0.40] across 97 names, drop-BKNG a no-op), and
located in the parameter-light core `ev_raw` (+0.378 ≈ ev_dollars) so it is robust
to the E5 overlay surface. Reproduces S34 exactly at top-15 (+0.316 vs 0.313); the
edge decays monotonically to ≈0 across the full menu, which is why the 24-name
all-candidate measurement (#484) read null. Adds the independence correction daily
sampling demands: per-date **cross-sectional** ρ + a **moving-block bootstrap**
(resamples ~25-date blocks, never rows) for every CI — no naive z on the inflated
~63k pooled N. Plus the S34 reconciliation and E3 BKNG-drop / leave-one-name-out.
Reporting-only, off §2; **no engine default changed**, trio + all `engine/`
untouched. Reuses the #484 harness verbatim (shared analysis code → directly
comparable).

---

## 2026-07-05 — Distributional MC forward simulated-portfolio track

**Added** — `engine/sim_portfolio.py` + `scripts/run_forward_sim.py` +
`tests/test_sim_portfolio.py` (16 tests). Wires the previously-dormant Monte
Carlo (`monte_carlo.BlockBootstrap`) + copula (`portfolio_copula`) machinery
into a live distributional view of a WheelTracker forward book: a p5–p95
equity fan, terminal-return + drawdown distributions, and a correlation-to-1
copula tail — reconciled against the deterministic backtest NAV (median gap
1.92% on 2024, 0.62% out-of-window on the 2022 bear). **Reporting-only and
off the §2 decision path**: the module never imports the trio (AST-guarded),
every output is labelled `model` vs `engine-measured`, and the copula tail is
`feeds_ev=False` — it never touches `ev_dollars`, a verdict, or the R7/R8 gate
thresholds. Simulated artifacts persist to the gitignored SIM namespace
(`$SWE_SIM_DATA_DIR` / `data_processed/sim/`), never to real IBKR data. Trio
untouched; dashboard view deferred to coordinate with the Dashboard terminal.
Worklog: `docs/worklog/mc-forward-sim-distributional-mc-forward-simulated-portfolio-tr.md`.

---

## 2026-06-23 — #372 R9 sector cap → real GICS (E-trio, supervised)

The first (E)-trio fix (`docs/PHASE1_E_TRIO_EXECUTION_SPEC.md` §1; branch
`claude/e-trio-372-sector-gics`). Routes the R9 sector cap + the ranker
`sector` column off the static `DEFAULT_SECTOR_MAP` onto the real
`gics_sector_name` the connector already serves, so the gate aggregates by —
and the trader sees — true GICS sectors. EV-moving on the S34
portfolio-context snapshot; re-baseline-coupled (absorbed by the single
Phase R re-pin). Held for §2 review.

### Fixed
- `engine/risk_manager.py` — new `GICS_11` constant + `resolve_sector`
  (GICS-11 primary → `DEFAULT_SECTOR_MAP` fallback → counted `"Unknown"`) +
  `build_gics_sector_map` (per-run `{symbol: sector}` from the connector;
  the `"Unknown"` count is logged, not swallowed).
- Ranker `sector` column (`engine/wheel_runner.py` puts / CCs / strangles)
  now resolves real GICS, matching the bucket the gate aggregates by.
- R9 soft-warn (`engine/candidate_dossier.py`) + the tracker hard gate
  (`engine/wheel_tracker.py`) + the IBKR adapter
  (`engine/ibkr_portfolio_adapter.py`) aggregate `check_sector_cap` by real
  GICS via the existing `sector_map=` param (new optional
  `PortfolioContext.sector_map`); no gate-signature change. Downgrade-only
  and no-`EVEngine.evaluate`-bypass invariants intact.

### Tests
- Flipped the #372 acceptance scaffold
  (`tests/test_broad_pull_wiring_xfail.py::test_r9_sector_grouping_uses_real_gics`;
  `xfail` dropped → live), the W17 characterization
  (`tests/test_data_integrity_bloomberg.py`), and the ranker-transparency pin
  to assert GICS-primary; added `resolve_sector` / `build_gics_sector_map`
  units in `tests/test_risk_manager.py`.

## 2026-06-22 — Phase 0B broad-pull loaders (additive, dormant)

The §2-safe plumbing slice of the wiring campaign (`docs/WIRING_CAMPAIGN.md`
Phase 0B; branch `claude/phase0b-broad-pull-loaders-2026-06-22`). Makes the
broad-pull data *loadable* but wires it into **no** consumer — anything that
moves `EVEngine.evaluate` (Phase 1-3) is supervised, re-baseline-coupled, and
out of scope here.

### Added
- `data/broad_pull_loaders.py` — `BroadPullLoader`, read-only loaders for the
  27 net-new broad-pull datasets (gz handling, float32 downcast, logged
  winsorization of the manifest's outlier-flagged columns, lazy per-ticker
  access via normalized symbols). Dormant: not imported by the decision trio,
  any risk gate/reviewer, or `ConsolidatedBloombergLoader.load_all`.
- `data/bloomberg/broad_pull/` — the 27 net-new datasets integrated to their
  connector-read location (byte-identical to `staging/` on the broad-pull
  branch; the 0A frontier-refresh tails are deliberately excluded as EV-moving).
- `tests/test_broad_pull_loaders.py` — 53 tests: synthetic units for the loader
  logic + real-data tests pinning every dataset to the byte-verified manifest,
  plus a structural guard that no decision-path module consumes the loader.

### Docs
- `docs/DATA_INVENTORY.md` §6 is the byte census; `FILE_MANIFEST.md` +
  `docs/worklog/` updated. Coverage-omit adds the new loader (D10: research-tier
  ETL off the decision path).

## 2026-06-09 — D27 repository restructure for agent navigability

Full-repo structural pass (`DECISIONS.md` D27;
`docs/worklog/d27-repo-restructure-for-agent-navigability.md` is the task
record). Every folder read; changes were truth-restoration, not relocation.

### Docs
- Root index docs reconciled to the 2026-06 state; ROADMAP gained the
  "Open work" router; `.env.example` rewritten around the verified-real
  env surface; three superseded docs archived to `archive/2026-06/`;
  four doc status banners truth-synced (the IBKR design doc had claimed
  "none adopted" while D24/D26 shipped); REPO_MAP + verification-artifacts
  router bugs fixed; data-doc cluster gained reading-order headers.
- TESTING.md taxonomy completed 55 → 144 test files (five new sections);
  README's launch-blocker command regained `test_r11_elevated_vol.py`.
- MODULE_INDEX truth pass: the stale `engine/__init__.py` section (A3
  shipped), four engine dormancy reclassifications, `config/` + `utils/`
  status notes.

### Added
- `tests/test_testing_md_taxonomy.py` — two-way taxonomy gate (suite ⊆
  TESTING.md; literal taxonomy paths exist), the manifest-gate pattern
  applied to the test map.

### Changed
- `audit.py` → `scripts/audit_api_smoke.py` (git mv; nine refs updated;
  D14's rejected-alternative annotated — its lint-debt reason dissolved
  with Track F).

### Infra
- Four `.gitkeep`s removed from populated dirs (closes parked ROADMAP C3);
  empty-by-design placeholders retained.

---

## 2026-06 (early) — W-series verification campaign + IBKR live book + data refresh R1

~58 commits, 2026-06-03 → 2026-06-09 (PRs #317–#394). Four themes.

### Added
- **IBKR read-only live-book surface (D24 + D26).** `engine/ibkr_portfolio_adapter.py`
  + six `GET /api/portfolio/*` endpoints + the `/portfolio` Next.js viewer
  (**#344**); real IBKR history import + exact-fill wheel ledger (**#359**);
  PIT EV calibration vs the operator's real CSPs (**#362**); live morning
  refresh via cloud transform + headless Gateway puller (**#368**); flat
  per-leg positions (**#390**); unified Cockpit/Terminal design + honest KPI
  provenance (**#391**). Runbook: `docs/DASHBOARD_TERMINAL.md` (**#388**).
- **Armed production rank→book entry path.** `WheelRunner.consume_into_live_book`
  builds its tracker via `make_live_book_tracker` (R9 sector + R10 single-name
  caps ON), closing the "canonical armed constructor has zero non-test callers"
  gap from the 2026-06-01 reliability sweep (**#343**). R9/R10 also wired onto
  `GET /api/concentration_preview` (**#351**).
- **prob_profit small-sample honesty** — Wilson CI + `n_scenarios`, tier-gated
  to the IID forward path (**#317**), rendered in the cockpit (**#318**).
- Defensive (debit) rolls surfaced on `suggest_rolls` / `suggest_call_rolls` (**#342**).
- Deep-read assembly + survivorship harness, default-OFF (**#335**).

### Changed
- **Bloomberg data refresh R1** — 16 monolith CSVs refreshed + S27/S32/S34/S35
  snapshots re-baselined (**#338**); backtest-regression fingerprint now pins
  vol_iv + treasury SHAs (**#334**) and the **full connector input set**
  (`connector_data_sha256`, **#346**) so any data drift fails fast in the
  per-PR lane.

### Fixed
- `wheel_runner` credit_rating dead-read — reads the `sp_rating` key (**#333**).
- `data_connector` gates implausible vol_iv IV at the source — sub-3% floor +
  monolith sentinel (**#363**); deep-IV `134217.7` sentinel nulled on the
  assembled vol_iv read (**#336**).
- `mcp_client` classifies a live CDP-down `tv`-CLI error as `mcp_unavailable` (**#341**).
- Dashboard: `/terminal` per-panel crash isolation (**#349**), recharts
  first-paint + a11y fixes (**#352**), in-app ChartPanel handed off to
  TradingView (**#350**), honest disabled state on the unwired Ask bar (**#348**).

### Tests — the W-series campaign (W10–W67)
Two-phase data + engine audit (**#353** discovery → **#358** integrity suites),
then eight data-test PRs (**#370–#379**: IV-surface coverage, EV sign controls,
fundamentals/GICS, OHLCV/dividends hygiene, credit ladder, covered-call
real-data coverage, realism-at-scale + VIX-R11, cross-file date consistency)
and six quant-invariant PRs (**#383–#394**: forward-distribution cascade,
tail-risk/copula/stress, HMM regime multiplier, skew dynamics,
dealer-positioning clamp, binomial Greek units, reviewer R3/R5 boundaries).
Register: `docs/DATA_TEST_AUDIT_2026-06-09.md` (**#380**). Plus an
environment-invariant preflight guard (**#364**).

### Docs
- Data layer: activation roadmap + deep-read/survivorship design (**#332**),
  verified `docs/DATA_INVENTORY.md`, `docs/DATA_ACQUISITION_ROADMAP.md`,
  `docs/BLOOMBERG_PULL_LIST.md`, CASY backfill spec (**#347**), fresh lab-box
  bring-up (`docs/FRESH_LAB_BOX_SETUP.md`, **#345**).
- **`docs/NEXT_DATA_SESSION_RUNBOOK.md` (#381)** — the single authoritative
  re-baseline-session runbook (data queue + three (E) fixes + re-baseline).
- `TESTING.md` flags the bare-`pytest tests/` backtest_regression slow-lane
  trap (**#367**).

---

## 2026-05-30 — full-codebase code-review remediation (branch `claude/code-review-fixes`)

A multi-agent read-only review of the whole repo, then a fix pass on `main` for
the findings verified to be live on `main` (15 findings were already fixed on
main and skipped). Full detail + the verified-findings ledger:
`archive/2026-05/CODE_REVIEW_2026-05-30.md`. Decisions: **D20** (treasury rate is percent →
÷100 unconditionally) shipped; **D19** (EV nets expected exit costs) and **D21**
(forward-distribution horizon calendar/trading-day mismatch) are confirmed +
fix-ready but **DEFERRED** — both change the EV-authority output and trip the
byte-identical-to-main baselines, so they land together in a coordinated backtest
+ calibration re-baseline rather than in this bug sweep.

### Fixed (EV decision path)
- Risk-free rate accessors (`data_connector`, `data_integration`) divide the
  percent treasury value by 100 unconditionally; the old `>1` heuristic mis-read
  every sub-1% rate (the 2011-2022 ZIRP era) 100× too high. **D20**. (Only the
  sub-1% ZIRP era is affected, so 2026-dated baselines are unchanged.)
- `dealer_positioning.analyze` anchors time-to-expiry to `as_of` (was wall-clock
  `now()` → collapsed in backtests); `theta_connector.get_vol_risk_premium`
  normalizes IV percent→decimal; `regime_hmm.fit` refuses degenerate input.

### Fixed (off path: trackers, risk, validation, dashboard, scripts)
- `portfolio_tracker` partial option close (P&L on closed qty only) +
  cash-flow-adjusted risk metrics/drawdown; `risk_manager` VaR vega ×100;
  `stress_testing` IV-shock now in the full repricing; `payoff_engine` CSP EV
  downside-aware; `engine_api` committee `p_otm`/`p_profit`; `model_validation`
  LSM tier kwargs (was dead); `news_sentiment` tz-aware compare; dashboard IV
  ×100 display; theta-puller `PerEndpointFailure` handling; iv-surface ticker
  filter; `pull_earnings_yf` merge-on-partial-fetch.

### Fixed (hardening)
- NaN/inf and edge guards across `ev_engine`, `realized_vol`, `contracts`,
  `regime_detector`, `dealer_positioning`.

### Deferred (confirmed + fix-ready, not shipped — bundle into one re-baseline)
Both change the EV-authority output and trip the team's byte-identical-to-main
backtest baselines, so they are documented and ready but not shipped in this bug
sweep; apply them together with a backtest + prob_profit re-baseline.
- **D19** EV omits the expected exit-leg transaction cost (~$1-4/contract, EV
  mildly overstated). Fix authored; does NOT touch prob_profit. The exact site is
  marked with a DEFERRED note in `ev_engine.evaluate`.
- **D21** forward-distribution horizon calendar/trading-day mismatch. Fix-ready
  (`calendar_days_to_trading_bars`), but applying it shifts every EV/prob_profit
  value (e.g. prob_profit 0.833→0.886) and would de-calibrate the published
  prob_profit matrix + all backtest snapshots. Left as a documented, unit-tested
  helper the orchestrator does not yet call.

### Docs
- Reconciled `GREEKS_UNIT_CONTRACT` (vega finite-diff example), `MODEL_CARDS`
  (parametric-VaR formula, live regime models), `MODULE_INDEX` (5 RV estimators),
  and code docstrings (`ev_engine` omega cap, `dealer_positioning` no-rescue
  mechanism, `pull_earnings_yf` gate claim) with the actual code.

---

## 2026-05-30 — merge-prep cycle: news-architecture redesign PRs 1–3 + MP-D + S42 close

The 2026-05-30 "merge-prep" parallel-session cycle landed five PRs onto
`main` (board #113). Decision-log entry for the news work: **D18**.
Headline reframing: **verbal news** (qualitative narrative) is severed
from the EV path (operator-only); **numbered news** (earnings dates,
fundamentals, macro) replaces it as separate structured layers.

### Added
- `EVResult` gains `pnl_p25 / pnl_p50 / pnl_p75` — raw P&L distribution
  percentiles (pre regime/dealer multipliers), surfaced through the
  ranker row and `/api/candidates`. Operator framing shifts from a point
  estimate to a distribution. **PR #248** (`tests/test_ev_engine_percentiles.py`).
- `EDGARAdapter.recent_8k_filings / earnings_history / project_next_earnings`
  — PIT-correct earnings-release history + projection from SEC EDGAR
  Form 8-K Item 2.02; drop-in compatible with
  `MarketDataConnector.get_next_earnings`. Integration into the EV path
  deferred to a follow-up. **PR #251** (+22 tests; `docs/EDGAR_EARNINGS.md`).
- `scripts/pull_edgar_earnings.py` — CLI puller for the EDGAR earnings
  store (append-only, `--refresh` merges with the prior parquet). **PR #251**.

### Changed
- **D18: verbal news severed from the EV decision path.**
  `engine/news_sentiment.py::sentiment_multiplier` is now a constant-1.0
  stub. `get_ticker_sentiment` is preserved so the dashboard, the row
  dict (`news_sentiment` / `news_n_articles`), and the morning brief
  still surface the underlying score for operator transparency. **PR #249**
  (`tests/test_news_severance.py` added; `TestSentimentMultiplier` +
  `test_multiplier_is_pit` rewritten).
- `MODULE_INDEX.md`, `PROJECT_STATE.md`, `README.md`, `AGENTS.md`,
  `ROADMAP.md`, `FILE_MANIFEST.md`, `scripts/pull_news_sentiment.py`
  aligned with the D18 severance (Major-Session cycle-close reconciliation;
  folds the descriptive-doc sweep originally drafted as PR #252).

### Fixed
- **MP-D / D9 follow-up:** `VolatilitySurface.get_iv` / `get_skew`'s three
  internal `return 0.20` missing-data fallbacks now `raise
  SurfaceDataUnavailable`, extending the fail-loud contract #286 set on
  the public surface down into the surface object's own methods. **MP-D**
  (squash `a77d61d`; `tests/test_iv_surface_failloud.py` +6).
- **S42 Findings #1–4 (dossier defensive guards):** drop the `or 1`
  truthy fallback on `contracts` in R9/R10; new `_filter_bsm_safe_positions`
  skips rows that would crash BSM (`strike<=0` / `contracts<=0` / missing
  symbol) in `check_var` + `check_stress_scenario`; `SectorExposureManager`
  uses defensive `.get()`. §2-preserved (defensive only; reviewers stay
  downgrade-only). **PR #275** (`tests/test_dossier_r9_r10_audit.py`
  updated; `TestFilterBSMSafePositions` +15).

### Docs
- `docs/NEWS_REDESIGN_CAMPAIGN.md` (PR #250, prior) is the canonical
  campaign state; PRs 4–9 (quality score / R9 reviewer / FRED
  `credit_mult` / backtest re-baseline / dashboard panes / override log)
  are not started.

---

## 2026-05 (late) — Open-question closures: A2 (iv_surface) + C1 (CSV tracking)

### Added
- **A2 — SVI iv_surface tooling wired in, fail-loud** (ROADMAP A2 / `DECISIONS.md`
  D9). `engine/volatility_surface.py` gains `SurfaceDataUnavailable` +
  `require_surface()`; the previously-dormant SVI calibrator now has a first
  production caller, `scripts/diagnose_iv_surface.py` (operator diagnostic —
  per-expiry skew / term-structure, **exits non-zero** on any uncovered ticker,
  never a fabricated flat IV). `create_constant_surface` stays the only opt-in
  flat surface. Pinned by `tests/test_iv_surface_failloud.py`.

### Decided
- **C1 — bloomberg yfinance CSVs: keep tracking as data commits** (ROADMAP C1).
  The point-in-time "what data did we run on?" audit trail outweighs the
  commit-per-refresh history noise; zero migration. Recorded in
  `docs/DATA_POLICY.md` §5.

## 2026-05 (late) — Repo-efficiency + coordination cycle

### Added — coordination overhaul + documentation redesign (PR `#285`)
- **Coordination: Major-Session task-card model + decision-layer CI gate.**
  `docs/PARALLEL_SESSIONS.md` rewritten — a single persistent Major Session
  allocates **disjoint task cards** (one per terminal), so two terminals can't
  be handed the same file (duplicate self-selected work, e.g. the `select_book`
  #107/#109 double-build, is designed out). New `scripts/check_lane_claim.py`
  + the `decision-layer-claim` CI job fail any PR that edits the decision-layer
  trio without a `lane-claim` block, replacing the manual "checked the board"
  prose. New `.github/pull_request_template.md`. Extends `DECISIONS.md` D15.
- **Docs: per-task worklog fragments replace the 490 KB ledger monolith.**
  `docs/USAGE_TEST_LEDGER.md` (8,600 lines / 42 `Sn`) split **verbatim** into
  `docs/worklog/*.md` fragments; monolith frozen to a banner + scenario→fragment
  map. New `scripts/gen_worklog_index.py` generates `docs/worklog/INDEX.md`
  (CI-checked via `--check`) over the fragments + the dated reports indexed
  **in place** (243 inbound refs ⇒ not moved), retiring the hand-maintained
  `VERIFICATION_INDEX`. `scripts/new_worklog.py` scaffolds a fragment. Each task
  now writes its own file — no shared "magnet" doc to collide on. Extends
  `DECISIONS.md` D14.

### Changed
- **Coordination contract hardened** (PR `#282`). `docs/PARALLEL_SESSIONS.md`
  rule 7: `Sn` / `D`-numbers are allocated at MERGE (serialised), not at
  work-start — kills the parallel-counter race (three `Sn` collisions on
  2026-05-28). New rule 8: one `FILE_MANIFEST.md` owner per cycle; the later
  branch rebases, never `checkout --theirs`.

### Added
- **`docs/TESTED_SURFACE_MAP.md` + CI coverage artifact** (PR `#281`). One
  file answers "what's covered" (per-module map + top-N gap ranking,
  generated from `coverage.json`, which is now gitignored and uploaded by CI
  as an artifact rather than committed).
- **`scripts/sync_manifest.py`** (PR `#279`). `--fix` appends missing
  `FILE_MANIFEST.md` rows; closed four pre-existing manifest gaps.
- **Conflict-marker CI guard** (PR `#283`). `scripts/check_manifest_coverage.py`
  now fails on committed `<<<<<<<` / `=======` / `>>>>>>>` markers in any
  tracked `.md` (plus a 16-test unit suite) — catches the rebase trap
  automatically instead of by luck.

### Docs
- **Verification corpus consolidated** (PR `#280`). 12 dated review snapshots
  archived to `archive/2026-05/`; `docs/VERIFICATION_INDEX_2026-05-28.md` is
  the canonical living index; `PROJECT_STATE.md` refreshed.
- **S46 re-verify** of the closed tests on the post-#260/#262 engine
  (PR `#278`).
- **`PRODUCTION_READINESS.md` B1 framing** reconciled — "shipped as the
  #260 + #262 bundle (residual structural limit)", no longer self-contradictory
  (PR `#283`).

### Infra
- Closed PR #253 (rolled-back F4 Fix-B1+C research record; findings preserved
  in `docs/F4_TAIL_RISK_DIAGNOSTIC.md` §10–11). Deleted eight stale branches.

---

## 2026-05 (late) — D17 B2 closure + F4 fix v2 + engine audit

### Added
- **R9 sector_cap dossier soft-warn + D17 wire on `/api/tv/enrich`**
  (PR `#255`, `f3a4fa8`). Closes D17 B2 part 2. Adds the per-sector
  exposure cap as a downgrade-only rule on `EnginePhaseReviewer`
  alongside the existing R7 (VaR) and R8 (stress + dealer regime)
  soft-warns. Default 25% NAV per sector via
  `engine.portfolio_risk_gates.check_sector_cap`. Mirrors the
  tracker's HARD refusal at `open_short_put` time when
  `require_ev_authority=True`. `/api/tv/enrich` now constructs and
  threads a `PortfolioContext` through `build_dossiers` so the
  soft-warn fires live for any candidate that reaches the endpoint.
- **R10 single-name (per-underlying) exposure cap** (PR `#262`,
  `45ca861`). F4 damage-bounding closure — bounds the
  idiosyncratic-drawdown style of failure that no market-wide
  regime detector can predict (see `docs/F4_TAIL_RISK_DIAGNOSTIC.md`
  §10). 10% NAV cap on aggregated SHORT option notional per
  underlying. Sits BENEATH R9: a ticker concentrated as the only
  name in its sector could pass R9 at 25% but trip R10 at 10%.
  Soft-warn on dossier (downgrade `proceed → review`,
  `verdict_reason="single_name_breach"`); HARD refusal on the
  tracker when `require_ev_authority=True`. Pure-function gate at
  `engine.portfolio_risk_gates.check_single_name_cap` shared by
  both surfaces.

### Fixed
- **F4 tail-risk widening v2 — realized-vol-ratio
  (RV30 / RV252)** (PR `#260`, `0dddf76`). Replaces the rolled-back
  HMM-based widening from PR `#253` which over-fired on `K=4`
  crisis labels (98% of 2022-2024 dates, inverting S27 ρ from
  +0.188 to −0.094 — see memory `f4-widening-overfires-on-hmm-
  labels`). The shipped form uses a continuous regime-conditioned
  multiplier driven by the realized-vol ratio: when recent
  volatility exceeds the longer-horizon baseline by enough, the
  forward distribution is widened proportionally. Sign-preserving
  (factor ≥ 1.0; never narrows tail risk), capped at 1.5×,
  routed through the forward distribution → `EVEngine.evaluate`
  (never an overlay on final `ev_dollars`). S27 ρ gate held
  (≥ +0.15 required); COST 2022-04 + UNH 2024-11 anchor cases
  resolved.
- **D17 portfolio-context live wire on `/api/tv/dossier`**
  (PR `#233`, `b55a59a`). Closes D17 B2 part 1. The R7 (VaR)
  and R8 (stress + dealer regime) soft-warns now fire live for
  any candidate that reaches the `/api/tv/dossier` endpoint —
  previously the wire existed but no production endpoint
  constructed a `PortfolioContext`, so the soft-warns were
  silent on the network surface.

### Docs
- **Systematic engine audit of `engine/` + `advisors/`**
  (PR `#232`, `8a17b0b`). Six subsystem audits — decision-layer,
  risk-management, advisors-scorecard, dealer positioning,
  event gate, news sentiment — produced as separate
  `docs/AUDIT_<subsystem>_2026-05.md` files. Findings catalogued
  by severity with closure owners; high-priority items routed to
  PROJECT_STATE WIP and ROADMAP follow-ups.
- **Engine realism + reliability verification** (PR `#244`,
  `70fdb78`). Six observable tests against `origin/main` @
  `9f0afaf`: §2 launch-blocker subset (93/93), 5-ticker smoke
  (all realistic), IV PIT realism vs Bloomberg-direct (all
  within 0.015% rel-diff), EV magnitude regime-multiplier
  dominance (corr(iv, ev_dollars) = 0 — regime sensitivity
  dominates raw IV per D17), F4 reproducibility (drifted to
  prob_profit=0.903, closed by `#260`), refusal behaviour at
  3 anchor dates. `docs/verification_artifacts/` ships the
  driver + raw output for re-runnable verification.
- **F4 baseline doc pre-#260** (PR `#245`, `b2cce25`). Captures
  the COST 2022-04 / UNH 2024-11 / AAPL anchor cases' pre-fix
  `prob_profit` values against the post-IV-PIT engine. Provides
  the diffable baseline that `#260` later resolved.
- **PRODUCTION_READINESS B3 sync + B2 / R10 closures captured**
  (PR `#257`, `79a6b88`). Refreshes the deployment-matrix to
  reflect both S34's +11.6pp at $1M/100t/2022-2024 AND S38's
  −52pp at $1M/100t/2020-2024 — the window-specificity finding
  (engine vs passive delta correlates with bear-year share of
  the measurement window). Notes B2 (D17 wire) and R10
  (single-name cap) as closed; carries the honest reframe per
  Terminal B's S38 finding.
- **Five doc-drift one-liners from audit §2a** (PR `#254`,
  `b956cde`). Targeted corrections across five Tier-1/2 docs to
  resolve issues surfaced by the systematic audit (`#232`)
  before higher-effort rewrites.

### Chore / refactor
- **Layout audit §1 (PR `#247`, `56d8e5c`).** Read-only
  structural audit ran five Explore agents + a synthesis pass;
  this PR applies seven pure rename / delete / move
  cleanups from §1 plus a SESSION_HANDOFF banner refresh.
  Zero behaviour change; the eighth flagged item (scorecard
  enum dedup) split into PR `#258` per single-concern rule.
- **`advisors/scorecard.py` enum dedup** (PR `#258`,
  `6aa9609`). `ConfidenceLevel` and `JudgmentType` deduped to
  `advisors/schema.py` — single source of truth for the two
  enums; behaviour-preserving import rewires across consumers.
  Split from PR `#247` because it's a behaviour change
  (`Enum` re-pointing affects identity checks).

---

## 2026-05 (late) — Backtest regression harness

### Tests
- **S42 R9 + R10 reviewer audit** (`tests/test_dossier_r9_r10_audit.py`,
  32 tests). Systematic audit of the two new dossier downgrade rules
  shipped in PR `#255` (R9 sector_cap) and PR `#262` (R10 single-name
  exposure cap). Six probe families pin behavioural correctness, the
  downgrade-only invariant, fail-closed-on-missing-data semantics,
  rule-order short-circuit (R7 → R8 → R9 → R10), and cap-boundary
  semantics (both R9 and R10 use strict `>` — exact 25% sector / 10%
  single-name passes). Surfaced four low-severity sharp edges as
  documented findings — see `docs/USAGE_TEST_LEDGER.md` S42 for
  detail. No engine math changed; read-only against §2.

### Fixed
- **Dossier reviewer defensive guards (S42 Findings #1-4 closed).**
  Four sharp edges surfaced by the S42 audit are now closed by a
  stacked hardening PR (`claude/fix-dossier-defensive-guards`):
  - `engine/risk_manager.py`
    `SectorExposureManager.calculate_sector_exposures` now uses
    defensive `.get()` calls — skips malformed rows rather than
    raising `KeyError`. (Closes Finding #1.)
  - `engine/portfolio_risk_gates.py` — new pure-function filter
    `_filter_bsm_safe_positions` drops rows that would crash BSM
    (`strike ≤ 0`, `contracts ≤ 0`, missing symbol). Wired into
    `check_var` and `check_stress_scenario`. R8 no longer
    pre-empts R9/R10 for malformed rows; R10's defensive
    try/except is now reachable via the dossier path. (Closes
    Findings #2 + #4.)
  - `engine/candidate_dossier.py` — the R9 and R10 paths drop
    the `or 1` truthy fallback on contracts so an explicit
    `contracts=0` is honoured (`proposed_notional` becomes 0;
    existing `if nav > 0 and proposed_notional > 0` guard
    catches it). (Closes Finding #3.)
  - `tests/test_dossier_r9_r10_audit.py` — F4.3, F4.4, F6.3,
    F6.4, F6.5 updated from `pytest.raises(...)` pins to assert
    the new graceful verdicts. Audit value preserved — tests
    still pin behaviour, just the now-correct behaviour. The
    audit acted as the forcing function it was designed to be.
  - §2 invariant preserved: changes are defensive (skip
    malformed rows / honour explicit 0). Reviewers remain
    downgrade-only. No `ev_dollars` / `ev_raw` / multiplier
    code edited.

### Added
- **Backtest regression harness** (4-PR series). Converts the four
  committed ledger backtests (S27 / S32 / S34 / S35) from human-
  curated Markdown into executable pytest assertions against the
  current engine. Snapshots in `backtests/regression/snapshots/`
  are the regression baseline; the slow-lane test is gated behind
  `@pytest.mark.backtest_regression` and a dedicated workflow.
  - **PR1** `claude/backtests-regression-scaffolding` — `backtests/
    regression/` scaffolding (4 reproducers + universes + driver),
    `pyproject.toml` adds `backtests` to wheel packages.
  - **PR2** `claude/backtests-regression-snapshots-tests` — locked
    snapshots for S27 / S32 / S34 plus `tests/
    test_backtest_regression.py`, `backtest_regression` marker,
    `.claude/commands/backtest-regression.md` skill, TESTING.md +
    LAUNCH_READINESS.md §10 updates. CC wheeling added to the driver
    (without it, assigned tickers locked out of rotation; S27 v1
    executed 15 trades vs documented 50; v2 with CC wheeling executed
    51). `run_backtest_multi_friction` shares one SP rank call per
    day across N friction levels (~3× faster than naive sequential).
    Comprehensive campaign report at `docs/BACKTEST_REGRESSION_CAMPAIGN.md`.
  - **PR3** `claude/backtests-regression-ci-split` — `ci.yml` `Test
    Suite` excludes the marker; new
    `.github/workflows/backtest-regression.yml` workflow_dispatch
    entry (cron deferred until CSV hydration in CI is solved).
  - **PR4** `claude/backtests-regression-s35-rebaseline` — S35
    re-baseline against the current driver. Finding: S35's headline ρ
    is **driver-invariant** (0.4970 doc vs 0.4998 snapshot) but
    execution count doubled (19 → 40) — the post-PIT-fix engine
    surfaces more positive-EV opportunities in 2018–2020 than the
    original throwaway harness captured.

### Docs
- `docs/BACKTEST_REGRESSION_CAMPAIGN.md` — campaign report
  (architecture, methodology, snapshot-vs-doc tables for all four,
  on-fail re-baseline workflow). Entry point for any agent picking
  up or auditing the harness.
- `docs/ENGINE_BACKTEST_S35_OUT_OF_WINDOW.md` amended with a
  `## Re-baseline 2026-05-26 (regression harness lock)` section
  preserving the original numbers and documenting the driver-
  implementation divergences.
- `TESTING.md` — new `backtest_regression` marker row + "Backtest
  regression — re-baseline workflow" section.
- `docs/LAUNCH_READINESS.md` — new §10 "Backtest regression gate"
  (per-release blocker, not per-merge) + pre-merge checklist bullet
  for the five engine files (`ev_engine`, `wheel_runner`,
  `forward_distribution`, `dealer_positioning`, `tail_risk`) whose
  changes mandate running the harness.

### Snapshot-vs-doc divergences (campaign-wide)

| Backtest | ρ match | NAV match | Notes |
|---|---|---|---|
| S27 | within 0.03 | −16 % | systematic strike-rounding gap; executed count 51 vs 50 ✓ |
| S32 | within 0.006 | +5.8 % | "BP not binding at $1M with 24 tickers" ✓ |
| S34 | **within 0.002** | within 2.5 % | strongest match (large sample averages out per-ticker noise) |
| S35 | within 0.003 | +11.8 % | doubled execution count is the meaningful finding |

The harness captures **current engine behavior** as the regression
baseline. The documented numbers serve as a sanity check on signal
direction and ordering, not as an exact target. Future engine drift
fails the test loudly; intentional methodology changes force an
explicit re-baseline + doc amendment.

### Fixed
- **`_common.py`** replaces deprecated `datetime.utcnow()` with the
  modern `datetime.now(UTC)` (PR `#259`). Closes 3 deprecation
  warnings per reproducer run; future-proofs against Python 3.13.
  Output format shifts from `"...Z"` to `"...+00:00"` (both ISO 8601
  UTC). `generated_at` is metadata and skipped by the regression
  comparison, so existing snapshots remain valid.

### Docs
- **`docs/BACKTEST_REGRESSION_CAMPAIGN.md`** Known-limitations section
  rewritten as a consolidated catalog with three categories
  (harness-internal H1–H6, engine-realism E1–E6, production-readiness
  P1–P3), each item carrying status + owner. Cross-references the
  existing `SOUNDNESS_REVIEW`, `F4_TAIL_RISK_DIAGNOSTIC`, and
  `PRODUCTION_READINESS` docs. Single source of truth for "what the
  harness does and doesn't claim."

### Validated end-to-end (overnight)
All four backtests' `@pytest.mark.backtest_regression` cases passed
against committed snapshots on `main`:
- **S27** ✓ ~50 min
- **S32** ✓ 1 h 42 min
- **S34** ✓ 6 h 54 min (longest; multi-friction forward-replay over 30 K rank rows)
- **S35** ✓ ~50 min

Harness mechanism is operationally proven; what remains unverified is
real-drift detection — the snapshots were self-generated, so the test
passes trivially today. First real engine change is the actual
validation. Documented as H3 in the campaign report.

---

## 2026-05 — Coverage push + lint debt mechanical fix + foundation pass

### Added
- **Coverage suite expansion: 1,106 → 1,580 tests (+474)** across six
  PRs (`#63`–`#69`). Focus: pin invariants on EV-adjacent modules
  before chasing edge-case coverage. The CI-scope global went from
  baseline ~63% to **82%** (`src + engine + advisors + financial_news`).
  Per-PR breakdown:
  - **`#63` foundation pass** (`5c4f58b`) — 7 new root-level docs
    (CHANGELOG, DECISIONS, ROADMAP, DATA_POLICY, TRADINGVIEW_INTEGRATION,
    LAUNCH_READINESS, COMMIT_GUIDE), gitignore hygiene (Theta/,
    tradingview-mcp-jackson, analyst .docx outputs), .DS_Store untrack.
    Zero code edits.
  - **`#64` lint mechanical** (`1fb2c33`) — `ruff check --fix` +
    `ruff format` on all 9 CI-scope dirs. Closed 187 of 229 ruff
    errors (179 → 44 remaining). 62 .py files reformatted. Pre-existing
    lint failure on main reduced 76%, not eliminated.
  - **`#65` coverage E1** (`f395aa6`) — 7 EV-adjacent modules to
    88-100%: `policy_config` 100%, `event_gate` 97%, `observability`
    98%, `news_sentiment` 94%, `contracts` 94%, `earnings_drift` 88%,
    `tail_risk` 88%. Found and fixed an `event_gate.from_bloomberg_calendar`
    NaT crash (`is None` doesn't catch `pd.NaT` → later `is_blocked()`
    crashed on NaT-vs-date comparison).
  - **`#66` coverage E2** (`354f440`) — 4 external-data adapters
    (`cboe`, `edgar`, `fred`, `yfinance`) to 97-98% via `requests-mock`
    HTTP stubbing.
  - **`#67` coverage E3** (`10ddc9d`) — `engine/theta_connector.py`
    11% → **78%** (+67pp on a 470-stmt file). Mocked v3 endpoints
    via `requests-mock`; `tmp_path` for the Bloomberg fallback.
  - **`#68` coverage E4** (`526ce67`) — `event_calendar` 31% → **88%**
    (full new test file), `risk_manager` 63% → **83%** (extended from
    23 to 55 tests; covers `SectorExposureManager`,
    `HierarchicalRiskParity`, `run_stress_tests`).
  - **`#69` coverage E5a** (`3754779`) — `news_pipeline/recovery/*`:
    `checkpoints` 28% → 94%, `fallbacks` 0% → 92%, `health` 26% → 63%
    (sync paths only; async aiohttp paths intentionally deferred —
    see ROADMAP Track E5b cancellation).

### Changed
- **`pyproject.toml [tool.coverage.report] fail_under` 70 → 80**, and
  the matching CI workflow `--cov-fail-under` flag. Pins the floor
  earned by the coverage push (current baseline 82%, 2pp buffer for
  normal PR-to-PR noise). See `DECISIONS.md` D10.
- **`pyproject.toml` truth-up — closes ROADMAP Track B5.**
  Three concurrent fixes on the same file, all in the same commit:
  (1) removed `[project.scripts] wheel = "src.cli:app"` — the target
  `src/cli.py` does not exist (verified pre-edit); no consumer
  relied on the script. (2) Removed `prefect>=2.14.0` and
  `ib_insync>=0.9.86` from `[project.dependencies]` — both have
  zero imports in any tracked Python file (`git grep -l prefect`
  returns only `docs/CONTRIBUTING.md` and `pyproject.toml`; same
  for `ib_insync` plus two archived audit docs). `ib_insync` would
  also have violated the CLAUDE.md NEVER-rule "no broker
  integration." `streamlit` is retained — it is a real consumer
  (`local_agent/ui/streamlit_app.py`). (3) Expanded
  `[tool.hatch.build.targets.wheel] packages` from `["src"]` to
  `["engine", "advisors", "data", "financial_news", "news_pipeline",
  "src"]`. `src` is retained per DECISIONS.md D2 (still imported by
  tests + four production modules; the migration window has not
  closed). The built wheel now contains the live install surface
  instead of just the deprecated phantom.
- **`engine/__init__.py` re-exports the modern decision layer.** Adds
  `EVEngine`, `EVResult`, `ShortOptionTrade`, `WheelRunner`,
  `EnginePhaseReviewer`, `CandidateDossier`, and `MarketStructure` to
  `__all__` (the seven names CLAUDE.md §1 calls the authoritative
  surface), and a docstring line pointing back at CLAUDE.md §1.
  A fresh agent can now do `from engine import EVEngine` instead of
  discovering the four submodule paths. Closes `ROADMAP.md` A3 —
  the parking concern ("ripples through every import site") was
  verified false by a pre-edit grep: every existing import uses the
  full submodule path, so additions to `__all__` can only enable new
  imports, never break existing ones. `PROJECT_STATE.md` §5 drift
  entry closed in the same PR.

### Fixed
- **Spread-penalty severe-tier never fired.** Inverted threshold ladder
  in `engine.transaction_costs.calculate_slippage` (lines 138-143) silently
  degraded the 2.0× "severe" multiplier to 1.5× for every option with
  `spread_pct > 0.50`. Branch order swapped; the 2.0× tier now applies
  correctly on the worst-spread tail. EV impact for wheel-sized orders
  is ~$4.50/contract on the affected tickers; large-cap liquid names
  (audit smoke list) are unaffected because their spread_pct stays
  below 0.30. Bug surfaced via #75's xfail; resolved in this PR.
  Refs: 2026-05-08 audit F7 follow-up, PR #75 chore commit.
- **`engine/event_gate.py`** — `from_bloomberg_calendar` defensive
  guard against `pd.NaT` rows (was only filtering Python `None`).
  Three loops fixed (earnings / macro / dividends). Found via the
  Phase 1 coverage tests in `#65` — exactly the kind of latent bug
  D10's "coverage as forcing function" framing predicts.
- **`engine/theta_connector.py`** (issue #71, `7a1ac38`) — silent
  Bloomberg CSV substitution on per-endpoint Theta failures. The
  connector treated 30s read-timeouts on per-symbol
  `/v3/option/history/eod` calls as "ThetaTerminal not reachable"
  and fell back to CSV, contaminating downstream features with
  mixed-provenance data while the Terminal itself was healthy
  throughout. Fix: a per-instance probe + raise contract.
  `_fetch` now catches `(ConnectionError, RetryError, Timeout)`
  and routes to `_handle_network_failure`, which probes
  `is_terminal_alive` (5s GET on
  `/v3/option/list/expirations?symbol=SPY`). Probe healthy → raise
  `PerEndpointFailure` (typed exception carrying a `FailureRecord`).
  Probe also fails → set `self._terminal_down` (per-instance flag),
  return empty DataFrame, and the existing empty-df → super
  Bloomberg fallback handles the carve-out. Subsequent failures
  within the same instance short-circuit on the flag without
  re-probing. `get_failures()` returns + clears a per-instance
  accumulator that pullers will write to a JSON sidecar at
  end-of-run. Per-puller wiring lands separately in this PR.
  See `DECISIONS.md` D11.
- **Lint debt closed — 75 ruff errors → 0 across the CI scope.**
  PR #79 (`9e15dbf`, 2026-05-15) cleared the judgement-required tail
  left after PR #64's mechanical pass: B904 raise-from, B023 closure
  trap, F841 unused locals, B019 lru_cache-on-method, F821 undefined
  names, E741 ambiguous, plus UP/I/F/C one-offs. Rule-per-commit pass;
  CI scope (`src/ engine/ data/ advisors/ financial_news/ tests/
  scripts/ utils/ news_pipeline/ dashboard/`) verified clean
  post-merge. **Two real latent bugs surfaced:** F821 in
  `engine/ev_engine.py` — the unconventional `if False:  # TYPE_CHECKING`
  guard hid the bug from ruff but `typing.get_type_hints(EVEngine)`
  would have raised `NameError`; fix uses the canonical
  `if TYPE_CHECKING:` and adds the missing `EventGate`,
  `MarketStructure`, `datetime.date` imports. B023 closure traps in
  `engine/wheel_runner.py` (put-delta solver) and
  `engine/earnings_drift.py` (return calculator) — both rebound via
  default-arg capture; latent if either nested function is ever
  stored or deferred. ROADMAP Track F closed.
- **`engine/mcp_client.py` live-verified against TradingView Desktop +
  `tv` CLI (LewisWJackson/tradingview-mcp-jackson fork).** PR #100
  (`ad1bbbc`, 2026-05-19). Closes the placeholder URL and the
  `TODO(live-verify)` markers left from MCP Stage 2: Windows `cmd /c`
  invocation for the npm-linked `tv` shim, the `success` status field,
  and the `file_path` screenshot key all confirmed. `tv state` carries
  no price (`visible_price` deferred to a future `tv quote` call —
  operator decision). Only the per-mode error strings in
  `MCPCLIClient._classify` remain unverified; no live error path was
  exercised. `tests/test_mcp_client.py` grew 32 → 39 tests (still all
  subprocess-mocked). Closes `PROJECT_STATE.md §3` follow-ups row 3.
- **`engine.strangle_timing.StrangleTimingWithIV.score_entry_with_iv`
  — Layer-2 IV overlay repaired.** Commit `210463d` (2026-05-20).
  The previously-dead method called four nonexistent connector
  methods (`get_realized_vol`, `get_current_iv`, `get_vix_level`,
  `get_vix_contango`) and passed `as_of=` to `get_ohlcv` (also
  missing). Rewritten to use the real `MarketDataConnector` API:
  `get_ohlcv(end_date=…)`, `get_iv_rank`, `get_vol_risk_premium`,
  `get_vix_regime`. The strict-xfail
  `test_score_entry_with_iv_real_connector_signature_mismatch` was
  replaced with the green regression test
  `test_score_entry_with_iv_against_real_connector`, which exercises
  the overlay end-to-end against the real connector using AAPL's
  committed Bloomberg CSVs. Closes `PROJECT_STATE.md §3` follow-ups
  row 5.

### Infra
- **`pyproject.toml [project.optional-dependencies] dev`** — declared
  `requests-mock>=1.11` and `responses>=0.25`. Phase 2/3 tests had
  been installed locally with `--break-system-packages` but never
  declared, causing CI's clean install to fail pytest collection on
  the `test_external_data_*.py` and `test_theta_connector_v3.py`
  files. (`770dfd1`)

### Docs
- **`DECISIONS.md` D10 rewritten** — "Tests pin invariants; coverage
  is secondary" → "Invariants first, then 80% line coverage as a
  forcing function for edge-case discovery." Records the rationale
  for the gate value and the 2026-05 coverage push.
- **`tradingview/` analyst workspace staged** — PR #78
  (`claude/audit-fixes-no-coverage`), merged to main as `4e9c3f3` on
  2026-05-15. Tracked the six analyst-workspace files left untracked
  by the foundation pass: `tradingview/CLAUDE.md` (workspace contract
  for Claude as Mert's financial analyst — pre-flight checklist,
  deliverable conventions, known coverage gaps), `tradingview/OVERVIEW.md`
  (operating-overview narrative), `tradingview/launch-tradingview-cdp.sh`
  (executable launcher with `--remote-debugging-port=9222`), and
  `.gitkeep` placeholders for `models/`, `pine/`, `research/`. The
  `tradingview-mcp-jackson/` nested repo and `*.docx` deliverables
  remain gitignored. Closes ROADMAP Track C2.
- **`PROJECT_STATE.md` §3.7** added — records the coverage push
  outcome, the four still-open follow-ups (lint debt cleanup,
  yfinance stash decision, MCP repo URL, Theta walkthrough), and
  the explicit E5b non-pursuit rationale.
- **`ROADMAP.md` Track E** updated — E1–E5a moved to "shipped" with
  CHANGELOG cross-refs; E5b struck out with rationale; E6 (gate
  bump) shipped here.

### Deferred / not pursued
- **ROADMAP Track E5b** (browser_agents + scrapers + orchestrator
  coverage). Per `DECISIONS.md` D10's exclusion note: those modules
  are research-tier (`MODULE_INDEX.md` "Other top-level dirs"),
  not on the EV decision path, and would require ~hundreds of lines
  of Playwright + aiohttp mock fixture infrastructure to test plumbing
  the engine consumes via files on disk. Decision: don't chase the
  remaining ~15pp via browser-mock harness — keep focus on the EV
  contract. The 80% gate is the floor; doesn't pretend 90% is the
  target.

---

## 2026-05 (early) — Theta data refresh + tooling visibility

### Fixed
- **`scripts/pull_all.py`** now streams subprocess output in real time
  (`subprocess.Popen` + line-buffered + `write_through`). A long puller
  no longer looks identical to a hung process. (`6c0543d`, PR #61)
- **`scripts/pull_theta_iv_surface_history.py`** — shared connector
  across buckets; strict rejection of partial coverage (loud failure
  preferred to silent gaps). Per-bucket fallback to the next-nearest
  bucket with data when the requested bucket is empty. (`3f6fad1`,
  `a9ddb00`, PRs #58 / #59)
- **`scripts/pull_theta_indices_history.py`** — chunk requests to
  365-day windows; same-day incremental skip; rc=0 when everything
  is already up to date. (`1df5552`, `ecbe195`, PRs #56 / #57)

### Docs
- **`docs/THETA_PULL_SESSION_NOTES.md`** — laptop bring-up checklist
  for daily Theta refresh: HTTP 478 trap, AAPL smoke test, dry-run
  → live pull_all → smoke-test verify. Complements `LAPTOP_SETUP.md`.
  (`cf92578`, PR #60)
- **`PROJECT_STATE.md` §3.4 / §3.5** — records the 2026-05-04 / -05
  Theta refresh (8h13m, 5 OK / 3 FAIL / 1 SKIP, smoke test 111 PASS /
  0 FAIL / 16 SKIP) and the `pull_all.py` streaming fix. (`433231f`,
  PR #62)

---

## 2026-04 — Documentation foundation + AI-agent contract

### Added
- **`AGENTS.md`** — canonical read order for any AI agent entering the
  repo (Claude, Codex, Cursor, Copilot, Aider). Pins the hard EV rule
  from `CLAUDE.md` §2. (`348ebef`)
- **`PROJECT_STATE.md`** — temporal-state companion to the structural
  contract in `CLAUDE.md`. (`348ebef`)
- **`MODULE_INDEX.md`** — per-module purpose with role classification
  (authority / runner / reviewer / multiplier / input / data / tracker
  / infra / display / dormant). (`348ebef`)
- **`TESTING.md`** — test taxonomy + launch-blocker subset + "what to
  run when you change ___" map. (`348ebef`)
- **`docs/THETA_USAGE.md`** — consolidated Theta v3 reference
  (per-endpoint, tier matrix, Bloomberg fallbacks). (`22aa086`)
- **`docs/TRADINGVIEW_MCP_INTEGRATION.md`** — design contract for the
  pending MCP chart provider; pins the four hard invariants and M1
  scope. (`c064652`)
- **`.claude/settings.json` SessionStart hook** — every fresh Claude
  session now validates dataset presence, Theta manifest recency, and
  connector class. (`0e451f6`, refined in `40d1ec4`)

### Fixed
- **`.gitattributes`** pins LF line endings to stop CRLF/LF noise
  caused by Drive's sync. (`32c1c6d`)
- **`scripts/pull_theta_iv_surface_history.py`** uses the history
  endpoint (not snapshot) for back-series pulls. (`c2b1c29`, PR #55)
- **`engine/theta_connector.py`** — match v3 API contract: interval
  enum, history chunking, EOD endpoint for unlimited windows.
  (`85a026b`)
- Chain-quality issues drop the dealer overlay rather than dropping
  the whole ticker. (`a006c09`)

### Infra
- **Tier-aware Theta pullers** + yfinance Bloomberg fallbacks +
  feature smoke test. (`4af072c`)

---

## 2026-03 — Audit cycles consolidate the EV invariant

This series of audits hardened the rule that **no tradeable candidate
bypasses `EVEngine.evaluate`** (`CLAUDE.md` §2). Each audit shipped
behavioral changes and the tests that pin them; see `PROJECT_STATE.md`
§2 for the detailed table.

### Audit-VIII (`e4c30e1`)
- **Fixed** EV-path unit bugs (IV / risk-free-rate percent↔decimal
  normalisation).
- **Fixed** roll/close P&L double-count in `wheel_tracker.py`.
- **Fixed** committee authority leak (committee could shadow-rank
  synthetic trades).
- **Tests:** `test_audit_viii_unit_invariants.py`,
  `test_audit_viii_e2e.py`, `test_audit_viii_real_data_smoke.py`
  (20 new tests). Suite: 1087 passing / 0 failing (down from
  1067+1 / 578).

### Audit-VII (`506b348`)
- **Added** unified orchestrator + HMM regime wiring + Grok/X agent +
  news API + ML guard.

### Audit-VI (`7e1bda7`)
- **Closed** authority leaks across `tv` webhook / analyze / strangle
  / strikes / wheel_tracker. **Tests:** `test_authority_hardening.py`.

### Audit-V (`4afe7ea`, `48fe29b`)
- **Added** market-level dealer positioning (GEX, walls, gamma flip,
  regime). P0/P1 unify decision authority. Survivorship + chain
  quality + stress residual gates. **Tests:**
  `test_dealer_positioning.py`.

### Audit-IV (`2440891`)
- **Added** TradingView visual-layer bridge + candidate dossier
  (Mode B). **Tests:** `test_tv_dossier.py`.

### Audit-III (`81a42b1`)
- **Added** POT-GPD CVaR; 4-state Gaussian HMM; Nelson-Siegel skew
  dynamics; Student-t copula; event gate.

### Audit-II (`3be3f2a`)
- **Added** EV engine wired into runner; forward distributions;
  empirical surface; early-assignment-div; survivorship audit;
  calibration gate; sqrt impact.

### Audit (`8ca561c`)
- **Added** institutional EV engine. PIT bug fixes. TV webhook
  hardening.

---

## How to maintain this file

When you ship a meaningful change:

1. Add an entry to the **current month** section under the right
   bucket (`Added` / `Changed` / `Fixed` / `Deprecated` / `Docs` /
   `Infra`).
2. Lead with the file or feature, then a one-line description, then
   the commit SHA in backticks. PR number if relevant.
3. Don't restate every bug fix — only the ones that change behavior
   a future agent could be surprised by.
4. If the change retired a piece of the system, update
   `PROJECT_STATE.md` §4 (deprecated) at the same time.
5. New month? Start a new section header. Don't bury history under
   "current".
