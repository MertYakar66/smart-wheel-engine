---
id: dashboard-install
title: The desktop install of next 16.4.6
kind: fix
status: merged
terminal: desktop
pr: 623
decisions: []
date: 2026-12-04
headline: the desktop's main clone moves forward to main and its dashboard packages are installed again from the lock file, without install scripts; next is 16.4.6, the carried better-sqlite3 binary loads, and the type check, the lint and the build pass there; the dashboard was not started
surface: []
---

The packages installed for the dashboard on the Operator's desktop now match `main`'s lock file: `next` is
16.4.6 where the dashboard runs. No tracked file changed there, no install script ran, and the dashboard
was not started. This fragment, a `CHANGELOG.md` bullet and the index are the only files in the pull
request.

## Goal

PR #621 put `next` 16.4.6 into `dashboard/package.json` and its lock file on `main`, for the four advisories
rated critical that issue #620 names. A merge installs nothing: the repository's main clone on the desktop,
the checkout the dashboard runs from, still held `next` 16.1.6. This run brings that installed copy to what
`main`'s lock file says.

The run's success line: in that checkout the tracked files equal `main` and none is changed;
`dashboard/node_modules` is installed from `main`'s lock file with `npm ci --ignore-scripts`; `next` is
16.4.6; the `better-sqlite3` binary loads; the type check, the lint and the build pass; the dashboard was
not started.

Two choices were settled by the plan the Operator approved. The checkout moves forward to `main` by
fast-forward, on the branch it is on. No install script runs: the one compiled file that needs a script,
`better-sqlite3`'s, is carried over from the copy that was installed before.

## What we tried

The prompt's steps, in order, each once. `<primary>` stands for the main clone and `<temp>` for a new
folder under the system's temporary folder.

- **Preflight, changing nothing but git's record of the remote.** `main` was `73cacac`, and its two package
  files were the ones the pen had read (blobs `4760497c` and `a7c0fa66`). The main clone's branch was at
  `7b0a0f8`, 0 commits ahead of `main` and 28 behind, its tree clean. The move would change 17 files, in
  `dashboard/` only the two package files, and delete none. Installed: `next` 16.1.6 and `better-sqlite3`
  12.6.2. The binary to carry, `build/Release/better_sqlite3.node`: 1,902,080 bytes, sha256
  `f83faac0db0c2737b259073402d83e05eafdde7ff046582ecee280a66056586e`, and it loaded. Node v22.14.0, npm
  11.17.0. Nothing listened on ports 3000, 3001, 3030, 8787 or 8811, and no `node` process named the folder.
- **The gate.** "Move this folder forward to `main` and replace its installed dashboard packages now?" The
  Operator answered "Yes" (2026-12-04). The git state and the two "nothing uses the folder" checks were run
  again straight after it and read the same.
- **The binary saved** into `<temp>`, with the same sha256.
- **The fast-forward:** `git merge --ff-only` to `73cacac` in the main clone. The branch name did not change
  and the tree stayed clean.
- **A clean start.** `dashboard/.next/`, `dashboard/next-env.d.ts` and `dashboard/tsconfig.tsbuildinfo` were
  listed as ignored by `git status --short --ignored`, then removed, so the checks could not lean on what
  16.1.6 had built.
- **The install:** `npm ci --ignore-scripts` inside `<primary>/dashboard`.
- **The binary put back**, with the same sha256, and the load test run again.
- **`npm ls`** for the seven packages the prompt names.
- **The three checks** inside `<primary>/dashboard`: `npx --yes=false tsc --noEmit`,
  `npx --yes=false eslint .`, and `NEXT_TELEMETRY_DISABLED=1 npx --yes=false next build`. The type check
  ran once more after the build.
- **The state afterwards**, and `<temp>` removed.

## What worked

All of it, at the first attempt.

| Step | Result |
| --- | --- |
| `git merge --ff-only` to `73cacac` | fast-forward, 17 files; HEAD `73cacac`; tree clean |
| `npm ci --ignore-scripts` | exit 0, "added 446 packages, and audited 447 packages in 24s" |
| Installed versions afterwards | `next` 16.4.6, `better-sqlite3` 12.6.2 |
| The binary's sha256: before, in `<temp>`, after the put-back | the same three times |
| The load test after the put-back | pass: SQLite 3.51.2, Node v22.14.0, module version 127 |
| `npm ls` | exit 0: `next@16.4.6`, `sharp@0.35.6`, `better-sqlite3@12.6.2`, `eslint-config-next@16.1.6`, `typescript@5.9.3`, `@types/react@19.2.14`, `@types/node@20.19.33` |
| `npx --yes=false tsc --noEmit` | exit 0, no output; the same again after the build |
| `npx --yes=false eslint .` | exit 0, no output |
| `next build` | exit 0, "Next.js 16.4.6 (Turbopack)", 11 of 11 static pages |
| The main clone afterwards | `git status --short` empty; HEAD still `73cacac` |

The build lists the ten routes of #621's Run Summary: `/`, `/_not-found`, `/api/engine`, `/api/events`,
`/api/market`, `/api/portfolio/[sub]`, `/api/watchlist`, `/cockpit`, `/portfolio` and `/terminal`.

The install landed where it was meant to: the run's own worktree has no `dashboard/node_modules`. No check
rewrote a tracked file, so nothing had to be put back. Gate 2, for a binary that does not load, was not
reached.

## What didn't

Nothing failed. Three things the next reader should know:

- **The install removes the binary.** After `npm ci --ignore-scripts`, `better-sqlite3`'s `build/` folder was
  gone, as expected for a package whose install script did not run. The carried file restored it. The
  same will happen at every later `npm ci` in that folder.
- **The build in the main clone prints a warning that #621's worktree build did not.** Its text: "Next.js
  ignored package-lock.json in `<home>` because it is outside the current Git repository (`<primary>`)."
  It is not the warning 16.1.6 printed: in #621's baseline output, 16.1.6 selected the home folder as its
  workspace root, and here 16.4.6 leaves that lock file out. The build records `dashboard/` as its root
  (`turbopack.root` and `outputFileTracingRoot` in `.next/required-server-files.json`), which is what
  #621's fragment reports for its worktree. Why the worktree's build printed no such line was not
  investigated.
- **npm's own setting `ignore-scripts` reads `false` on the desktop.** Only the flag on the command kept
  install scripts from running. A plain `npm ci` or `npm install` in that folder would run them.

## How we fixed it

The main clone's branch was fast-forwarded to `main`, and `npm ci --ignore-scripts` replaced
`dashboard/node_modules` with what the lock file at `73cacac` says. The one file an install script would
have made, `node_modules/better-sqlite3/build/Release/better_sqlite3.node`, was copied out before the
install and copied back after it, checked by sha256 each time. The pen's premise check found it byte for
byte the file in npm's cached prebuilt archive for `better-sqlite3` 12.6.2; this run did not repeat that
comparison.

## Evidence

All `npm`, `npx` and `node` commands ran inside `<primary>/dashboard`, in Git Bash on Windows, with Node
v22.14.0 and npm 11.17.0. Their pasted output is in the Run Summary on the pull request.

- The fast-forward: 28 commits, 17 files changed, 6 of them new, none deleted.
- `npm ci --ignore-scripts`: "added 446 packages, and audited 447 packages in 24s". npm's own audit line,
  printed by the install: "19 vulnerabilities (1 low, 8 moderate, 9 high, 1 critical)", the same line #621
  reports for this lock file. No `npm audit` was run.
- The install's three "deprecated" warnings are the ones #621 reports: `prebuild-install` and two
  `@esbuild-kit` packages.
- The binary: 1,902,080 bytes and sha256 `f83faac0…6586e` before the install, in `<temp>`, and after the
  put-back.
- The build: "Compiled successfully in 2.1s", "Generating static pages using 13 workers (11/11)".
- After the run, in the main clone: `git status --short` empty, HEAD `73cacac`, branch name unchanged, the
  two package files equal to `main`'s. Still nothing listened on the five ports, and no `node` process
  named the folder.

## Unresolved / handoff

- **The dashboard was not started.** The build shows that the pages compile and prerender with 16.4.6
  where the dashboard runs. How the pages behave in a browser is not checked; the run was not allowed to
  start the dashboard or the engine's API.
- **The binary is carried by hand.** Any later `npm ci --ignore-scripts` in that folder removes it again,
  and `/api/watchlist`, `/api/events` and `/api/market` then fail until the file is put back or the
  Operator allows `npm rebuild better-sqlite3`. The file's size and sha256 are above.
- **`docs/deadlines.md` has an open conditional row** for this install ("before the dashboard next runs").
  Closing it is the pen's record.
- **Proposed follow-ups, none done here:**
  - `docs/DASHBOARD_TERMINAL.md` §2 says the dashboard runs from a `swe-view` worktree and the engine's
    API from a `swe-main` worktree. Neither folder exists on the desktop today; the main clone and #621's
    worktree are the only checkouts with installed dashboard packages.
  - The runbook has no install step. One line there on `npm ci --ignore-scripts` and the carried binary
    would save the next install this run's preparation.
  - The build's warning about the lock file in the home folder. That file is 84 bytes and, by the pen's
    read, holds no packages. Whether to remove it, or to set a root in the dashboard's Next.js
    configuration, was out of scope, and this run tried neither.
  - Carried from #621, unchanged: `eslint-config-next` is 16.1.6 beside `next` 16.4.6, and npm's audit
    line still counts 19 vulnerabilities.
