---
id: next-16-4-6
title: Move the dashboard's next from 16.1.6 to 16.4.6
kind: fix
status: merged
terminal: desktop
pr: 621
decisions: []
date: 2026-12-03
headline: the dashboard's next moves from 16.1.6 to 16.4.6 with its lock file; the install without install scripts, the type check, the lint and the build pass before and after, on the desktop only
surface: [dashboard/package.json, dashboard/package-lock.json]
---

`next` in `dashboard/package.json` moves from 16.1.6 to 16.4.6, and `dashboard/package-lock.json` is made
again from it. Nothing else in the dashboard changes. The four checks pass on the unchanged tip and with
the change. They ran on the Operator's desktop only: CI has no npm step.

## Goal

Issue #620 (a `pm-request`) asks for the dashboard's `next` to move to 16.4.6, for security. The run's
success line: `dashboard/package.json` pins `next` 16.4.6 and differs from `main` in that one line; the
lock file is made again from it; the install without install scripts, the type check, the lint and the
build pass, with a baseline of the same four beside them; the pull request is open and CI ran.

Fixed by the prompt: `eslint-config-next` stays 16.1.6, `react` and `react-dom` stay 19.2.3, and the
dashboard's code and configuration are not touched.

## What we tried

The prompt's steps, in order, each once.

- **Preflight, read-only.** Both pins read 16.1.6. Node v22.14.0, npm 11.17.0.
  `npm view next@16.4.6`: the version exists, has no `deprecated` field, asks for Node `>=20.9.0` and
  accepts React `^19.0.0`. npm lists 16.4.0 to 16.4.6 as the stable 16.4.x versions, with no 16.4.7; its
  `latest` tag is 16.5.0. `.github/workflows/ci.yml` has no npm or Node step.
- **Baseline on the unchanged tip** (`f81f8e7`, `next` 16.1.6): `npm ci --ignore-scripts`,
  `npx --yes=false tsc --noEmit`, `npx --yes=false eslint .`, and
  `NEXT_TELEMETRY_DISABLED=1 npx --yes=false next build`, all inside `dashboard/`.
- **The gate.** "Change `dashboard/package.json` and its lock file to `next` 16.4.6?" The Operator
  answered "Yes" (2026-12-03). Nothing had changed before it.
- **The change.** One line of `dashboard/package.json`, then
  `npm install --package-lock-only --ignore-scripts`. A second run of that command left the lock file
  byte for byte the same.
- **A clean start.** `.next`, `next-env.d.ts` and `tsconfig.tsbuildinfo` were checked as untracked and
  removed, so the checks with the change could not lean on the baseline's build output.
- **The same four checks with the change**, then `npm ls next sharp eslint-config-next`.

No install script ran at any point. The dashboard and the engine's API were not started.

## What worked

All of it. The four checks, before and after:

| Check | `next` 16.1.6 (baseline) | `next` 16.4.6 |
| --- | --- | --- |
| `npm ci --ignore-scripts` | pass, "added 447 packages" | pass, "added 446 packages" |
| `npx --yes=false tsc --noEmit` | pass, no output | pass, no output |
| `npx --yes=false eslint .` | pass, no output | pass, no output |
| `npx --yes=false next build` | pass, 11 of 11 static pages | pass, 11 of 11 static pages |

The build lists the same ten routes both times: `/`, `/_not-found`, `/api/engine`, `/api/events`,
`/api/market`, `/api/portfolio/[sub]`, `/api/watchlist`, `/cockpit`, `/portfolio` and `/terminal`. The
type check also passes when run again after each build. No check rewrote a tracked file:
`dashboard/tsconfig.json` is unchanged.

`npm ls` with the change: `next@16.4.6`, `sharp@0.35.6` under it, and `eslint-config-next@16.1.6`.

## What didn't

Nothing failed. Three things differ from what issue #620 reports from its scratch run of 2026-11-24, and
the next reader should not chase them:

- **`sharp` is 0.35.6 here, not 0.35.5.** `next` 16.4.6 asks for `sharp` `^0.35.5`, and npm resolved
  0.35.6 on 2026-12-03.
- **8 packages are added, not 2.** Two are new `sharp` packages (`@img/sharp-freebsd-wasm32` and
  `@img/sharp-webcontainers-wasm32`, 0.35.6). The other six are the copies bundled inside
  `@tailwindcss/oxide-wasm32-wasi` 4.2.0: `@emnapi/core` 1.8.1, `@emnapi/runtime` 1.8.1,
  `@emnapi/wasi-threads` 1.1.0, `@napi-rs/wasm-runtime` 1.1.1, `@tybys/wasm-util` 0.10.1 and `tslib` 2.8.1.
  That Tailwind package was already in the lock file at the same version; the old lock file listed its
  six bundled dependencies by name but had no entry for them, and npm 11.17.0 now writes one each,
  marked `inBundle`, `optional` and `dev`. Why the old lock file lacked them was not investigated. The
  package is for the `wasm32` processor only and is not installed on the desktop.
- **The build's warning about the workspace root is gone.** On the baseline, Next.js 16.1.6 warned that
  it had taken a `package-lock.json` in the user's home folder as its workspace root. With 16.4.6 the
  warning does not appear, and the build records `dashboard/` as its root (`turbopack.root` and
  `outputFileTracingRoot` in `.next/required-server-files.json`). Nothing in the repository changed to
  cause that; it comes with the new version.

## How we fixed it

`"next": "16.1.6"` became `"next": "16.4.6"` in `dashboard/package.json`, and
`npm install --package-lock-only --ignore-scripts` made the lock file again. The lock file, old against
new, package by package:

- **41 changed.** `next` and its nine `@next/*` packages (`@next/env` and eight `@next/swc-*`),
  16.1.6 to 16.4.6. `sharp` and its 14 `@img/sharp-*` packages, 0.34.5 to 0.35.6. The ten
  `@img/sharp-libvips-*` packages, 1.2.4 to 1.3.5. `@img/colour` 1.0.0 to 1.1.0. `@emnapi/runtime` 1.8.1
  to 1.11.3. `@swc/helpers` 0.5.15 to 0.5.23. `nanoid` 3.3.11 to 3.3.20. `postcss` 8.5.6 to 8.5.23.
  `semver` (the copy under `sharp`) 7.7.4 to 7.8.6.
- **8 added**, as listed above.
- **2 removed.** `@opentelemetry/api` 1.9.0, an optional peer of `next`, and the copy of `postcss`
  8.4.31 that sat under `next`: `next` 16.4.6 asks for `postcss` 8.5.23, which the top-level copy now is.
- **Unchanged:** `eslint-config-next` 16.1.6, `react` 19.2.3, `react-dom` 19.2.3. The lock file stays at
  version 3. Its root entry differs in the `next` line only.

`sharp` 0.34.5 carried the lock file's `hasInstallScript` flag; `sharp` 0.35.6 does not. Four packages
still carry it, as before: `better-sqlite3`, `esbuild` (two copies) and `unrs-resolver`.

## Evidence

All commands ran inside `dashboard/` of the run's own worktree, on Windows with Node v22.14.0 and
npm 11.17.0. Their pasted output is in the Run Summary on the pull request.

- `npm ci --ignore-scripts`: baseline "added 447 packages, and audited 448 packages"; with the change
  "added 446 packages, and audited 447 packages".
- npm's own audit line, printed by the install: baseline "23 vulnerabilities (1 low, 8 moderate, 12 high,
  2 critical)"; with the change "19 vulnerabilities (1 low, 8 moderate, 9 high, 1 critical)". No
  `npm audit` was run beyond that line.
- The build: baseline "Next.js 16.1.6 (Turbopack)", "Compiled successfully", 11 of 11 static pages; with
  the change "Next.js 16.4.6 (Turbopack)", "Compiled successfully", 11 of 11 static pages.
- `git diff --stat origin/main -- dashboard/`: the two files; `dashboard/package.json` has one line
  removed and one added.
- The lock file's sha256 was the same before and after a second
  `npm install --package-lock-only --ignore-scripts`.

## Unresolved / handoff

- **The four checks are desktop evidence only.** CI has no npm or Node step: it does not install,
  type-check, lint or build the Next.js app. A green CI run does not show that the app installs or
  builds.
- **The dashboard was not started.** The build passing shows that the pages compile and prerender. How
  the pages behave in a browser with 16.4.6 is not checked here; the run was not allowed to start the
  dashboard.
- **Other checkouts still hold the old packages.** After the merge, any checkout the dashboard runs from
  needs its packages installed again. This run installed without install scripts, so `better-sqlite3`
  has no native binary in this worktree; how the real checkout installs is not this run's decision.
- **Proposed follow-ups, none done here:** `eslint-config-next` is still 16.1.6 beside `next` 16.4.6
  (issue #620 reports that moving it adds seven lint errors); npm's audit line still counts 19
  vulnerabilities, and `npm audit fix` was out of scope; `prebuild-install` and two `@esbuild-kit`
  packages are reported as deprecated by the install, before and after.
