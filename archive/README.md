# Archive

Point-in-time and superseded artifacts, retained for history but **no
longer part of the live documentation set**. Treat everything here as a
historical snapshot — these files are not maintained and should not be
read as current reference. Subdirectories are named by archive date
(`YYYY-MM`), not by the artifact's own vintage.

## 2026-05 — D14 repository restructure

| Archived file | Original path | Reason |
|---|---|---|
| `2026-05/OptionsEngine.txt` | repo root | A narrative end-to-end usage walkthrough. It is a point-in-time document, not maintained; a paired accuracy audit of it is preserved at `archive/2026-05/optionsengine_audit_2026-05-17.md`. Archived rather than kept at the orientation root. |
| `2026-05/ARCHITECTURE.md` | `docs/` | Describes a planned `src/`-based module layout (`src/data`, `src/models`, `src/execution`, …) that does not match the actual repository tree. Superseded as the architecture reference by `MODULE_INDEX.md`. |

See `DECISIONS.md` D14 for the restructure rationale.

## 2026-05 — verification-doc consolidation (post-2026-05 campaign)

Twelve point-in-time review / verification snapshots from the 2026-05
deployment-readiness campaign, moved here because the live verification
state now lives in a single canonical index: `docs/VERIFICATION_INDEX_2026-05-28.md`.
Each headline finding is carried forward into the index's Tested-surfaces
table; the originals are preserved here for the per-PR detail. None of
these are maintained; treat them as historical snapshots tied to the
engine SHA they were captured against.

| Archived file | Original path | Reason |
|---|---|---|
| `2026-05/END_TO_END_REVIEW_2026_05_25.md` | `docs/` | Four-pass end-to-end product review against `origin/main` @ `e83eaca` (pre-#260 / pre-#262). Tally and follow-ups (R1 +inf bypass, ranker→tracker auto-wire, F4, dossier/webhook divergence) have either shipped or are tracked in `docs/PRODUCTION_READINESS.md`. |
| `2026-05/LAUNCH_READINESS_ANALYSIS_2026-05-26.md` | `docs/` | 2026-05-26 launch-readiness analysis pulling S22/S27/S32/S34/S35 + four review PRs into one verdict. Pre-#260 / pre-#262 engine; the live deployment gate is `docs/PRODUCTION_READINESS.md`. |
| `2026-05/SOUNDNESS_REVIEW_2026-05-26.md` | `docs/` | Second-pass critical re-verification (PR #229). Equity-beta-dominance and BKNG-concentration findings now folded into `docs/PRODUCTION_READINESS.md` §1 headline. |
| `2026-05/PREDICTIVE_VALIDITY_REVIEW.md` | `docs/` | PR #197 meta-verification of S22 + S27 (P1–P9). ρ ≈ 0.22 floor carried forward in `docs/VERIFICATION_INDEX_2026-05-28.md`. |
| `2026-05/RELIABILITY_ARC_REVIEW.md` | `docs/` | PR #194 independent verification of the reliability arc (S18 / S19 / S20). "PASS-with-caveat" carried forward in `docs/VERIFICATION_INDEX_2026-05-28.md`. |
| `2026-05/AUDIT_OF_AUDIT_REVIEW.md` | `docs/` | PR #195 meta-verification of `archive/2026-05/TERMINAL_A_AUDIT.md`. "22/22 SOLID, 0 §2 breaches missed" carried forward in `docs/VERIFICATION_INDEX_2026-05-28.md`. |
| `2026-05/ENGINE_SUBSYSTEM_AUDIT.md` | `docs/` | Structural read-through audit of 46 `engine/` + 10 `advisors/` files. "No new bugs" finding carried forward in `docs/VERIFICATION_INDEX_2026-05-28.md`. |
| `2026-05/TERMINAL_A_AUDIT.md` | `docs/` | Independent engineering audit of Terminal A's 22-PR coordinated run on board #113. Per-PR detail; tally carried forward in `docs/VERIFICATION_INDEX_2026-05-28.md`. |
| `2026-05/SESSION_REPORT_2026-05-26.md` | `docs/` | Machine-readable session ledger for the 2026-05-26 deployment-readiness campaign. Superseded by `docs/VERIFICATION_INDEX_2026-05-28.md` as the campaign-level reference. |
| `2026-05/ENGINE_REALISM_VERIFICATION_2026-05-26.md` | `docs/` | 2026-05-26 realism + reliability battery against `origin/main` @ 9f0afaf. Pre-#260 / pre-#262 engine snapshot; superseded on the live surface by `docs/REALISM_VERIFICATION_2026-05-28.md` (post-F4 + R9 + R10). |
| `2026-05/optionsengine_audit_2026-05-17.md` | `docs/` | Accuracy audit of the (also-archived) `OptionsEngine.txt` walkthrough. Point-in-time, paired with `2026-05/OptionsEngine.txt`. |
| `2026-05/data_inventory_2026-05-17.md` | `docs/` | Point-in-time data-inventory analysis report. |

## 2026-06 — D27 repo restructure (docs/ pass)

| Archived file | Original path | Reason |
|---|---|---|
| `2026-06/DATA_SPECIFICATION.md` | `docs/` | Aspirational partitioned-Parquet data-layer design (2026-03-19) that self-declares it does not match on-disk reality. The current authorities are `docs/DATA_POLICY.md` (procedures + tiers) and `docs/DATA_INVENTORY.md` (verified census). |

See `DECISIONS.md` D27 for the restructure rationale.

## 2026-07-28 — docs/ top-level structure run (filed by artifact vintage per Operator ruling)

Dated, completed campaign/audit/verification reports moved out of the
`docs/` top level so a stateless agent can judge currency from location.
Classification evidence: the 2026-07-28 docs-structure run (worklog
fragment `docs/worklog/` `docs-structure`; 108-file classification table
in the run record). Nothing deleted; live-surface references were updated
in the same commit as each move.

| Archived file | Original path | Reason |
|---|---|---|
| `2026-05/REPO_EFFICIENCY_AUDIT.md` | `docs/` | Repo-efficiency audit whose executable output became `docs/REPO_MAP.md` (the live router); safe tier executed 2026-05-30. |
| `2026-06/ADVERSARIAL_WEAKNESS_REVIEW_2026-06-15.md` | `docs/` | Self-declared point-in-time 9-dimension adversarial review; fixes shipped separately (2026-06/07 remediation waves). |
| `2026-06/DATA_ACQUISITION_PLAN_2026-06-14.md` | `docs/` | Dated Bloomberg-lab pull compilation; live pull-side plan is `docs/DATA_ACQUISITION_ROADMAP.md` + `docs/BLOOMBERG_PULL_LIST.md`. |
| `2026-06/DATA_LAYER_ACTIVATION_ROADMAP.md` | `docs/` | Data-layer activation plan; landed as PRs #332-#337. Design contract survives in `docs/DATA_LAYER_DEEP_READ_DESIGN.md`. |
| `2026-06/bloomberg_refresh_runbook.md` | `docs/` | Pre-salvage Bloomberg refresh runbook (2026-06-08 batch decision); salvage completed 2026-07-04 (#477), data current census in `docs/DATA_POLICY.md` §5. |
| `2026-07/DATA_SUFFICIENCY_REVIEW_2026-07-21.md` | `docs/` | Dated pull-vs-wire-vs-blocked data-sufficiency review (2026-07-21), complete; worklog-only citations. |

## 2026-09 — restart structure pass (Track F)

Archived under the 2026-09-16/17 Operator rulings (`DECISIONS.md` D29;
`docs/RESTART_PLAN_2026-09-16.md` §7a). Nothing deleted from the archive;
live-surface references were updated in the same commit as each move.

| Archived file | Original path | Reason |
|---|---|---|
| `2026-09/PROJECT_STATE_WIP_2026-05_to_2026-07.md` | `PROJECT_STATE.md` §3 | The dated May–July 2026 "Work in progress" narrative (≈500 lines, newest-first), moved verbatim so the live state doc carries only the items still open. |
| `2026-09/NEWS_REDESIGN_CAMPAIGN.md` | `docs/` | Tracking doc of the 2026-05 news-architecture campaign (D18 severance + structured layers). Superseded 2026-09-16 when every news implementation was removed (D29); kept as the record of what was tried. |
| `2026-09/TRADINGVIEW_MCP_INTEGRATION.md` | `docs/` | Design contract for the MCP-driven chart provider (D12/D13). The provider, its `tv`-CLI client and the analyst workspace were removed 2026-09-17 (D30); kept as the design record. |

## 2026-12-30 — unused files removed from the current version

169 files that no program, test, automatic check or open plan uses were removed. Git keeps every one of
them. Older reports, the change log and work notes still name some of them. To read such a file, use the
last commit of `main` that holds it:

```
git show 73cacace:<path>
git ls-tree -r --name-only 73cacace -- <folder>
```

| Removed | Files | What they were |
|---|---|---|
| `docs/verification_artifacts/`: 39 files of `campaign_2026-05-31/`, all of `brain_audit_2026-06-11/`, `efix_ab_2026-06-10/`, `real_premium_rail_audit_2026-06-27/`, `s402_drift_attribution_2026-06-28/`, `skew_edge_selection_2026-06-28/`, `vnv_2026-06-01/`, and the loose files with their readme | 105 | Scripts and outputs of finished checks. |
| `docs/`: seven `HEAVY_VERIFY_2026-05-31_*` reports (I2, I3, I4, I5, I8, I10 and the I11 specification), `HEAVY_R10_STRICT_SCALE.md`, `PHASE1_E_TRIO_EXECUTION_SPEC.md`, `THETA_INSTRUCTIONS.md`, `THETA_LARDER_SCOPE.md`, `THETA_PULL_AUDIT_2026-06-15.md`, `audits/SURVIVORSHIP_DELTA_2026-07-15.md` | 13 | Finished reports and plans. `docs/THETA_USAGE.md` is the Theta guide. |
| `scripts/`: the Excel way of pulling Bloomberg data (`*_formulas.txt`, the `.vba` and `.bas` files, `bloomberg_smoke.py`, `process_bloomberg_exports.py`), `download_yf_ohlcv.py`, `download_yf_options.py`, `transaction_costs_demo.py`, `vnv_funnel_tier_report.py` | 14 | Replaced by the `pull_*.py` scripts, or finished. |
| `staging/`: `blue_chips/`, `casy/`, `currency_refresh/`, `dividend_pit/`, `per_name/pull_snapshot_bdp.py`, `short_interest/` | 12 | One-time pulls that are in the dataset, and older copies of scripts in `scripts/`. |
| `dashboard/src/components/ui/`: `badge`, `card`, `input`, `scroll-area` | 4 | Screen parts that no screen used. |
| `archive/` | 21 | Old reports and start files that no current file named. Their rows are gone from the tables above. |
