---
id: quote-scale
title: Refuse option prices on another scale than the stock price
kind: fix
status: in-flight
terminal: desktop
pr:
decisions: [D31]
date: 2026-12-30
headline: a stored option price is refused in all three rankings when its day's quotes show a stock price more than 3% off; the calculated price is used and marked, and the old quotes of NVDA and CSX are rescaled for their splits
surface: [engine/wheel_runner.py, engine/data_connector.py]
---

## Goal
No ranking may rest on a stored option price that does not fit the stock price. On 2026-03-16 one covered call on HON
(63 days) showed an expected value of +$21,787.

The stock prices are adjusted for every split, stock dividend and spin-off. The stored option quotes are raw, and the
engine adjusted them only for rows named "Stock Split". On 15,987 of 293,632 stock-days (5.4%) the two were more than
3% apart.

## What we tried
- **One strike per expiry** for the comparison. A list whose premiums are in cents escaped on 0.9% of the days: where
  call and put are equal, a wrong unit of both cancels out. Five strikes find it on every day.
- **Catching errors inside the check.** Dropped: a silent failure would switch the protection off. Instead the loader
  reads `dte`, `strike` and `mid` as numbers when a file holds them as text; without that, one such file would have
  stopped a ranking (found by Codex, #630, message 15). In all 154 stored files they are numbers already.

## What worked
- `MarketDataConnector.option_quote_scale` reads the stock price from the quotes: strike + call - put, at the five
  strikes nearest the money of each expiry of 7 to 45 days.
- It also reads the unit of the option prices from the 15 strikes nearest the money. A factor of 3 or more either way
  counts as a wrong unit, for example cents for dollars (Codex, #630, message 15).
- `wheel_runner._usable_real_premium` refuses a stored price more than 3% off. All three rankings use it, keep the
  calculated price, and say so: `premium_source`, `premium_check` (`ok`, `refused_scale`, `not_checked`, `none`) and
  `attrs["quote_refusals"]`. A strangle has one of each per leg.
- A "Stock Dividend" counts as a split with the factor 1 + ratio. In the stored period this touches NVDA (4, 2021-07-20)
  and CSX (3, 2021-06-29) only. Their old quotes now fit on all 2,126 days.

## What didn't
- **Spin-offs are not repaired.** The file of corporate actions holds no price factor for them, and none is guessed.
  The refusal does the work. The factor below is what the quotes show, not a source:

  | Stock | Event the engine leaves out | Quotes are too large by |
  | --- | --- | --- |
  | GE | spin-offs 2019-02-26, 2023-01-04, 2024-04-02 | 1.26 to 1.67 |
  | HON | spin-offs 2025-10-30 and 2026-06-29; see below | 2.13, then 2.0 |
  | EXC | spin-off 2022-02-02 | 1.40 |
  | WDC | spin-off 2025-02-24 | 1.33 |
  | T | spin-off 2022-04-11 | 1.33 |
  | FDX | spin-off 2026-06-01 | 1.24 |
  | MMM | spin-off 2024-04-01 | 1.20 |
  | DHR | spin-off 2023-10-02 | 1.13 |
  | CMCSA | spin-off 2026-01-05 | 1.07 |
  | PFE | spin-off 2020-11-17 | 1.06 |
  | MRK | spin-off 2021-06-03 | 1.05 |
  | IBM | spin-off 2021-11-04 | 1.05 |

  HON's factor of 2 is the engine's own. It applies the reverse split of 2026-06-29 (0.5) but not the spin-off of the
  same day, which cancels it. On 148 days (2025-10-31 to 2026-06-04) the stored quotes fit the stock price within 1%
  before that step. The +$21,787 comes from it, not from a bad market price. Its repair is a task of its own.

  Proposal: take each factor from a source that gives both the raw and the adjusted close of the day before the event.
- META's quotes before 2022 are another company's. The refusal stops them; they are not removed.
- **The limit refuses a few sound prices.** 52 lone stock-days over 3% are most likely real, 20 of them in March 2020
  (0.8% of that month's days). 79 more, in runs of HOOD, SMCI, SPGI and PGR, may be real too. Such a candidate is ranked
  on its calculated price, clearly marked.

- **"Refused" means "not checked against the market", never "now right".** The calculated price has its own error. On the
  seven days, against sound stored prices, it is about 8% too high for calls and 8% too low for puts (medians; single
  options differ far more). It is wrong where the stored volatility jumps for one day: AMZN on 2026-03-16 reads 84, the
  days around it 30 to 35; JNJ and ORLY jump the same day.
- **The check judges the day's list, not the single contract.** GILD on 2021-03-15, call 67.5 for 2021-04-01: bid 0.11,
  ask 2.30, stored at 1.205, while two weeks more cost 0.605. The list fits, so the quote is used, and it stands in the
  new top ten.
- **Doubled or halved option prices with right strikes can pass.** The unit is read from call minus put, which must fall
  by one dollar per dollar of strike. Tried on the 279,415 stock-days within 3%, with every option price multiplied: by
  100, 10, 0.1 or 0.01, none passes; by 5, 17 days; by 3, 17%; by 2, 83%; by 0.5, 98%. The stored data shows no doubled
  prices: the fall is at most 1.32. On 64 days it is 0.36 to 0.67, unevenly from strike to strike, so not by one factor;
  a limit of 1.5 would find doubled prices, but refuse these 64 days. With fewer than three pairs in every expiration
  the unit is not read; no sound stored day is like that.
- **Interest and dividends are not taken out.** The highest interest rate in the stored data, 5.49%, moves the price the
  options show by 0.67% in 45 days. From about 24% interest a sound list would be refused.

## How we fixed it
See "What worked". A refused quote leaves the calculated price that is used when there is no quote. An expected value can
fall or rise by that, and every candidate still goes through `EVEngine.evaluate`.

## Evidence
- `tests/test_option_quote_scale.py`: 81 tests, no data needed. With the refusal switched off, 42 of them fail. On the
  old engine all fail, because they look at the new columns and functions.
- Seven past days, 154 stocks, old engine against new: in the ten best covered calls a price on a wrong scale held 60 of 70
  places, now none; in the ten best strangles 26 of 70, now none. Highest EV among the ten covered calls on 2024-05-15:
  $20,529 before, $246 after; on 2026-03-16: $21,765 before, $766 after. The ten best puts are unchanged on every day.
- The EV changed in 337 rows, all on stock-days a separate count had marked: 308 fell, 29 rose. Six went from below zero
  to above it (4 puts, 2 strangles, now $4 to $57), because the wrong price had been too low; 183 went the other way. All 17
  refused puts rose and so did two refused GE strangles; no refused covered call did. The other 10 are NVDA.
  Three strangles (MMM, WDC) appear and one covered call (NVDA) disappears: the engine drops an option of $0.05 or less.
- The four backtest replays, on `main` (`fcaa8de`) and on this branch: all 582 numbers are identical. They never found a
  stored price (223,730 looks), so they show only that nothing else changed. All four fail against the numbers saved in
  July, on `main` in the same way. This branch ran at `c7ed3ff`; the engine changes since then act only on a stored price
  that was found.
- The check on all 293,632 stored stock-days refuses 14,217 (4.8%). The rule for wrong units changes no verdict there; the
  seven days and today's ranking are the same with it. With all prices times 100 it refuses every sound day (279,415);
  times 10, 0.1 and 0.01 every one tried (27,872 each).
- AAPL, MSFT and GOOGL: none of 270 rows refused; largest distance on any day 2.65%.
- Today's ranking, 3,206 rows: every old value is the same.

## Do not rely on these saved results
They priced covered calls with stored quotes, before this repair:
- `docs/verification_artifacts/trader500k/W05_rail` and `W09_rail`;
- what `docs/TRADER_500K_RELIABILITY_2026-07.md` says about these two, section 4 above all.

No saved result with strangles on stored quotes was found. The files record the price source for puts only, so how many of
their calls were wrong is not known.

## Unresolved / handoff
- Why the four replays no longer give the numbers saved in July. Not looked into. One candidate: they ask FRED for credit
  spreads, and FRED now gives them only from 2023-12-31.
- The ranking asks FRED again on every call, and goes on without the figure when no answer comes, with no warning.
- Named by the Risk Engineer, not approved and not started: a check of the single quote, the one-day jumps in the stored
  volatility, and `premium_source` on the dashboard, which does not show it.
- The factors for the twelve spin-off stocks.
- `tests/test_option_premium_accessor.py::test_distill_real_aapl_partition` fails with the real data root, on `main` too:
  it looks for an AAPL folder of 2023 that is not at that place.
