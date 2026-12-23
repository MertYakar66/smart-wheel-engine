# Laptop setup — rehydrate the engine from scratch

Use this when you move to a new machine. The code is in this repo; the data
is not (`DECISIONS.md` D31). A new machine fills its data root from the
Operator's copy (`docs/DATA_POLICY.md` §6). The Theta subscription has lapsed
(D34), so Theta data cannot be pulled again.

> **Pulling Bloomberg from a lab box?** Not possible today: the Bloomberg
> Terminal is no longer available, and `docs/FRESH_LAB_BOX_SETUP.md` is retired
> as written (2026-10-09). It is rewritten first if a lab box is used again.

---

## 1. Clone + Python env

```bash
git clone https://github.com/MertYakar66/smart-wheel-engine.git
cd smart-wheel-engine
git checkout main

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

---

## 2. Secrets — configure `.env`

```bash
cp .env.example .env
```

Fill in only the keys you actually use. The Bloomberg-CSV pipeline needs
none; the news-provider keys (`POLYGON_API_KEY` / `FINNHUB_API_KEY` /
`BENZINGA_API_KEY`) went with the news stacks on 2026-09-16 (D29).

No other key is required, and no broker credential: the engine places no
orders (`OPERATING_MODEL.md` §7, brokerage safety). The read-only IBKR Flex
credentials of the dashboard's portfolio page never leave the desktop
(`CLAUDE.md` §7).

---

## 3. Theta Terminal

> **The subscription has lapsed** (D34, 2026-09-26): Theta cannot be pulled
> again, and these steps apply only if it is renewed. The Theta data already
> pulled is kept in the data root (`data_processed/theta/`).

1. Install the Terminal tray app on the laptop (same Java `.jar` you used here).
2. Log in with your subscription.
3. Confirm it's reachable:
   ```bash
   python -c "import socket; s=socket.socket(); s.settimeout(1); s.connect(('127.0.0.1', 25503)); print('UP')"
   ```

The tier it had (recorded in the last probe, before it lapsed):
- **Works:** stock EOD, option chain lists + snapshots, option history
  (EOD / quote / trade / OI / greeks/IV), index EOD covering 9 symbols
  (VIX / VIX9D / VIX3M / VIX6M / VVIX / VXN / SKEW / OVX / GVZ) at
  ≤365-day request windows, with up to ~1y of lookback before the
  per-symbol tier gate kicks in (older windows return `403 Requesting
  index history requiring a {VALUE,STANDARD,PROFESSIONAL} subscription`)
- **Blocked:** futures (no UX1-UX8), index snapshots/OHLC, stock realtime
- **Missing on v3:** corporate actions; MOVE (ICE rates index, not in
  Theta v3 coverage — yfinance fallback in `pull_vol_indices.py` handles it)

---

## 4. Fill the data root (the data is not in git)

The data is not pulled again on a new machine. Theta cannot be pulled (D34),
and no puller runs against a real source before D40's first update (D40 point
1). Fill the data root from the Operator's copy instead, by
`docs/DATA_POLICY.md` §6 (first fill), and point `SWE_DATA_ROOT` at it.

If the feature-store shards were not copied, rebuild them from the filled root
(local data only, all 500 S&P names, ~15 min):

```bash
python scripts/backfill_features.py --workers 6 --force
```

---

## 5. Verify

```bash
python scripts/feature_smoke_test.py        # the feature smoke test
python -m pytest tests/ -m "not backtest_regression" -q   # the fast lane
```

Expect 0 FAIL on the smoke test. Its SKIPs are mostly for tiers you don't have
(futures, realtime snapshots), and its counts change with the data present, so
read its summary line rather than a fixed number. A bare `pytest` also runs the
4-to-5-hour backtest-regression lane.

---

## What's already in git (no action needed)

- All engine code, scripts, tests
- `data/DATA_MANIFEST.json`, the checksum ledger of the datasets it lists (144
  files; the local-only stores, such as the Theta corpus, are not in it). The data
  itself is not in git (D31: untracked on 2026-09-23, the staging CSVs on
  2026-10-19, #600)

## What is NOT in git (it comes from the data root, `docs/DATA_POLICY.md` §6)

- every dataset: the Bloomberg CSVs, `data_raw/`, and the rest (D31)
- `data/features/` — 1.2 GB derived shards
- `data_processed/theta/**` — Theta pulls
- `data_processed/vol_indices*.parquet` — vol index history
- `data_processed/theta_capabilities.json` — probe output
- `.env` — secrets (gitignored; re-create from `.env.example`)

---

## No pull routine on the laptop

There is none. No puller runs against a real source before D40's first update
(D40 point 1), and the desktop is the home of every dataset (D31).

---

## 6. TradingView

Only the engine bridge remains (Pine indicator + webhook + optional
screenshots): see `docs/TRADINGVIEW_INTEGRATION.md`. The MCP-driven analyst
workspace and its CDP launchers were removed on 2026-09-17 (`DECISIONS.md` D30).
