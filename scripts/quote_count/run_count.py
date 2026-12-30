"""Count over the stored quotes the engine reads. Opens the dataset for reading only.

python run_count.py <engine folder> <data root> <out folder> [workers] [TICKER,TICKER...]
"""

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ENGINE, ROOT, OUT = sys.argv[1], sys.argv[2], Path(sys.argv[3])
os.environ.update(
    SWE_DATA_ROOT=ROOT, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", ARROW_NUM_THREADS="2"
)
sys.path.insert(0, ENGINE)
sys.path.insert(1, str(Path(__file__).parent))

import logging  # noqa: E402

import count_quotes as cq  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

logging.disable(logging.WARNING)
DELTAS = (0.30, 0.25, 0.20, 0.15)
GRID = [("put default", "put", d, (0.25,)) for d in (35,)]
GRID += [("put 7-28 days", "put", d, (0.25,)) for d in (7, 14, 21, 28)]
GRID += [("call grid", "call", d, DELTAS) for d in (21, 35, 49, 63)]
GRID += [("strangle put", "put", d, DELTAS) for d in (21, 35, 49, 63)]
CONN = None


def conn():
    global CONN
    if CONN is None:
        from engine.data_connector import MarketDataConnector

        CONN = MarketDataConnector()
    return CONN


def inputs(ticker: str) -> pd.DataFrame:
    """Per trading day what the engine knows: close, volatility (at most 30 days old), rate, dividend yield."""
    c = conn()
    px = c.get_ohlcv(ticker)
    if px is None or px.empty:
        return pd.DataFrame(
            columns=["s", "n", "iv", "r", "div"], index=pd.DatetimeIndex([]), dtype=float
        )
    px = px[~px.index.duplicated(keep="last")].sort_index()
    out = pd.DataFrame(
        {"s": px["close"].astype(float), "n": np.arange(1, len(px) + 1)}, index=px.index
    )
    h = c.get_iv_history(ticker)
    iv = (
        h[["hist_put_imp_vol", "hist_call_imp_vol"]].mean(axis=1)
        if len(h)
        else pd.Series(dtype=float)
    )
    iv = iv.where(iv <= 3.0, iv / 100.0)
    iv = iv.where((iv > 0) & (iv <= 5))
    iv = iv[~iv.index.duplicated(keep="last")]
    out["iv"] = (
        iv.reindex(out.index, method="ffill", tolerance=pd.Timedelta(days=30))
        if len(iv)
        else np.nan
    )
    out["r"] = [c.get_risk_free_rate(d.date().isoformat()) for d in out.index]
    month, div = out.index.to_period("M"), {}
    for m in month.unique():
        v = (c.get_fundamentals(ticker, as_of=m.end_time.date().isoformat()) or {}).get(
            "dividend_yield"
        ) or 0.0
        v = float(v) / 100.0
        div[m] = v if np.isfinite(v) and 0 <= v <= 0.30 else 0.0
    out["div"] = [div[m] for m in month]
    return out


def one(ticker: str) -> dict:
    t0 = time.time()
    raw = conn()._load_option_premium(ticker)[
        ["date", "expiration", "strike", "right", "bid", "ask", "mid"]
    ]
    q = cq.prepare(raw)
    conn()._option_premium_cache.clear()
    x = inputs(ticker)
    f = cq.classify(q, x["s"])
    row = {"ticker": ticker, "quotes": len(q), "first": q["date"].min(), "last": q["date"].max()}
    row |= {k: int(f[k].sum()) for k in f}
    row["any_certain"] = int(f[list(cq.CERTAIN)].any(axis=1).sum())
    row["any_suspicious"] = int(f[list(cq.SUSPICIOUS)].any(axis=1).sum())
    flagged = f[list(cq.CERTAIN + cq.SUSPICIOUS)].any(axis=1)
    by_day = (
        pd.DataFrame(
            {
                "quotes": 1,
                "certain": f[list(cq.CERTAIN)].any(axis=1),
                "suspicious": f[list(cq.SUSPICIOUS)].any(axis=1),
            }
        )
        .groupby(q["date"])
        .sum()
    )
    by_day = by_day.join(cq.scale_by_day(q, x["s"]))
    if len(x):
        row["quotes_on_days_without_trading"] = int(
            (f["no_stock_price"] & q["date"].between(x.index.min(), x.index.max())).sum()
        )
    row["days_not_comparable"] = int(
        by_day["scale_off"].isna().sum()
        + (by_day["options_say"].isna() | by_day["close"].isna()).sum()
    )
    row["days"], row["days_scale_off"] = len(by_day), int(by_day["scale_off"].sum())
    off = q["date"].map(by_day["scale_off"]).fillna(False).to_numpy(bool)
    row["certain_or_suspicious_on_scale_off_days"] = int((flagged & off).sum())

    # Examples of every kind for a look by eye: the first, the middle and the last hit.
    ex = []
    for k in cq.KINDS:
        hit = np.flatnonzero(f[k])
        for i in {int(hit[0]), int(hit[len(hit) // 2]), int(hit[-1])} if len(hit) else ():
            ex.append(
                {
                    "ticker": ticker,
                    "kind": k,
                    **q.iloc[i].to_dict(),
                    "close": x["s"].get(q["date"].iloc[i], np.nan),
                }
            )

    # The quotes the engine would really take.
    pk, used, asked = cq.Picker(q), [], dict.fromkeys([g[0] for g in GRID], 0)
    x = x[(x["n"] >= 504) & x["iv"].notna()]
    x = x[(x.index >= q["date"].min()) & (x.index <= q["date"].max())]
    for day, s, iv, r, div in zip(x.index, x["s"], x["iv"], x["r"], x["div"], strict=True):
        d64 = np.datetime64(day, "D")
        for name, right, dte, deltas in GRID:
            for delta in deltas:
                k = cq.strike_for(right, s, iv, r, div, dte, delta)
                if k is None:
                    continue
                asked[name] += 1
                i = pk.pick(d64, dte, right, k)
                if i is not None:
                    used.append((name, day, dte, delta, k, i))
    u = pd.DataFrame(used, columns=["use", "day", "dte", "delta", "asked_strike", "i"])
    g = pd.concat(
        [u, q.iloc[u["i"]].reset_index(drop=True), f.iloc[u["i"]].reset_index(drop=True)], axis=1
    )
    g["scale_off"] = off[u["i"]]
    g.insert(0, "ticker", ticker)
    g["thin"] = g["mid"] <= 0.05  # the ranker drops these
    kinds = list(cq.KINDS)
    g["any_certain"], g["any_suspicious"] = (
        g[list(cq.CERTAIN)].any(axis=1),
        g[list(cq.SUSPICIOUS)].any(axis=1),
    )
    g["taken"] = True
    sums = kinds + ["scale_off", "no_stock_price", "any_certain", "any_suspicious", "taken"]
    tot = (
        g[~g["thin"].astype(bool)]
        .astype(dict.fromkeys(sums, int))
        .groupby("use")[sums]
        .sum()
        .reindex(list(asked), fill_value=0)
    )
    tot["thin"] = g[g["thin"].astype(bool)].groupby("use").size().reindex(tot.index, fill_value=0)
    tot["asked"] = pd.Series(asked)
    tot = tot.rename_axis("use").reset_index().assign(ticker=ticker)
    keep = ~g["thin"].astype(bool) & (
        g[list(cq.CERTAIN + cq.SUSPICIOUS) + ["empty_market", "scale_off"]].any(axis=1)
    )
    for name, frame in {
        "used": tot,
        "used_flagged": g[keep],
        "days": by_day.reset_index().assign(ticker=ticker),
        "examples": pd.DataFrame(ex),
    }.items():
        frame.to_csv(OUT / name / f"{ticker}.csv", index=False)
    row["seconds"] = round(time.time() - t0, 1)
    pd.DataFrame([row]).to_csv(OUT / "stored" / f"{ticker}.csv", index=False)
    return row


if __name__ == "__main__":
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    names = (
        sys.argv[5].split(",")
        if len(sys.argv) > 5
        else sorted(p.stem for p in Path(ROOT, "data_processed/option_premium").glob("*.parquet"))
    )
    for n in ("stored", "used", "used_flagged", "days", "examples"):
        (OUT / n).mkdir(parents=True, exist_ok=True)
    t0, bad = time.time(), 0
    with ProcessPoolExecutor(workers) as ex:
        for name, fut in [(n, ex.submit(one, n)) for n in names]:
            try:
                r = fut.result()
                print(
                    f"{time.time() - t0:6.0f} s  {name:6s} {r['quotes']:>9,} quotes  certain {r['any_certain']:,}  suspicious {r['any_suspicious']:,}  scale-off days {r['days_scale_off']}/{r['days']}  ({r['seconds']} s)",
                    flush=True,
                )
            except Exception as e:  # noqa: BLE001 - one stock must not end the count; it is named and counted
                bad += 1
                print(
                    f"{time.time() - t0:6.0f} s  {name:6s} FAILED {type(e).__name__}: {e}",
                    flush=True,
                )
    print(
        f"done: {len(names) - bad} of {len(names)} stocks, {bad} failed, {time.time() - t0:.0f} s"
    )
