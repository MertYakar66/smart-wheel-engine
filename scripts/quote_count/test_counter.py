"""Made-up quotes with known faults. Every kind must be found exactly where it was put, and nowhere else."""

import os
import sys

import count_quotes as cq
import numpy as np
import pandas as pd

DAY, EXP = pd.Timestamp("2024-03-01"), pd.Timestamp("2024-04-05")
S = 100.0


def clean(day=DAY, exp=EXP, s=S) -> pd.DataFrame:
    """A chain with sane prices: worth more the deeper in the money, spread of 10 cents."""
    rows = []
    for k in np.arange(70.0, 131.0, 5.0):
        for right in ("call", "put"):
            inner = max(s - k, 0.0) if right == "call" else max(k - s, 0.0)
            mid = inner + 3.0 * np.exp(-abs(k - s) / 10.0) + 0.05
            rows.append((day, exp, k, right, round(mid - 0.05, 2), round(mid + 0.05, 2)))
    q = pd.DataFrame(rows, columns=["date", "expiration", "strike", "right", "bid", "ask"])
    q["mid"] = (q["bid"] + q["ask"]) / 2
    return q


def found(q: pd.DataFrame, close=S) -> dict[str, list]:
    q = cq.prepare(q)
    f = cq.classify(q, pd.Series({DAY: close}) if close else None)
    return {
        k: [(q["right"][i], q["strike"][i]) for i in np.flatnonzero(f[k])] for k in f if f[k].any()
    }


def change(right, strike, bid, ask, **kw):
    q = clean()
    at = (q["right"] == right) & (q["strike"] == strike)
    q.loc[at, ["bid", "ask"]] = [bid, ask]
    q["mid"] = (q["bid"] + q["ask"]) / 2
    return q


CASES = {
    "clean": (clean(), {}),
    "bid above ask": (change("put", 90.0, 1.30, 1.10), {"bid_above_ask": [("put", 90.0)]}),
    "negative bid": (change("put", 70.0, -0.10, 0.20), {"negative": [("put", 70.0)]}),
    "ask zero, bid above zero": (change("put", 90.0, 1.12, 0.0), {"ask_missing": [("put", 90.0)]}),
    "price missing": (change("put", 90.0, np.nan, 1.20), {"value_missing": [("put", 90.0)]}),
    "put above its strike": (
        change("put", 130.0, 131.0, 132.0),
        {"put_above_strike": [("put", 130.0)]},
    ),
    "call above the stock": (
        change("call", 70.0, 101.0, 102.0),
        {"call_above_stock": [("call", 70.0)]},
    ),
    "below intrinsic, dearest strike": (
        change("put", 130.0, 28.9, 29.1),
        {"below_intrinsic": [("put", 130.0)], "ask_below_intrinsic": [("put", 130.0)]},
    ),
    "a wide quote around intrinsic": (
        change("put", 130.0, 28.4, 30.2),
        {"below_intrinsic": [("put", 130.0)]},
    ),
    "almost no buyer, ask large": (
        change("put", 95.0, 0.2, 3.6),
        {"empty_market": [("put", 95.0)]},
    ),
    "just inside the tolerance": (change("put", 130.0, 29.45, 29.65), {}),
    "one put in cents": (
        change("put", 85.0, 67.0, 77.0),
        {"neighbour_x20": [("put", 85.0)], "neighbour_order": [("put", 85.0)]},
    ),
    "one call in cents": (
        change("call", 115.0, 67.0, 77.0),
        {"neighbour_x20": [("call", 115.0)], "neighbour_order": [("call", 115.0)]},
    ),
    "a put dearer than the next strike": (
        change("put", 90.0, 2.4, 2.5),
        {"neighbour_order": [("put", 90.0)]},
    ),
    "bid zero is real": (change("put", 70.0, 0.0, 0.05), {"bid_zero": [("put", 70.0)]}),
    "bid zero, ask large": (
        change("put", 95.0, 0.0, 3.8),
        {"bid_zero": [("put", 95.0)], "empty_market": [("put", 95.0)]},
    ),
}
bad = 0
for name, (q, want) in CASES.items():
    got = found(q)
    good = got == want
    bad += not good
    print(
        "ok  " if good else "BAD ", name, "" if good else f"\n     wanted {want}\n     found  {got}"
    )

both = pd.concat([clean(), change("put", 90.0, 1.0, 1.05).query("right == 'put' and strike == 90")])
same = pd.concat([clean(), clean().query("right == 'put' and strike == 90")])
off = clean()
off.loc[3, "mid"] += 1
whole = clean()
whole[["bid", "ask", "mid"]] *= 100
extra = {
    "the same contract twice, other price": found(both)
    == {"twice_other_price": [("put", 90.0)] * 2},
    "the same contract twice, same price": found(same) == {"twice_same_price": [("put", 90.0)] * 2},
    "stored middle is not the middle": list(found(off)) == ["mid_not_middle"],
    "no stock price: said so, not judged": set(found(clean(), None)) == {"no_stock_price"},
    "a whole list in cents: every quote of it": len(found(whole)["chain_off"]) == len(whole) == 26,
    "one bad quote does not condemn its list": "chain_off"
    not in found(change("put", 130.0, 131.0, 132.0)),
    "options know the stock price": abs(cq.implied_stock_price(clean()).iloc[0] - S) < 0.2,
    "two chains do not mix": found(pd.concat([clean(), clean(exp=EXP + pd.Timedelta(days=7))]))
    == {},
}
days = pd.bdate_range("2024-02-26", periods=6)
six = cq.prepare(pd.concat([clean(day=d) for d in days]))
closes = pd.Series([S, S / 4, S / 1.05, S / 1.02, S * 2, np.nan], index=days)
scale = cq.scale_by_day(six, closes)["scale_off"].tolist()
extra["scale: 4 times, 5% and half are found; right, 2% and no price are not"] = scale == [
    False,
    True,
    True,
    False,
    True,
    False,
]
for name, good in extra.items():
    bad += not good
    print("ok  " if good else "BAD ", name)

# The engine's own function against the copy of it, on made-up files. Needs the engine (first argument: its folder).
if len(sys.argv) > 1:
    import tempfile
    from datetime import timedelta
    from pathlib import Path

    folder = Path(tempfile.mkdtemp())
    os.environ["SWE_DATA_ROOT"] = str(folder)
    sys.path.insert(0, sys.argv[1])
    from engine.data_connector import OPTION_PREMIUM_COLUMNS, MarketDataConnector
    from engine.wheel_runner import _resolve_real_premium

    rng = np.random.default_rng(3)
    parts = []
    for day in pd.bdate_range("2024-01-02", "2024-04-30"):
        for exp in pd.date_range("2024-01-05", "2024-08-02", freq="7D"):
            if 0 <= (exp - day).days <= 75 and rng.random() > 0.35:
                part = clean(day, exp)
                parts.append(part[rng.random(len(part)) > 0.3])
    q = pd.concat(parts, ignore_index=True)
    q.loc[rng.random(len(q)) < 0.05, ["bid", "ask", "mid"]] = 0.0
    q["dte"] = (q["expiration"] - q["date"]).dt.days
    for c in OPTION_PREMIUM_COLUMNS:
        if c not in q:
            q[c] = 0.0
    (folder / "rail").mkdir()
    q[list(OPTION_PREMIUM_COLUMNS)].to_parquet(folder / "rail" / "ZZ.parquet", index=False)
    conn = MarketDataConnector()
    conn._option_premium_dir = folder / "rail"
    q = cq.prepare(q)
    picker, same_pick, none = cq.Picker(q), 0, 0
    tries = 3000
    for _ in range(tries):
        day = pd.Timestamp(rng.choice(pd.bdate_range("2024-01-02", "2024-05-15")))
        dte, right = int(rng.choice([7, 14, 21, 28, 35, 49, 63])), str(rng.choice(["put", "call"]))
        strike = round(float(rng.uniform(60, 140)) * 2) / 2
        e = _resolve_real_premium(
            conn, "ZZ", day.date() + timedelta(days=dte), strike, right, day.date().isoformat(),
            spot_date=day, dte_target=dte,
        )  # fmt: skip
        i = picker.pick(np.datetime64(day, "D"), dte, right, strike)
        none += e is None
        same_pick += (e is None and i is None) or (
            e is not None and i is not None
            and (e["expiration"], e["strike"], e["mid"]) == (q["expiration"][i], q["strike"][i], q["mid"][i])
        )  # fmt: skip
    good = same_pick == tries and 300 < none < tries - 300
    bad += not good
    print(
        "ok  " if good else "BAD ",
        f"the copy picks as the engine does: {same_pick} of {tries} ({none} times no quote)",
    )
print("ALL GOOD" if not bad else f"{bad} BAD")
sys.exit(bool(bad))
