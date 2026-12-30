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
    "stored middle is not the middle": found(off) == {"mid_not_middle": [("put", 75.0)]},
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

# From Codex's first review (#630, message 10).
gone = clean()
gone.loc[gone["strike"] == 90.0, "mid"] = np.nan  # finite bid and ask, stored middle missing
extra["a missing middle is marked"] = found(gone) == {
    "value_missing": [("call", 90.0), ("put", 90.0)]
}
only = gone[gone["strike"] == 90.0]
extra["a day with only a missing middle has no answer, and does not stop the count"] = (
    cq.scale_by_day(only, pd.Series({DAY: S}))[["comparable", "scale_off"]].iloc[0].tolist()
    == [False, False]
)
pair = pd.DataFrame(
    [(DAY, EXP, 100.0, r, m) for r, m in (("call", 3.0), ("put", 3.0))],
    columns=["date", "expiration", "strike", "right", "mid"],
)
edge = [
    bool(cq.scale_by_day(pair.assign(strike=k), pd.Series({DAY: 100.0}))["scale_off"].iloc[0])
    for k in (97.0, 103.0, 96.99, 103.01)
]
extra["scale: exactly 3% apart is not marked, a cent more is"] = edge == [False, False, True, True]
extra["premiums in cents: the list is marked, the scale of the strikes is not"] = (
    len(found(whole)["chain_off"]) == 26
    and not cq.scale_by_day(cq.prepare(whole), pd.Series({DAY: S}))["scale_off"].iloc[0]
)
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
        i = picker.pick(day, dte, right, strike)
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

    # The cases Codex found, each through the engine's own function and through the copy.
    base = clean(pd.Timestamp("2024-03-01"), pd.Timestamp("2024-04-05"))
    base = base[(base["right"] == "call") & base["strike"].between(100, 110)]
    base["dte"] = 35
    for c in OPTION_PREMIUM_COLUMNS:
        if c not in base:
            base[c] = 0.0
    odd = base.copy()
    odd.loc[odd["strike"] == 110.0, "strike"] = np.nan
    ended = pd.concat([base, base.assign(expiration=pd.NaT)])
    cases = {
        "plain": (base, True),
        "stored days 46 for a target of 35": (base.assign(dte=46), False),
        "stored days 45": (base.assign(dte=45), True),
        'the label "C"': (base.assign(right="C"), False),
        "an expiration at 16:00": (
            base.assign(expiration=base["expiration"] + pd.Timedelta(hours=16)),
            False,
        ),
        "a date at 16:00": (base.assign(date=base["date"] + pd.Timedelta(hours=16)), False),
        "a missing strike beside the right one": (odd, True),
        "every strike missing": (base.assign(strike=np.nan), False),
        "an expiration missing": (ended, True),
        "a missing middle": (base.assign(mid=np.nan), False),
    }
    for name, (frame, takes) in cases.items():
        conn._option_premium_cache["ZZ"] = frame[list(OPTION_PREMIUM_COLUMNS)].reset_index(
            drop=True
        )
        e = _resolve_real_premium(
            conn, "ZZ", pd.Timestamp("2024-04-05").date(), 105.0, "call", "2024-03-01",
            spot_date=pd.Timestamp("2024-03-01"), dte_target=35,
        )  # fmt: skip
        frame = cq.prepare(frame)
        i = cq.Picker(frame).pick(pd.Timestamp("2024-03-01"), 35, "call", 105.0)
        good = (e is not None) == (i is not None) == takes and (
            i is None or frame["strike"][i] == e["strike"] == 105.0
        )
        bad += not good
        print(
            "ok  " if good else "BAD ",
            "engine and copy agree:",
            name,
            "" if good else f"engine {e}, copy {i}",
        )

    # What the engine knew on a day: a dividend that comes later must not count earlier.
    out = tempfile.mkdtemp()
    sys.argv = ["run_count.py", sys.argv[1], str(folder), out]
    import run_count as rc

    class Known:
        """Three days of a made-up stock; the dividend yield goes from 0 to 4 percent on the third."""

        days = pd.DatetimeIndex(["2024-03-13", "2024-03-14", "2024-03-15"])

        def get_ohlcv(self, ticker):
            return pd.DataFrame({"close": 100.0}, index=self.days)

        def get_iv_history(self, ticker, end_date=None):
            v = pd.DataFrame({"hist_put_imp_vol": 25.0, "hist_call_imp_vol": 25.0}, index=self.days)
            return v[:end_date]

        def get_risk_free_rate(self, as_of):
            return 0.04

        def get_fundamentals(self, ticker, as_of=None):
            return {"dividend_yield": 4.0 if as_of >= "2024-03-15" else 0.0}

    x = rc.inputs(Known(), "ZZ")
    asked = [rc.asked_strike("put", v.s, v.iv, v.r, v["div"], 35, 0.25) for _, v in x.iterrows()]
    good = x["div"].tolist() == [0.0, 0.0, 0.04] and asked == [95.5, 95.5, 95.0]
    good &= (
        rc.asked_strike("put", 90.86, 0.25, 0.04, 0.01, 35, 0.25) == 86.5
    )  # the engine's own rounding
    bad += not good
    print(
        "ok  " if good else "BAD ",
        "each day uses only what was known then",
        "" if good else f"{x} {asked}",
    )
print("ALL GOOD" if not bad else f"{bad} BAD")
sys.exit(bool(bad))
