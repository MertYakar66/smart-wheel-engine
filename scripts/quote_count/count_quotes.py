"""Count option quotes no market can show. Reads only; changes no quote and no engine code.

Two parts:
  classify()  marks each stored quote with the kinds of fault it shows (no engine code, no model);
  Picker      repeats the engine's choice of a stored quote for one stock, day, horizon and strike
              (_resolve_real_premium in engine/wheel_runner.py and the two connector calls it makes).

The engine works in split-adjusted prices, so quotes reach classify() as the engine loads them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ABS_TOL = 0.10  # dollars
REL_TOL = 0.005  # share of the stock price; the larger of the two is the tolerance
NEIGHBOUR = (
    20.0  # a mid this many times that of the strike next to it, which must be the dearer one
)
SCALE = 0.03  # the options' own idea of the stock price may differ this much from the close

CERTAIN = (
    "bid_above_ask",
    "negative",
    "ask_missing",
    "put_above_strike",
    "mid_not_middle",
    "value_missing",
)
SUSPICIOUS = (
    "call_above_stock",
    "below_intrinsic",
    "ask_below_intrinsic",
    "neighbour_x20",
    "neighbour_order",
    "twice_other_price",
    "chain_off",
)
REAL = ("bid_zero", "empty_market", "twice_same_price")  # possible in a real market
KINDS = CERTAIN + SUSPICIOUS + REAL


def prepare(q: pd.DataFrame) -> pd.DataFrame:
    """Sort into chains: one block per (date, expiration, right), strikes ascending."""
    return q.sort_values(["date", "expiration", "right", "strike"], kind="stable").reset_index(
        drop=True
    )


def classify(q: pd.DataFrame, close: pd.Series | None) -> pd.DataFrame:
    """One column of True/False per kind, for a frame that prepare() sorted.

    ``close`` is the stock's closing price by day, or None. Without a price of that very day the
    two kinds that need it stay False, and ``no_stock_price`` is True.
    """
    bid, ask, strike = (q[c].to_numpy(float) for c in ("bid", "ask", "strike"))
    put = (q["right"] == "put").to_numpy()
    mid = (bid + ask) / 2.0
    s = q["date"].map(close).to_numpy(float) if close is not None else np.full(len(q), np.nan)
    tol = np.maximum(ABS_TOL, REL_TOL * s)
    f: dict[str, np.ndarray] = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        stored = q["mid"].to_numpy(float) if "mid" in q else mid
        f["value_missing"] = ~(
            np.isfinite(bid) & np.isfinite(ask) & np.isfinite(strike) & np.isfinite(stored)
        )
        f["bid_above_ask"] = (bid > ask) & (ask > 0)
        f["negative"] = (bid < 0) | (ask < 0)
        f["ask_missing"] = (bid > 0) & ((ask == 0) | np.isnan(ask))
        f["put_above_strike"] = put & (mid > strike)
        f["mid_not_middle"] = np.abs(stored - mid) > 0.006
        f["call_above_stock"] = ~put & (mid > s + tol)
        inner = np.where(put, strike - s, s - strike)
        f["below_intrinsic"] = mid < np.maximum(inner, 0.0) - tol
        f["ask_below_intrinsic"] = ask < np.maximum(inner, 0.0) - tol
        f["bid_zero"] = (bid == 0) & (ask > 0)
        f["empty_market"] = (
            (bid >= 0) & (ask >= 1.0) & (bid <= ask / 4)
        )  # the middle price means little

        # Neighbours in one chain. A put with a higher strike, and a call with a lower one, is worth at least as much.
        n = len(q)
        same = np.zeros(n, bool)  # row i and row i + 1 are in one chain
        same_k = np.zeros(n, bool)  # ... and have one strike: the same contract on the same day
        if n > 1:
            d, e = q["date"].to_numpy(), q["expiration"].to_numpy()
            same[:-1] = (d[1:] == d[:-1]) & (e[1:] == e[:-1]) & (put[1:] == put[:-1])
            same_k[:-1] = same[:-1] & (strike[1:] == strike[:-1])
        nxt, prv = np.minimum(np.arange(n) + 1, n - 1), np.maximum(np.arange(n) - 1, 0)
        j = np.where(put, nxt, prv)  # the neighbour that must be the dearer one
        ok = np.where(put, same & ~same_k, same[prv] & ~same_k[prv] & (np.arange(n) > 0))
        f["neighbour_x20"] = ok & (mid >= 1.0) & (mid[j] > 0) & (mid >= NEIGHBOUR * mid[j])
        f["neighbour_order"] = ok & (ask[j] > 0) & (bid > ask[j] + np.maximum(0.05, 0.02 * bid))
        differs = np.zeros(n, bool)
        differs[:-1] = same_k[:-1] & ((bid[1:] != bid[:-1]) | (ask[1:] != ask[:-1]))
        equal = same_k & ~differs
        f["twice_other_price"] = differs | np.concatenate(([False], differs[:-1]))[:n]
        f["twice_same_price"] = equal | np.concatenate(([False], equal[:-1]))[:n]
    # A whole list in cents: its cheap options look normal one by one, so the list is judged as one.
    over = pd.Series(f["put_above_strike"] | f["call_above_stock"])
    f["chain_off"] = (
        over.groupby([q["date"].to_numpy(), q["expiration"].to_numpy()])
        .transform("mean")
        .to_numpy()
        >= 0.25
    )
    out = pd.DataFrame(f)
    out["no_stock_price"] = np.isnan(s)
    return out


def implied_stock_price(q: pd.DataFrame) -> pd.Series:
    """The stock price the options themselves show each day: strike + call - put where the two are closest.

    Interest and dividends over at most 45 days are left out; they move the result by about half a percent.
    It is a check of the scale of strikes, not of premiums: where call and put are equal, a wrong unit of both
    cancels out. A list whose premiums are in cents is found by ``chain_off``.
    A pair with a missing price is left out. A day without a usable pair has no answer.
    """
    near = q[
        (q["expiration"] - q["date"]).dt.days.between(7, 45)
        & np.isfinite(q["mid"])
        & np.isfinite(q["strike"])
    ]
    c, p = (
        near[near["right"] == r][["date", "expiration", "strike", "mid"]] for r in ("call", "put")
    )
    m = c.merge(p, on=["date", "expiration", "strike"], suffixes=("_c", "_p"))
    if m.empty:
        return pd.Series(dtype=float)
    m["gap"] = (m["mid_c"] - m["mid_p"]).abs()
    m = m.loc[m.groupby(["date", "expiration"])["gap"].idxmin()]
    m["s"] = m["strike"] + m["mid_c"] - m["mid_p"]
    return m.groupby("date")["s"].median()


def scale_by_day(q: pd.DataFrame, close: pd.Series) -> pd.DataFrame:
    """Per day: the close, the stock price the options show, and whether the two are more than 3% apart.

    ``comparable`` is False when one of the two is missing; ``scale_off`` is then False and means nothing.
    """
    out = pd.DataFrame(index=pd.DatetimeIndex(sorted(q["date"].unique()), name="date"))
    out["close"], out["options_say"] = (
        close.reindex(out.index),
        implied_stock_price(q).reindex(out.index),
    )
    out["comparable"] = np.isfinite(out["close"]) & np.isfinite(out["options_say"])
    # In dollars, with a hair of room, so that a gap of exactly 3% is not judged by rounding.
    out["scale_off"] = (out["options_say"] - out["close"]).abs() > SCALE * out["close"] + 1e-6
    return out


class Picker:
    """The engine's choice: nearest expiry within 7 days, then nearest strike within 3%, on the asked day only."""

    def __init__(self, q: pd.DataFrame) -> None:
        self.k = q["strike"].to_numpy(float)
        self.mid = q["mid"].to_numpy(float)
        self.dte = (
            q["dte"].to_numpy() if "dte" in q else (q["expiration"] - q["date"]).dt.days.to_numpy()
        )
        d, e, r = q["date"], q["expiration"], q["right"].to_numpy(object)
        dv, ev = d.to_numpy("datetime64[ns]"), e.to_numpy("datetime64[ns]")
        n = len(q)
        cut = (
            np.flatnonzero((dv[1:] != dv[:-1]) | (ev[1:] != ev[:-1]) | (r[1:] != r[:-1])) + 1
            if n
            else np.array([], int)
        )
        a, b = np.concatenate(([0], cut)), np.concatenate((cut, [n]))
        # Keys keep the stored time of day and the stored label: the engine compares with midnight and "put" or "call".
        self.block = {(dv[i], ev[i], r[i]): (i, j) for i, j in zip(a, b, strict=True)} if n else {}
        first = pd.Series(dv).groupby(ev).min() if n else pd.Series(dtype="datetime64[ns]")
        first = first[first.index.notna()]
        self.exp, self.first = (
            first.index.to_numpy("datetime64[ns]"),
            first.to_numpy("datetime64[ns]"),
        )

    def pick(self, day, dte: int, right: str, strike: float) -> int | None:
        """Row number of the quote the engine takes, or None when it takes none."""
        day = np.datetime64(pd.Timestamp(day).normalize(), "ns")
        seen = self.first <= day
        if not seen.any():
            return None
        one_day = np.timedelta64(1, "D")
        gap = np.abs(np.floor((self.exp - (day + dte * one_day)) / one_day))
        best = int(np.where(seen, gap, np.inf).argmin())
        if gap[best] > 7:
            return None
        midnight = self.exp[best].astype("datetime64[D]").astype("datetime64[ns]")
        span = self.block.get((day, midnight, right))
        if span is None:
            return None
        diff = np.abs(self.k[span[0] : span[1]] - strike)
        if np.isnan(diff).all():
            return None
        row = span[0] + int(np.nanargmin(diff))
        if abs(self.k[row] - strike) > 0.03 * strike or not self.mid[row] > 0:
            return None
        return row if abs(int(self.dte[row]) - dte) <= 10 else None
