"""Count option quotes no market can show. Reads only; changes no quote and no engine code.

Two parts:
  classify()  marks each stored quote with the kinds of fault it shows (no engine code, no model);
  Picker      repeats the engine's choice of a stored quote for one stock, day, horizon and strike.

The engine works in split-adjusted prices, so quotes reach classify() as the engine loads them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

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
        f["value_missing"] = np.isnan(bid) | np.isnan(ask) | np.isnan(strike)
        f["bid_above_ask"] = (bid > ask) & (ask > 0)
        f["negative"] = (bid < 0) | (ask < 0)
        f["ask_missing"] = (bid > 0) & ((ask == 0) | np.isnan(ask))
        f["put_above_strike"] = put & (mid > strike)
        f["mid_not_middle"] = (
            np.abs(q["mid"].to_numpy(float) - mid) > 0.006 if "mid" in q else np.zeros(len(q), bool)
        )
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
    """
    near = q[(q["expiration"] - q["date"]).dt.days.between(7, 45)]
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
    """Per day: the close, the stock price the options show, and whether the two are on another scale."""
    out = pd.DataFrame(index=pd.DatetimeIndex(sorted(q["date"].unique()), name="date"))
    out["close"], out["options_say"] = (
        close.reindex(out.index),
        implied_stock_price(q).reindex(out.index),
    )
    out["scale_off"] = (out["options_say"] / out["close"] - 1).abs() > SCALE
    return out


def strike_for(
    right: str, s: float, iv: float, r: float, div: float, dte: int, delta: float
) -> float | None:
    """The strike the engine asks for: Black-Scholes delta, rounded to half a dollar, inside its bracket."""
    t = max(dte, 1) / 365.0
    x = delta * np.exp(div * t)
    if not (0 < x < 1) or not (iv > 0 and s > 0):
        return None
    d1 = norm.ppf(1.0 - x) if right == "put" else norm.ppf(x)
    k = s * np.exp((r - div + 0.5 * iv * iv) * t - d1 * iv * np.sqrt(t))
    lo, hi = (0.5, 0.99) if right == "put" else (1.01, 2.0)
    if not (lo * s <= k <= hi * s):
        return None
    k = round(k * 2) / 2
    return k if (0 < k < s if right == "put" else k > s) else None


class Picker:
    """The engine's choice in ``_resolve_real_premium``: nearest expiry within 7 days, nearest strike within 3%."""

    def __init__(self, q: pd.DataFrame) -> None:
        self.k = q["strike"].to_numpy(float)
        self.mid = q["mid"].to_numpy(float)
        d, e = q["date"].to_numpy("datetime64[D]"), q["expiration"].to_numpy("datetime64[D]")
        put = (q["right"] == "put").to_numpy()
        cut = np.flatnonzero((d[1:] != d[:-1]) | (e[1:] != e[:-1]) | (put[1:] != put[:-1])) + 1
        a, b = np.concatenate(([0], cut)), np.concatenate((cut, [len(q)]))
        self.block = (
            {(d[i], e[i], bool(put[i])): (i, j) for i, j in zip(a, b, strict=True)}
            if len(q)
            else {}
        )
        first = pd.Series(d).groupby(e).min() if len(q) else pd.Series(dtype="datetime64[ns]")
        self.exp = first.index.to_numpy("datetime64[D]")
        self.first = first.to_numpy("datetime64[D]")

    def pick(self, day: np.datetime64, dte: int, right: str, strike: float) -> int | None:
        """Row number of the quote the engine takes, or None when it takes none."""
        gap = np.abs((self.exp - (day + np.timedelta64(dte, "D"))).astype(int))
        gap = np.where(self.first <= day, gap, 10**6)
        if not len(gap) or gap.min() > 7:
            return None
        span = self.block.get((day, self.exp[int(gap.argmin())], right == "put"))
        if span is None:
            return None
        diff = np.abs(self.k[span[0] : span[1]] - strike)
        i = int(diff.argmin())
        row = span[0] + i
        return row if diff[i] <= 0.03 * strike and self.mid[row] > 0 else None
