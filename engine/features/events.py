"""
Event Volatility Features - Earnings and macro event modeling

Events are where wheel strategy can win or lose big:
- Earnings: IV ramps up, then crushes
- Macro: FOMC, CPI cause vol spikes

This module models event behavior for optimal positioning.
"""

import numpy as np
import pandas as pd


class EventVolatility:
    """
    Model event-driven volatility behavior.

    Key patterns:
    1. Pre-event IV ramp
    2. Post-event IV crush
    3. Price gap distribution
    4. Event surprise magnitude

    Use these to decide:
    - Avoid selling into events (high gap risk)
    - Sell after events (capture crush)
    - Size positions around events
    """

    @staticmethod
    def days_to_event(
        dates: pd.DatetimeIndex,
        event_dates: pd.Series,
    ) -> pd.Series:
        """
        Calculate days until next event for each date.

        Vectorized implementation using searchsorted for O(N log M) complexity
        instead of O(N * M) loop-based approach.

        Returns:
            Series with days to next event (0 on event day, NaN after last event)
        """
        if len(event_dates) == 0:
            return pd.Series(np.nan, index=dates)

        # Convert to numpy arrays for vectorized operations
        dates_arr = pd.to_datetime(dates).values.astype("datetime64[D]")
        events_arr = pd.to_datetime(event_dates).sort_values().values.astype("datetime64[D]")

        # Find index of next event for each date using searchsorted
        # searchsorted returns index where element would be inserted to maintain order
        # 'left' means: index where date would go, so events_arr[idx] >= date
        next_event_idx = np.searchsorted(events_arr, dates_arr, side="left")

        # Initialize result with NaN
        result = np.full(len(dates), np.nan)

        # For valid indices (not past last event), compute days difference
        valid_mask = next_event_idx < len(events_arr)
        result[valid_mask] = (
            (events_arr[next_event_idx[valid_mask]] - dates_arr[valid_mask])
            .astype("timedelta64[D]")
            .astype(float)
        )

        return pd.Series(result, index=dates)

    @staticmethod
    def days_since_event(
        dates: pd.DatetimeIndex,
        event_dates: pd.Series,
    ) -> pd.Series:
        """
        Calculate days since last event for each date.

        Vectorized implementation using searchsorted for O(N log M) complexity
        instead of O(N * M) loop-based approach.

        Returns:
            Series with days since last event (0 on event day, NaN before first event)
        """
        if len(event_dates) == 0:
            return pd.Series(np.nan, index=dates)

        # Convert to numpy arrays for vectorized operations
        dates_arr = pd.to_datetime(dates).values.astype("datetime64[D]")
        events_arr = pd.to_datetime(event_dates).sort_values().values.astype("datetime64[D]")

        # Find index where date would be inserted (right side)
        # This gives us: events_arr[idx-1] <= date < events_arr[idx]
        # So the last event on or before date is at index (idx - 1)
        next_event_idx = np.searchsorted(events_arr, dates_arr, side="right")

        # The previous event is at index (next_event_idx - 1)
        prev_event_idx = next_event_idx - 1

        # Initialize result with NaN
        result = np.full(len(dates), np.nan)

        # For valid indices (not before first event), compute days difference
        valid_mask = prev_event_idx >= 0
        result[valid_mask] = (
            (dates_arr[valid_mask] - events_arr[prev_event_idx[valid_mask]])
            .astype("timedelta64[D]")
            .astype(float)
        )

        return pd.Series(result, index=dates)

    @staticmethod
    def iv_ramp(
        iv: pd.Series,
        days_to_event: pd.Series,
        ramp_window: int = 10,
    ) -> pd.Series:
        """
        Measure IV ramp into event.

        IV typically increases as event approaches.

        Returns:
            IV change over ramp window (positive = ramping up)
        """
        # Only measure when event is approaching
        mask = (days_to_event > 0) & (days_to_event <= ramp_window)
        ramp = iv.diff(ramp_window)
        ramp[~mask] = np.nan
        return ramp

    @staticmethod
    def iv_crush(
        iv: pd.Series,
        days_since_event: pd.Series,
        crush_window: int = 3,
    ) -> pd.Series:
        """
        Measure IV crush after event.

        IV typically drops sharply after event resolves.

        Returns:
            IV change post-event (negative = crush)
        """
        # Only measure right after event
        mask = (days_since_event >= 0) & (days_since_event <= crush_window)
        crush = iv.diff(crush_window)
        crush[~mask] = np.nan
        return crush

    @staticmethod
    def price_gap(
        close: pd.Series,
        open_next: pd.Series,
    ) -> pd.Series:
        """
        Calculate overnight price gap.

        For earnings: gap between close before and open after announcement.
        """
        return (open_next - close) / close

    @staticmethod
    def event_zone_flag(
        days_to_event: pd.Series,
        danger_zone: int = 7,
    ) -> pd.Series:
        """
        Flag position relative to event.

        Returns:
            -1 = Danger zone (avoid new positions)
             0 = Normal
        (1, the post-event opportunity zone, is not set here: it needs the days
        since the event, which are handled separately.)
        """
        flag = pd.Series(0, index=days_to_event.index)

        # Danger zone: event within N days
        flag[days_to_event <= danger_zone] = -1
        flag[days_to_event == 0] = -1  # Event day

        # Opportunity zone: right after event (use days_since)
        # This needs days_since_event, handled separately

        return flag

    @staticmethod
    def post_event_drift(
        returns: pd.Series,
        days_since_event: pd.Series,
        drift_window: int = 10,
    ) -> pd.Series:
        """
        Post-event price drift.

        Captures continuation after initial gap.
        PEAD (Post-Earnings Announcement Drift) is well-documented.
        """
        mask = (days_since_event >= 1) & (days_since_event <= drift_window)
        cumulative_return = returns.rolling(drift_window).sum()
        drift = cumulative_return.copy()
        drift[~mask] = np.nan
        return drift

    def compute_earnings_features(
        self,
        df: pd.DataFrame,
        earnings_dates: pd.Series,
        iv_col: str = "atm_iv",
        close_col: str = "close",
        open_col: str = "open",
    ) -> pd.DataFrame:
        """
        Compute all earnings-related features.

        Args:
            df: DataFrame with price and IV data
            earnings_dates: Series of earnings announcement dates
            iv_col: Column name for IV
            close_col: Column name for close price
            open_col: Column name for open price

        Returns:
            DataFrame with earnings features
        """
        result = df.copy()
        dates = pd.DatetimeIndex(result.index)

        # Days to/from earnings
        result["days_to_earnings"] = self.days_to_event(dates, earnings_dates)
        result["days_since_earnings"] = self.days_since_event(dates, earnings_dates)

        # IV dynamics around earnings
        result["earnings_iv_ramp"] = self.iv_ramp(
            result[iv_col], result["days_to_earnings"], ramp_window=10
        )
        result["earnings_iv_crush"] = self.iv_crush(
            result[iv_col], result["days_since_earnings"], crush_window=3
        )

        # Gap analysis
        result["overnight_gap"] = self.price_gap(result[close_col], result[open_col].shift(-1))

        # Event zone
        result["earnings_zone"] = self.event_zone_flag(result["days_to_earnings"], danger_zone=7)

        # Post-event drift
        returns = result[close_col].pct_change()
        result["post_earnings_drift"] = self.post_event_drift(
            returns, result["days_since_earnings"], drift_window=10
        )

        return result
