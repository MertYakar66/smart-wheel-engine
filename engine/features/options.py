"""Options-specific features."""

import numpy as np
import pandas as pd

# Import canonical pricing functions to avoid duplication
from engine.option_pricer import black_scholes_delta as _bs_delta


class OptionsFeatures:
    """Compute options-specific features for wheel strategy."""

    @staticmethod
    def put_call_volume_ratio(put_volume: pd.Series, call_volume: pd.Series) -> pd.Series:
        """Put/Call volume ratio."""
        return put_volume / call_volume.replace(0, np.nan)

    @staticmethod
    def put_call_oi_ratio(put_oi: pd.Series, call_oi: pd.Series) -> pd.Series:
        """Put/Call open interest ratio."""
        return put_oi / call_oi.replace(0, np.nan)

    @staticmethod
    def oi_change(oi: pd.Series) -> pd.Series:
        """Daily change in open interest."""
        return oi.diff()

    @staticmethod
    def oi_change_pct(oi: pd.Series) -> pd.Series:
        """Percentage change in open interest."""
        return oi.pct_change()

    @staticmethod
    def unusual_volume_score(
        volume: pd.Series,
        window: int = 20,
        threshold: float = 2.0,
    ) -> pd.Series:
        """
        Unusual volume score.

        Score > threshold indicates unusual activity.

        Args:
            volume: Options volume
            window: Lookback for average
            threshold: Standard deviations for "unusual"

        Returns:
            Z-score of current volume (NaN when std == 0)
        """
        avg = volume.rolling(window).mean()
        std = volume.rolling(window).std()
        # Guard against division by zero
        return (volume - avg) / std.replace(0, np.nan)

    @staticmethod
    def iv_skew(iv_put: pd.Series, iv_call: pd.Series) -> pd.Series:
        """
        IV skew (put IV - call IV at same delta).

        Positive skew = puts more expensive (bearish sentiment).
        """
        return iv_put - iv_call

    @staticmethod
    def iv_crush_expected(
        iv_current: pd.Series,
        iv_historical_post_event: pd.Series,
    ) -> pd.Series:
        """
        Expected IV crush after event.

        Args:
            iv_current: Current IV
            iv_historical_post_event: Average post-event IV

        Returns:
            Expected IV drop
        """
        return iv_current - iv_historical_post_event

    @staticmethod
    def black_scholes_delta(
        spot: float,
        strike: float,
        time_to_expiry: float,
        volatility: float,
        risk_free_rate: float = 0.05,
        is_call: bool = True,
        dividend_yield: float = 0.0,
    ) -> float:
        """
        Black-Scholes delta with continuous dividend yield.

        Delegates to the canonical implementation in engine.option_pricer
        to ensure consistency across the codebase.

        Args:
            spot: Current stock price
            strike: Option strike price
            time_to_expiry: Time to expiration in years
            volatility: Implied volatility (annualized)
            risk_free_rate: Risk-free interest rate
            is_call: True for call, False for put
            dividend_yield: Continuous dividend yield

        Returns:
            Option delta
        """
        option_type = "call" if is_call else "put"
        return _bs_delta(
            S=spot,
            K=strike,
            T=time_to_expiry,
            r=risk_free_rate,
            sigma=volatility,
            option_type=option_type,
            q=dividend_yield,
        )

    @staticmethod
    def expected_move(
        spot: float,
        iv: float,
        days_to_expiry: int,
    ) -> float:
        """
        Expected move based on implied volatility.

        Args:
            spot: Current stock price
            iv: Implied volatility (annualized)
            days_to_expiry: Days to expiration

        Returns:
            Expected move in dollars
        """
        return spot * iv * np.sqrt(days_to_expiry / 365)

    def compute_flow_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute options flow features.

        Args:
            df: DataFrame with options data

        Returns:
            DataFrame with flow features added
        """
        result = df.copy()

        # Basic ratios
        result["pc_volume_ratio"] = self.put_call_volume_ratio(
            result["put_volume"], result["call_volume"]
        )
        result["pc_oi_ratio"] = self.put_call_oi_ratio(result["put_oi"], result["call_oi"])

        # OI changes
        result["call_oi_change"] = self.oi_change(result["call_oi"])
        result["put_oi_change"] = self.oi_change(result["put_oi"])
        result["call_oi_change_pct"] = self.oi_change_pct(result["call_oi"])
        result["put_oi_change_pct"] = self.oi_change_pct(result["put_oi"])

        # Unusual activity
        result["unusual_call_vol"] = self.unusual_volume_score(result["call_volume"])
        result["unusual_put_vol"] = self.unusual_volume_score(result["put_volume"])

        # Total options activity
        result["total_volume"] = result["call_volume"] + result["put_volume"]
        result["total_oi"] = result["call_oi"] + result["put_oi"]

        # Volume to OI ratio (indicates new positions vs closing)
        result["volume_oi_ratio"] = result["total_volume"] / result["total_oi"].replace(0, np.nan)

        return result
