"""
Master Data Pipeline

Orchestrates loading all Bloomberg data, validates it, and provides
a unified interface for the rest of the engine.

Supports TWO data formats:
1. Consolidated CSVs (sp500_ohlcv.csv, sp500_earnings.csv, etc.)
2. Per-ticker CSVs in subdirectories (ohlcv/AAPL.csv, earnings/AAPL.csv, etc.)

The pipeline auto-detects which format is available.

Usage:
    from data.pipeline import DataPipeline

    pipeline = DataPipeline()
    pipeline.load_all()              # Load everything
    pipeline.validate()              # Check data quality
    pipeline.status()                # Print what's loaded

    # Access data
    ohlcv = pipeline.get_ohlcv("AAPL")
    options = pipeline.get_options("AAPL")
    iv_rank = pipeline.get_iv_rank("AAPL")
    div_yield = pipeline.get_dividend_yield("AAPL")
    rfr = pipeline.get_risk_free_rate()
"""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from engine import paths

from .bloomberg_loader import (
    BLOOMBERG_DIR,
    build_sector_map,
    compute_iv_rank,
    get_annual_dividend_yield,
    get_current_risk_free_rate,
    load_all_dividends,
    load_all_earnings,
    load_all_iv_history,
    load_all_ohlcv,
    load_all_options,
    load_bloomberg_fundamentals,
    load_bloomberg_rates,
)

# Try to import consolidated loader
try:
    from .consolidated_loader import ConsolidatedBloombergLoader

    CONSOLIDATED_AVAILABLE = True
except ImportError:
    CONSOLIDATED_AVAILABLE = False

logger = logging.getLogger(__name__)


@dataclass
class DataStatus:
    """Status of loaded data."""

    ohlcv_tickers: int = 0
    ohlcv_total_days: int = 0
    options_tickers: int = 0
    options_total_contracts: int = 0
    earnings_tickers: int = 0
    earnings_total_quarters: int = 0
    dividends_tickers: int = 0
    iv_history_tickers: int = 0
    rates_loaded: bool = False
    rates_days: int = 0
    fundamentals_loaded: bool = False
    fundamentals_companies: int = 0

    def summary(self) -> str:
        """Formatted status report."""
        lines = [
            "Data Pipeline Status",
            "=" * 50,
            f"OHLCV:        {self.ohlcv_tickers} tickers, {self.ohlcv_total_days:,} total days",
            f"Options:      {self.options_tickers} tickers, {self.options_total_contracts:,} contracts",
            f"Earnings:     {self.earnings_tickers} tickers, {self.earnings_total_quarters} quarters",
            f"Dividends:    {self.dividends_tickers} tickers",
            f"IV History:   {self.iv_history_tickers} tickers",
            f"Rates:        {'Loaded' if self.rates_loaded else 'NOT LOADED (using 5% default)'} ({self.rates_days} days)",
            f"Fundamentals: {'Loaded' if self.fundamentals_loaded else 'NOT LOADED (using hardcoded sectors)'} ({self.fundamentals_companies} companies)",
        ]

        # Warnings
        warnings = []
        if self.ohlcv_tickers == 0:
            warnings.append("CRITICAL: No OHLCV data — nothing will work")
        if self.options_tickers == 0:
            warnings.append("WARNING: No options data — cannot build trade universe")
        if self.iv_history_tickers == 0:
            warnings.append("WARNING: No IV history — IV rank signals disabled")
        if self.earnings_tickers == 0:
            warnings.append("INFO: No earnings data — earnings ML model disabled")

        if warnings:
            lines.append("")
            lines.extend(warnings)

        return "\n".join(lines)


class DataPipeline:
    """
    Unified data interface for the Smart Wheel Engine.

    Loads Bloomberg CSV data, validates, and provides clean access
    methods for every module in the engine.
    """

    def __init__(
        self,
        data_dir: str | None = None,
        tickers: list[str] | None = None,
        use_consolidated: bool | None = None,
    ):
        """
        Args:
            data_dir: Root Bloomberg data directory.
                      Default: data/bloomberg/
            tickers: Specific tickers to load (None = all available).
            use_consolidated: Force consolidated loader (True), per-ticker loader (False),
                            or auto-detect (None, default).
        """
        self.data_dir = paths.resolve(data_dir) if data_dir else paths.resolve(BLOOMBERG_DIR)
        self.tickers = tickers

        # Auto-detect data format
        self._use_consolidated = (
            self._detect_data_format() if use_consolidated is None else use_consolidated
        )
        self._consolidated_loader: ConsolidatedBloombergLoader | None = None

        # Data stores
        self._ohlcv: dict[str, pd.DataFrame] = {}
        self._options: dict[str, pd.DataFrame] = {}
        self._earnings: dict[str, pd.DataFrame] = {}
        self._dividends: dict[str, pd.DataFrame] = {}
        self._iv_history: dict[str, pd.DataFrame] = {}
        self._rates: pd.DataFrame | None = None
        self._fundamentals: pd.DataFrame | None = None

        # Cached computations
        self._iv_ranks: dict[str, float] = {}
        self._div_yields: dict[str, float] = {}
        self._sector_map: dict[str, str] = {}
        self._risk_free_rate: float | None = None

    def _detect_data_format(self) -> bool:
        """Detect if we have consolidated CSVs or per-ticker files."""
        # Check for consolidated files
        consolidated_files = [
            "sp500_ohlcv.csv",
            "sp500_earnings.csv",
            "sp500_vol_iv_full.csv",
        ]

        for f in consolidated_files:
            if (self.data_dir / f).exists():
                logger.info(f"Detected consolidated data format (found {f})")
                return True

        # Check for per-ticker directories
        per_ticker_dirs = ["ohlcv", "earnings", "options"]
        for d in per_ticker_dirs:
            dir_path = self.data_dir / d
            if dir_path.exists() and list(dir_path.glob("*.csv")):
                logger.info(f"Detected per-ticker data format (found {d}/ directory)")
                return False

        # Default to consolidated if available
        return CONSOLIDATED_AVAILABLE

    # ─── Loading ──────────────────────────────────────────────────

    def load_all(self) -> "DataPipeline":
        """Load all available Bloomberg data. Returns self for chaining."""
        logger.info(f"Loading all Bloomberg data from {self.data_dir}")

        if self._use_consolidated and CONSOLIDATED_AVAILABLE:
            self._load_consolidated()
        else:
            self._load_per_ticker()

        # Pre-compute derived values
        self._compute_iv_ranks()
        self._compute_div_yields()
        self._compute_sector_map()

        status = self.status()
        logger.info(f"\n{status.summary()}")
        return self

    def _load_consolidated(self) -> None:
        """Load data from consolidated CSV files."""
        logger.info("Using consolidated data loader")

        from .consolidated_loader import ConsolidatedBloombergLoader

        self._consolidated_loader = ConsolidatedBloombergLoader(
            data_dir=self.data_dir,
            auto_load=True,
        )

        # Copy data to internal stores
        for ticker in self._consolidated_loader.get_tickers():
            # OHLCV
            ohlcv = self._consolidated_loader.get_ohlcv(ticker)
            if ohlcv is not None and not ohlcv.empty:
                # Standardize column names (capitalize for compatibility)
                ohlcv = ohlcv.copy()
                ohlcv.columns = [
                    c.title() if c != "ticker_normalized" else c for c in ohlcv.columns
                ]
                self._ohlcv[ticker] = ohlcv

            # IV History
            iv_hist = self._consolidated_loader.get_iv_history(ticker)
            if iv_hist is not None and not iv_hist.empty:
                self._iv_history[ticker] = iv_hist

            # Earnings
            earnings = self._consolidated_loader.get_earnings(ticker)
            if earnings is not None and not earnings.empty:
                self._earnings[ticker] = earnings

            # Dividends
            dividends = self._consolidated_loader.get_dividends(ticker)
            if dividends is not None and not dividends.empty:
                self._dividends[ticker] = dividends

        # Treasury rates
        treasury = self._consolidated_loader.get_treasury()
        if treasury is not None:
            self._rates = treasury
            self._risk_free_rate = self._consolidated_loader.get_risk_free_rate()

        # Fundamentals - store as dict mapping ticker -> fundamentals dict
        for ticker in self._consolidated_loader.get_tickers():
            fund = self._consolidated_loader.get_fundamentals(ticker)
            if fund:
                self._sector_map[ticker] = fund.get("sector", "Unknown")

        logger.info(f"Loaded {len(self._ohlcv)} tickers from consolidated data")

    def _load_per_ticker(self) -> None:
        """Load data from per-ticker CSV files (legacy format)."""
        logger.info("Using per-ticker data loader")

        self.load_ohlcv()
        self.load_options()
        self.load_earnings()
        self.load_dividends()
        self.load_iv_history()
        self.load_rates()
        self.load_fundamentals()

    def load_ohlcv(self) -> None:
        """Load OHLCV price data."""
        ohlcv_dir = self.data_dir / "ohlcv"
        self._ohlcv = load_all_ohlcv(self.tickers, ohlcv_dir)

        # Also check legacy data_raw directory
        if not self._ohlcv:
            legacy_dir = paths.resolve("data_raw/ohlcv")
            if legacy_dir.exists():
                logger.info("Falling back to data_raw/ohlcv (legacy yfinance data)")
                self._ohlcv = load_all_ohlcv(self.tickers, legacy_dir)

    def load_options(self) -> None:
        """Load option chain data."""
        opts_dir = self.data_dir / "options"
        if not opts_dir.exists():
            return

        all_opts = load_all_options(self.tickers, data_dir=opts_dir)
        if all_opts.empty:
            return

        # Group by ticker
        for ticker, group in all_opts.groupby("ticker"):
            self._options[ticker] = group.reset_index(drop=True)

    def load_earnings(self) -> None:
        """Load earnings data."""
        earn_dir = self.data_dir / "earnings"
        if not earn_dir.exists():
            return

        all_earn = load_all_earnings(self.tickers, earn_dir)
        if all_earn.empty:
            return

        for ticker, group in all_earn.groupby("ticker"):
            self._earnings[ticker] = group.reset_index(drop=True)

    def load_dividends(self) -> None:
        """Load dividend data."""
        div_dir = self.data_dir / "dividends"
        if not div_dir.exists():
            return

        all_div = load_all_dividends(self.tickers, div_dir)
        if all_div.empty:
            return

        for ticker, group in all_div.groupby("ticker"):
            self._dividends[ticker] = group.reset_index(drop=True)

    def load_iv_history(self) -> None:
        """Load IV history data."""
        iv_dir = self.data_dir / "iv_history"
        self._iv_history = load_all_iv_history(self.tickers, iv_dir)

    def load_rates(self) -> None:
        """Load treasury rate data."""
        rates_dir = self.data_dir / "rates"
        self._rates = load_bloomberg_rates(rates_dir)
        if self._rates is not None:
            self._risk_free_rate = get_current_risk_free_rate(self._rates, fallback=0.05)

    def load_fundamentals(self) -> None:
        """Load company fundamentals."""
        fund_dir = self.data_dir / "fundamentals"
        self._fundamentals = load_bloomberg_fundamentals(fund_dir)

    # ─── Pre-computations ────────────────────────────────────────

    def _compute_iv_ranks(self) -> None:
        """Compute IV rank for all tickers with IV history."""
        for ticker, iv_df in self._iv_history.items():
            # Try consolidated format first (atm_iv column)
            if "atm_iv" in iv_df.columns:
                iv = iv_df["atm_iv"].dropna()
                if len(iv) >= 252:
                    current = iv.iloc[-1]
                    rank = (iv.iloc[-252:] < current).sum() / 252 * 100
                    self._iv_ranks[ticker] = float(rank)
            else:
                # Fall back to legacy format
                rank = compute_iv_rank(iv_df)
                if rank is not None:
                    self._iv_ranks[ticker] = rank

    def _compute_div_yields(self) -> None:
        """Compute dividend yields for all tickers."""
        # Use consolidated loader if available
        if self._consolidated_loader:
            for ticker in self._consolidated_loader.get_tickers():
                div_yield = self._consolidated_loader.get_dividend_yield(ticker)
                if div_yield and div_yield > 0:
                    self._div_yields[ticker] = div_yield
        else:
            # Fall back to legacy computation
            for ticker, div_df in self._dividends.items():
                ohlcv = self._ohlcv.get(ticker)
                if ohlcv is not None and not ohlcv.empty:
                    close_col = "Close" if "Close" in ohlcv.columns else "close"
                    spot = float(ohlcv.iloc[-1][close_col])
                    self._div_yields[ticker] = get_annual_dividend_yield(ticker, div_df, spot)

    def _compute_sector_map(self) -> None:
        """Build sector map from fundamentals."""
        # If using consolidated loader, sectors are already populated
        if self._consolidated_loader:
            return

        # Fall back to legacy
        if self._fundamentals is not None:
            self._sector_map = build_sector_map(self._fundamentals)

    # ─── Properties for direct access ────────────────────────────

    @property
    def ohlcv(self) -> dict[str, pd.DataFrame]:
        """Direct access to OHLCV data."""
        return self._ohlcv

    @property
    def iv_history(self) -> dict[str, pd.DataFrame]:
        """Direct access to IV history data."""
        return self._iv_history

    @property
    def earnings(self) -> dict[str, pd.DataFrame]:
        """Direct access to earnings data."""
        return self._earnings

    @property
    def dividends(self) -> dict[str, pd.DataFrame]:
        """Direct access to dividend data."""
        return self._dividends

    @property
    def options(self) -> dict[str, pd.DataFrame]:
        """Direct access to options data."""
        return self._options

    # ─── Access Methods ──────────────────────────────────────────

    def get_ohlcv(self, ticker: str) -> pd.DataFrame | None:
        """Get OHLCV DataFrame for a ticker."""
        return self._ohlcv.get(ticker)

    def get_spot_price(self, ticker: str, as_of: str | None = None) -> float | None:
        """
        Get spot price for a ticker.

        Args:
            ticker: Stock ticker.
            as_of: Date string (YYYY-MM-DD). None = latest.

        Returns:
            Close price or None.
        """
        df = self._ohlcv.get(ticker)
        if df is None or df.empty:
            return None

        if as_of:
            target = pd.to_datetime(as_of)
            df_sub = df[df["Date"] <= target]
            if df_sub.empty:
                return None
            return float(df_sub.iloc[-1]["Close"])

        return float(df.iloc[-1]["Close"])

    def get_options(self, ticker: str, min_dte: int = 0, max_dte: int = 999) -> pd.DataFrame | None:
        """
        Get option chain for a ticker, optionally filtered by DTE.

        Returns DataFrame with columns: strike, option_type, expiration,
        bid, ask, implied_vol, open_interest, volume, delta, mid_price, etc.
        """
        df = self._options.get(ticker)
        if df is None or df.empty:
            return None

        if "expiration" in df.columns and "date" in df.columns:
            df = df.copy()
            df["dte"] = (pd.to_datetime(df["expiration"]) - pd.to_datetime(df["date"])).dt.days
            df = df[(df["dte"] >= min_dte) & (df["dte"] <= max_dte)]

        return df

    def get_earnings(self, ticker: str) -> pd.DataFrame | None:
        """Get earnings history for a ticker."""
        return self._earnings.get(ticker)

    def get_dividends(self, ticker: str) -> pd.DataFrame | None:
        """Get dividend history for a ticker."""
        return self._dividends.get(ticker)

    def get_dividend_yield(self, ticker: str) -> float:
        """
        Get annualized dividend yield for BSM pricing.

        Returns 0.0 if no dividend data available.
        """
        return self._div_yields.get(ticker, 0.0)

    def get_iv_history(self, ticker: str) -> pd.DataFrame | None:
        """Get IV history DataFrame for a ticker."""
        return self._iv_history.get(ticker)

    def get_iv_rank(self, ticker: str) -> float | None:
        """
        Get IV rank (52-week percentile) for a ticker.

        Returns value in [0, 1] or None if no IV history.
        """
        return self._iv_ranks.get(ticker)

    def get_risk_free_rate(self) -> float:
        """
        Get current risk-free rate.

        Returns 0.05 if no rates data loaded.
        """
        if self._risk_free_rate is not None:
            return self._risk_free_rate
        return 0.05

    def get_sector(self, ticker: str) -> str | None:
        """Get GICS sector for a ticker."""
        return self._sector_map.get(ticker)

    def get_sector_map(self) -> dict[str, str]:
        """
        Get full ticker → sector mapping.

        Falls back to hardcoded DEFAULT_SECTOR_MAP if no fundamentals loaded.
        """
        if self._sector_map:
            return self._sector_map

        # Fallback to hardcoded map
        from engine.risk_manager import DEFAULT_SECTOR_MAP

        return DEFAULT_SECTOR_MAP

    def get_daily_returns(self, ticker: str) -> np.ndarray | None:
        """
        Get daily returns array for Monte Carlo inputs.

        Returns numpy array of daily percentage returns.
        """
        df = self._ohlcv.get(ticker)
        if df is None or len(df) < 2:
            return None

        returns = df["Close"].pct_change().dropna().values
        return returns

    # ─── For trade_universe.py compatibility ─────────────────────

    def get_ohlcv_for_backtester(self) -> dict[str, pd.DataFrame]:
        """
        Get OHLCV data formatted for backtests/simulator.py.

        Returns dict of {ticker: DataFrame with 'date' and 'close' columns}.
        """
        result = {}
        for ticker, df in self._ohlcv.items():
            bt_df = pd.DataFrame({"date": df["Date"].dt.date, "close": df["Close"]})
            result[ticker] = bt_df
        return result

    def audit_survivorship_bias(
        self,
        start_date: str,
        end_date: str,
        expected_constituents: list[str] | None = None,
    ) -> dict:
        """Detect survivorship bias in the loaded universe.

        Survivorship bias in this pipeline takes two forms:

        1. **Backfilled universe**: every ticker in ``self._ohlcv`` has
           data that starts *later* than ``start_date`` because it was
           only added to the live SP500 after the backtest start.
           Running a backtest over these tickers only selects winners
           that survived long enough to be in today's index.

        2. **Missing-delisting**: tickers that were in the index during
           the period but have since been delisted are absent from
           ``self._ohlcv`` entirely, so the loss they generated in the
           out-period is never booked.

        This helper does not *fix* the bias (that requires historical
        constituency data from a separate source such as
        ``scripts/download_sp500_constituents.py``), but it tells you:

        * which tickers have data that starts **after** ``start_date``
          (backfilled / new entrants),
        * which tickers in ``expected_constituents`` are missing from
          the loaded universe (potential delistings),
        * a rough "bias score" = missing + backfilled / total expected.

        Callers can use this to gate a backtest: fail loudly when the
        bias score is above a threshold rather than silently producing
        an optimistic backtest.

        Args:
            start_date: Backtest period start (inclusive, YYYY-MM-DD).
            end_date: Backtest period end (inclusive, YYYY-MM-DD).
            expected_constituents: Ground-truth list of tickers that were
                in the index during the period, e.g. loaded from a
                historical-constituents CSV. If ``None`` the missing-
                delisting check is skipped.

        Returns:
            dict with fields ``backfilled_tickers``, ``missing_tickers``,
            ``complete_tickers``, ``bias_score``, ``verdict``.
        """
        start = pd.to_datetime(start_date)
        pd.to_datetime(end_date)

        backfilled: list[str] = []
        complete: list[str] = []
        for ticker, df in self._ohlcv.items():
            if df is None or df.empty:
                continue
            first_date = pd.to_datetime(
                df.index.min() if isinstance(df.index, pd.DatetimeIndex) else df["Date"].min()
            )
            if first_date > start:
                backfilled.append(ticker)
            else:
                complete.append(ticker)

        missing: list[str] = []
        if expected_constituents:
            loaded = set(self._ohlcv.keys())
            for t in expected_constituents:
                if t not in loaded:
                    missing.append(t)

        total_expected = (
            len(expected_constituents) if expected_constituents else max(len(self._ohlcv), 1)
        )
        bias_score = (len(missing) + len(backfilled)) / total_expected

        if bias_score > 0.30:
            verdict = "CRITICAL: heavy survivorship bias — backtest results should be treated as upper bound only"
        elif bias_score > 0.10:
            verdict = "WARNING: material survivorship bias detected"
        elif bias_score > 0.02:
            verdict = "MINOR: some bias present; verify against historical constituency"
        else:
            verdict = "OK: no significant survivorship bias detected"

        return {
            "period": f"{start_date} to {end_date}",
            "loaded_tickers": len(self._ohlcv),
            "complete_tickers": len(complete),
            "backfilled_tickers": sorted(backfilled),
            "missing_tickers": sorted(missing),
            "bias_score": round(bias_score, 4),
            "verdict": verdict,
        }

    # ─── Status ──────────────────────────────────────────────────

    def status(self) -> DataStatus:
        """Get current data loading status."""
        s = DataStatus()

        s.ohlcv_tickers = len(self._ohlcv)
        s.ohlcv_total_days = sum(len(df) for df in self._ohlcv.values())

        s.options_tickers = len(self._options)
        s.options_total_contracts = sum(len(df) for df in self._options.values())

        s.earnings_tickers = len(self._earnings)
        s.earnings_total_quarters = sum(len(df) for df in self._earnings.values())

        s.dividends_tickers = len(self._dividends)

        s.iv_history_tickers = len(self._iv_history)

        s.rates_loaded = self._rates is not None and not self._rates.empty
        s.rates_days = len(self._rates) if s.rates_loaded else 0

        s.fundamentals_loaded = self._fundamentals is not None and not self._fundamentals.empty
        s.fundamentals_companies = len(self._fundamentals) if s.fundamentals_loaded else 0

        return s

    def loaded_tickers(self) -> list[str]:
        """Get list of all tickers with OHLCV data."""
        return sorted(self._ohlcv.keys())

    def validate(self) -> dict[str, list[str]]:
        """
        Validate all loaded data and return issues by category.

        Returns dict: category → list of issue strings.
        """
        issues: dict[str, list[str]] = {}

        # OHLCV checks
        ohlcv_issues = []
        for ticker, df in self._ohlcv.items():
            if len(df) < 252:
                ohlcv_issues.append(f"{ticker}: Only {len(df)} days (need 252 for 1 year)")
            if df["Close"].isna().any():
                n_na = df["Close"].isna().sum()
                ohlcv_issues.append(f"{ticker}: {n_na} missing Close values")
        if ohlcv_issues:
            issues["ohlcv"] = ohlcv_issues

        # Options checks
        opt_issues = []
        for ticker, df in self._options.items():
            if "implied_vol" in df.columns:
                bad_iv = df["implied_vol"].isna().sum()
                if bad_iv > len(df) * 0.2:
                    opt_issues.append(f"{ticker}: {bad_iv}/{len(df)} contracts missing IV")
            if "bid" in df.columns:
                zero_bid = (df["bid"] <= 0).sum()
                if zero_bid > len(df) * 0.5:
                    opt_issues.append(f"{ticker}: {zero_bid}/{len(df)} contracts with zero bid")
        if opt_issues:
            issues["options"] = opt_issues

        # Earnings checks
        earn_issues = []
        for ticker, df in self._earnings.items():
            if len(df) < 4:
                earn_issues.append(f"{ticker}: Only {len(df)} quarters (need 4 for features)")
        if earn_issues:
            issues["earnings"] = earn_issues

        # Cross-data checks
        cross_issues = []
        opt_tickers = set(self._options.keys())
        ohlcv_tickers = set(self._ohlcv.keys())
        missing_ohlcv = opt_tickers - ohlcv_tickers
        if missing_ohlcv:
            cross_issues.append(
                f"Options exist without OHLCV for: {', '.join(sorted(missing_ohlcv))}"
            )
        if cross_issues:
            issues["cross_validation"] = cross_issues

        if not issues:
            logger.info("All data validation passed")
        else:
            total = sum(len(v) for v in issues.values())
            logger.warning(f"Data validation: {total} issues found")

        return issues
