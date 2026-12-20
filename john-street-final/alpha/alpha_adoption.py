"""
Network adoption alpha: long coins with growing on-chain activity.

Daily active addresses (Coin Metrics AdrActCnt) proxy network adoption.
The hypothesis is that growth in network usage is associated with higher
future token returns. This is the demand-side counterpart to supply dilution.

Usage, in a notebook:

    import alpha_network_adoption
    positions, parameters = alpha_network_adoption.build_positions(
        data, universe, active_addresses=active_addresses
    )

Alternatively, put active_addresses.csv next to this module, or include
a daily active_addresses DataFrame in data["active_addresses"].
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from signal_analytics import (
    BIPS_MARKET_IMPACT_COST,
    BIPS_TRANSACTION_COST,
    CAPITAL,
    DESIGN_PERIOD,
    PERIODS,
    RFR_HOURLY,
    alpha_to_positions,
    compute_pnl_net_of_costs,
    select_parameter,
)

# All lookbacks are in days, not hours.
WINDOWS_DAYS = [1, 2, 3, 7, 14]
HORIZONS_DAYS = [1, 2, 3, 7, 14]

# Fixed publication delay assumption, not a parameter to optimize.
LAG_DAYS = 1


def read_active_addresses(csv_path=None):
    """Read the daily active-address CSV, including an unnamed date column."""

    if csv_path is None:
        csv_path = Path(__file__).with_name("active_addresses.csv")

    return pd.read_csv(csv_path, index_col=0)


def prepare_addresses(active_addresses):
    """Ensure daily UTC observations and preserve missing data."""

    addresses = active_addresses.copy()
    addresses.index = pd.to_datetime(addresses.index, utc=True)
    addresses = addresses.sort_index().asfreq("D")

    return addresses.apply(pd.to_numeric, errors="coerce")


def compute_alpha(activity, close, horizon, lag_days=LAG_DAYS):
    """
    Growth in smoothed daily activity, aligned to hourly market data.

    :param activity: pd.DataFrame, rolling mean of daily active addresses
    :param close: pd.DataFrame, hourly prices (for index and columns)
    :param horizon: int, growth measurement horizon in days
    :param lag_days: int, assumed delay before daily data become available
    """

    alpha = activity.pct_change(horizon, fill_method=None)
    alpha = alpha.replace([np.inf, -np.inf], np.nan)

    # Daily observations enter the signal only after the publication lag.
    alpha.index += pd.Timedelta(days=lag_days)

    # Forward-fill the daily signal, not the underlying address counts.
    # Limit forward filling so that stale observations cannot persist.
    alpha = alpha.reindex(
        pd.to_datetime(close.index, utc=True),
        method="ffill",
        tolerance=pd.Timedelta(days=1),
    ).reindex(columns=close.columns)

    # Restore the exact index of the hourly market data.
    alpha.index = close.index

    return alpha


def compute_adoption_alpha(
    active_addresses,
    close,
    window=30,
    horizon=30,
    lag_days=LAG_DAYS,
):
    """
    Compute the standalone network adoption signal.

    Both window and horizon are in days. Missing address counts remain
    missing; all rolling calculations happen before hourly alignment.
    Naive timestamps are assumed to be UTC.
    """

    addresses = prepare_addresses(active_addresses)
    activity = addresses.rolling(window).mean()

    return compute_alpha(activity, close, horizon, lag_days)


def build_positions(
    data,
    universe,
    active_addresses=None,
    window=None,
    horizon=None,
    lag_days=LAG_DAYS,
    capital=CAPITAL,
    bips_transaction_cost=BIPS_TRANSACTION_COST,
    bips_market_impact_cost=BIPS_MARKET_IMPACT_COST,
    periods=PERIODS,
    design_period=DESIGN_PERIOD,
    rfr_hourly=RFR_HOURLY,
    csv_path=None,
):
    """
    Ranked, dollar-neutral positions with unit gross leverage on the
    trading universe, when at least two distinct signals are available.

    :param data: dict of hourly DataFrames from load_data
    :param universe: pd.DataFrame of booleans, tradable instruments
    :param active_addresses: daily DataFrame, or None to use
        data["active_addresses"] or the local active_addresses.csv
    :param window: int, smoothing window in days, or None to optimize
    :param horizon: int, growth horizon in days, or None to optimize
    :param lag_days: int, fixed publication lag in days
    :param capital: float, strategy capital in USD
    :param bips_transaction_cost: float, linear costs in bips
    :param bips_market_impact_cost: float, market impact in bips
    :param periods: dict of (first date, last date) per period
    :param design_period: str, period for parameter selection
    :param rfr_hourly: float, hourly risk-free rate
    :param csv_path: optional path to the daily addresses CSV
    :return: (pd.DataFrame of positions, dict of selected parameters)
    """

    close = data["close"]

    if active_addresses is None:
        active_addresses = data.get("active_addresses")
    if active_addresses is None:
        active_addresses = read_active_addresses(csv_path)

    addresses = prepare_addresses(active_addresses)

    # Daily smoothed activity is calculated once per window.
    @lru_cache(maxsize=None)
    def activity_of(days):
        return addresses.rolling(days).mean()

    def alpha_of(days, growth_days):
        return compute_alpha(
            activity_of(days), close, growth_days, lag_days
        )

    def positions_of(alpha):
        positions = alpha_to_positions(alpha.where(universe))
        return positions.reindex(columns=close.columns)

    windows = WINDOWS_DAYS if window is None else [window]
    horizons = HORIZONS_DAYS if horizon is None else [horizon]

    candidates = {
        f"{days}d smoothing, {growth_days}d growth": (days, growth_days)
        for days in windows
        for growth_days in horizons
    }

    # Same cost-aware, design-period selection as the team's other alphas.
    # When both parameters are supplied explicitly, skip the grid search.
    if len(candidates) > 1:
        best = select_parameter(
            candidates={
                label: (lambda params=params: alpha_of(*params))
                for label, params in candidates.items()
            },
            family="Network Adoption",
            candidate_pnl=lambda alpha: compute_pnl_net_of_costs(
                positions_of(alpha),
                data["returns"],
                data["volume"],
                capital,
                bips_transaction_cost,
                bips_market_impact_cost,
            ),
            periods=periods,
            design_period=design_period,
            rfr_hourly=rfr_hourly,
        )
        selected = candidates[best]
    else:
        selected = next(iter(candidates.values()))

    window, horizon = selected

    parameters = {
        "window": window,
        "horizon": horizon,
        "lag_days": lag_days,
    }

    return positions_of(alpha_of(*selected)), parameters
