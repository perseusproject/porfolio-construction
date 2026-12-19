"""
Volume-conditioned residual reversal alpha.

Bet against recent returns after removing the market component, and
downweight the signal when trading volume is high relative to its own
history. The hypothesis is that low-volume, asset-specific price moves
are more likely to revert than moves accompanied by unusual volume.

Usage, in a notebook:

    import alpha_volume_residual_reversal

    positions, parameters = alpha_volume_residual_reversal.build_positions(
        data, universe
    )
"""

from functools import lru_cache

import numpy as np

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

# Parameter grids (beta window fixed by default).
BETA_WINDOW_DAYS = 30
VOLUME_WINDOWS_DAYS = [1, 3, 5, 7, 14, 30]
VOLUME_HORIZONS_HOURS = [6, 12, 24, 48]
REVERSAL_HORIZONS_HOURS = [1, 3, 6, 12, 24, 48, 72]


def compute_residual_returns(returns, market_cap, beta_window=30):
    """
    Remove the systematic market component from hourly returns.

    :param returns: pd.DataFrame of hourly instrument returns
    :param market_cap: pd.DataFrame of market capitalisations
    :param beta_window: int, rolling beta estimation window in days
    """

    # Market-cap-weighted market portfolio
    weights = market_cap.shift(1).where(returns.notna())
    weights = weights.div(weights.sum(axis=1), axis=0)

    market_returns = (weights * returns).sum(axis=1, min_count=1)

    # Estimate beta using only observations before the current hour
    window = 24 * beta_window

    beta = returns.rolling(window).cov(market_returns).div(
        market_returns.rolling(window).var().replace(0, np.nan),
        axis=0,
    ).shift(1)

    return returns - beta.mul(market_returns, axis=0)


def compute_relative_volume(dollar_volume, volume_window, volume_horizon):
    """
    Recent dollar volume relative to its historical average.

    :param dollar_volume: pd.DataFrame of hourly USD trading volume
    :param volume_window: int, reference window in days
    :param volume_horizon: int, aggregation window in hours
    """

    rolling_volume = dollar_volume.rolling(volume_horizon).sum()

    # Exclude the current aggregation window from the historical reference
    mean_volume = rolling_volume.rolling(
        24 * volume_window
    ).mean().shift(volume_horizon)

    return rolling_volume / mean_volume.replace(0, np.nan)


def compute_alpha(residuals, relative_volume, horizon):
    """
    Reverse cumulative residual returns, penalised by relative volume.

    :param residuals: pd.DataFrame of market-adjusted hourly returns
    :param relative_volume: pd.DataFrame of relative trading volume
    :param horizon: int, reversal lookback in hours
    """

    residual_signal = -residuals.rolling(horizon).sum()

    return residual_signal / (1 + relative_volume)


def compute_volume_residual_reversal(
    returns,
    market_cap,
    volume,
    close,
    beta_window=30,
    volume_window=7,
    volume_horizon=24,
    horizon=6,
):
    """
    Compute the original volume-conditioned residual reversal alpha.
    All inputs are aligned hourly DataFrames; volume is in coin units.
    """

    residuals = compute_residual_returns(returns, market_cap, beta_window)

    dollar_volume = volume * close
    relative_volume = compute_relative_volume(
        dollar_volume, volume_window, volume_horizon
    )

    return compute_alpha(residuals, relative_volume, horizon)


def build_positions(
    data,
    universe,
    beta_window=BETA_WINDOW_DAYS,
    volume_window=None,
    volume_horizon=None,
    horizon=None,
    capital=CAPITAL,
    bips_transaction_cost=BIPS_TRANSACTION_COST,
    bips_market_impact_cost=BIPS_MARKET_IMPACT_COST,
    periods=PERIODS,
    design_period=DESIGN_PERIOD,
    rfr_hourly=RFR_HOURLY,
):
    """
    Ranked, dollar-neutral positions with unit gross leverage on the
    trading universe (when the cross-section has a nonconstant signal).

    :param data: dict of hourly pd.DataFrame from load_data
    :param universe: pd.DataFrame of booleans, the instruments traded
    :param beta_window: int, beta estimation window in days
    :param volume_window: int, reference volume window in days, or None
    :param volume_horizon: int, volume aggregation in hours, or None
    :param horizon: int, reversal lookback in hours, or None
    :param capital: float, capital invested in the strategy in USD
    :param bips_transaction_cost: float, linear costs in bips
    :param bips_market_impact_cost: float, market impact in bips
    :param periods: dict of (first date, last date) per period name
    :param design_period: str, period used to select parameters
    :param rfr_hourly: float, hourly risk-free rate
    :return: (pd.DataFrame of positions, dict of selected parameters)

    Each parameter set to None is selected on the design-period Sharpe
    net of costs. Explicit parameter values are held fixed.
    """

    residuals = compute_residual_returns(
        data["returns"], data["market_cap"], beta_window
    )
    dollar_volume = data["volume"] * data["close"]

    # Cache only the most recent volume configuration, so the different
    # reversal horizons can reuse it without storing the entire grid.
    @lru_cache(maxsize=1)
    def relative_volume_of(days, hours):
        return compute_relative_volume(dollar_volume, days, hours)

    def alpha_of(days, hours, lookback):
        return compute_alpha(
            residuals, relative_volume_of(days, hours), lookback
        )

    def positions_of(alpha):
        positions = alpha_to_positions(alpha.where(universe))
        return positions.reindex(columns=data["close"].columns)

    windows = VOLUME_WINDOWS_DAYS if volume_window is None else [volume_window]
    volume_hours = (
        VOLUME_HORIZONS_HOURS if volume_horizon is None else [volume_horizon]
    )
    reversal_hours = REVERSAL_HORIZONS_HOURS if horizon is None else [horizon]

    candidates = {
        f"{days}d reference, {hours}h volume, {lookback}h reversal": (
            days, hours, lookback
        )
        for days in windows
        for hours in volume_hours
        for lookback in reversal_hours
    }

    # Select on net-of-costs Sharpe over the design period only.
    if len(candidates) > 1:
        best = select_parameter(
            candidates={
                label: (lambda params=params: alpha_of(*params))
                for label, params in candidates.items()
            },
            family="Volume Residual Reversal",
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

    volume_window, volume_horizon, horizon = selected

    parameters = {
        "beta_window": beta_window,
        "volume_window": volume_window,
        "volume_horizon": volume_horizon,
        "horizon": horizon,
    }

    return positions_of(alpha_of(*selected)), parameters
