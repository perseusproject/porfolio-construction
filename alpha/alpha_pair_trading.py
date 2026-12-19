"""
Pair Trading alpha.

Select each coin's most correlated historical partner monthly, then
reverse the recent return spread between the coin and its partner.

Usage, in a notebook:

    import alpha_pair_trading
    positions, parameters = alpha_pair_trading.build_positions(data, universe)

All signals are computed at the current close. The team's PnL function
handles the delay between the signal and the earned return.
"""

from functools import lru_cache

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

CORR_WINDOWS_DAYS = [14, 30, 60, 90]
WINDOWS_HOURS = [1, 2, 3, 6, 12, 24, 48, 72]

def compute_pair_returns(returns, corr_window=30):
    """
    Returns of each coin's most correlated partner, reselected monthly.

    The correlation is estimated exclusively on the preceding corr_window
    days. Coins with no valid historical partner remain NaN. A partner
    need not choose the original coin in return.
    """

    original = returns
    returns = returns.sort_index()
    pair_returns = []
    monthly_index = returns.resample("MS").mean().index

    for start_date in monthly_index:

        historical = returns.loc[
            start_date - pd.Timedelta(days=corr_window):
            start_date - pd.Timedelta(hours=1)
        ]

        pair_corr = historical.corr(min_periods=24 * corr_window // 5)

        # Exclude self-pairs; copy the array to support pandas copy-on-write.
        corr_values = pair_corr.to_numpy(copy=True)
        np.fill_diagonal(corr_values, np.nan)
        pair_corr = pd.DataFrame(
            corr_values, index=pair_corr.index, columns=pair_corr.columns
        )

        pairs = pair_corr.dropna(how="all").idxmax(axis=1)

        last_date = start_date + pd.DateOffset(months=1) - pd.Timedelta(hours=1)
        period_returns = returns.loc[start_date:last_date]

        # Several coins may choose the same partner.
        period_pairs = period_returns.loc[:, pairs.to_list()].copy()
        period_pairs.columns = pairs.index

        pair_returns.append(period_pairs)

    if not pair_returns:
        return returns.astype(float).reindex_like(original) * np.nan

    return pd.concat(pair_returns).reindex(
        index=original.index, columns=original.columns
    )


def compute_alpha(returns, pair_returns, window=6):
    """Reverse the rolling mean return spread; window in hours."""

    spread = returns - pair_returns

    return -spread.rolling(window, 1).mean()


def build_positions(
    data,
    universe,
    corr_window=30,
    window=None,
    capital=CAPITAL,
    bips_transaction_cost=BIPS_TRANSACTION_COST,
    bips_market_impact_cost=BIPS_MARKET_IMPACT_COST,
    periods=PERIODS,
    design_period=DESIGN_PERIOD,
    rfr_hourly=RFR_HOURLY,
):
    """
    Ranked, dollar-neutral positions with unit gross leverage when the
    cross-section has nonconstant signals.

    :param data: dict of aligned hourly DataFrames from load_data
    :param universe: pd.DataFrame of booleans, tradable instruments
    :param corr_window: int, pair-selection window in days, or None
    :param window: int, spread reversal lookback in hours, or None
    :param capital: float, strategy capital in USD
    :param bips_transaction_cost: float, linear costs in bips
    :param bips_market_impact_cost: float, market impact in bips
    :param periods: dict of (first date, last date) per period
    :param design_period: str, period for parameter selection
    :param rfr_hourly: float, hourly risk-free rate
    :return: (pd.DataFrame of positions, dict of selected parameters)

    Optimize parameters set to None on the design-period Sharpe net of
    costs; pass explicit values to avoid unnecessary grid searches.
    """

    returns = data["returns"]

    # Reuse the monthly pair selections across reversal lookbacks.
    @lru_cache(maxsize=1)
    def pair_returns_of(days):
        return compute_pair_returns(returns, days)

    def alpha_of(days, hours):
        return compute_alpha(returns, pair_returns_of(days), hours)

    def positions_of(alpha):
        positions = alpha_to_positions(alpha.where(universe))
        return positions.reindex(
            index=data["close"].index, columns=data["close"].columns
        )

    corr_windows = CORR_WINDOWS_DAYS if corr_window is None else [corr_window]
    windows = WINDOWS_HOURS if window is None else [window]

    candidates = {
        f"{days}d correlation, {hours}h reversal": (days, hours)
        for days in corr_windows
        for hours in windows
    }

    # Select using the team's net-of-costs performance criterion.
    if len(candidates) > 1:
        best = select_parameter(
            candidates={
                label: (lambda params=params: alpha_of(*params))
                for label, params in candidates.items()
            },
            family="Pair Trading",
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

    parameters = dict(zip(('corr_window', 'window'), selected))

    return positions_of(alpha_of(*selected)), parameters
