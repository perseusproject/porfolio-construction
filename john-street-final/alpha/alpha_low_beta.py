"""
Low Beta alpha.

Favor instruments with lower historical beta to the market.
This differs from low volatility because it measures systematic risk.

Usage, in a notebook:

    import alpha_low_beta
    positions, parameters = alpha_low_beta.build_positions(data, universe)

All signals are computed at the current close. The team's PnL function
handles the delay between the signal and the earned return.
"""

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

WINDOWS_DAYS = [7, 14, 30, 60, 90]

def get_market_returns(data, pnl_market=None):
    """Use the team benchmark if supplied, else a lagged cap-weighted market."""

    if pnl_market is None:
        pnl_market = data.get("pnl_market")

    returns = data["returns"]
    if pnl_market is not None:
        return pnl_market.reindex(returns.index)

    # Fallback to the benchmark used in the original residual reversal alpha.
    weights = data["market_cap"].shift(1).where(returns.notna())
    weights = weights.div(weights.sum(axis=1), axis=0)

    return (weights * returns).sum(axis=1, min_count=1)


def compute_alpha(returns, pnl_market, window=30):
    """Negative rolling market beta; window in days."""

    hours = 24 * window
    min_periods = hours // 5

    rolling_std = returns.rolling(hours, min_periods).std()
    rolling_corr = returns.rolling(hours, min_periods).corr(pnl_market)

    market_std = pnl_market.rolling(hours, min_periods).std()
    std_ratio = rolling_std.div(market_std.replace(0, np.nan), axis=0)

    return -rolling_corr * std_ratio


def build_positions(
    data,
    universe,
    window=None,
    pnl_market=None,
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
    :param window: int, beta estimation window in days, or None
    :param pnl_market: optional pd.Series of the team's market returns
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

    market_returns = get_market_returns(data, pnl_market)

    def alpha_of(w):
        return compute_alpha(data["returns"], market_returns, w)

    def positions_of(alpha):
        positions = alpha_to_positions(alpha.where(universe))
        return positions.reindex(
            index=data["close"].index, columns=data["close"].columns
        )

    windows = WINDOWS_DAYS if window is None else [window]
    candidates = {f"{w}d": (w,) for w in windows}

    # Select using the team's net-of-costs performance criterion.
    if len(candidates) > 1:
        best = select_parameter(
            candidates={
                label: (lambda params=params: alpha_of(*params))
                for label, params in candidates.items()
            },
            family="Low Beta",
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

    parameters = dict(zip(('window',), selected))

    return positions_of(alpha_of(*selected)), parameters
