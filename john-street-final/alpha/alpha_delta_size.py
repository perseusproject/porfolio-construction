"""
Delta Size alpha.

Reverse market-cap growth. The alpha measures changes in market size,
not pure supply growth: both token price and circulating supply may move.

Usage, in a notebook:

    import alpha_delta_size
    positions, parameters = alpha_delta_size.build_positions(data, universe)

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

WINDOWS_HOURS = [1, 3, 6, 12, 24, 48, 72, 168, 336, 720]


def compute_alpha(market_cap, window=24):
    """Negative market-cap percentage change; window in hours."""

    alpha = -market_cap.pct_change(window, fill_method=None)

    return alpha.replace([np.inf, -np.inf], np.nan)


def build_positions(
    data,
    universe,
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
    :param window: int, market-cap growth lookback in hours, or None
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

    def alpha_of(w):
        return compute_alpha(data["market_cap"], w)

    def positions_of(alpha):
        positions = alpha_to_positions(alpha.where(universe))
        return positions.reindex(
            index=data["close"].index, columns=data["close"].columns
        )

    windows = WINDOWS_HOURS if window is None else [window]
    candidates = {f"{w}h": (w,) for w in windows}

    # Select using the team's net-of-costs performance criterion.
    if len(candidates) > 1:
        best = select_parameter(
            candidates={
                label: (lambda params=params: alpha_of(*params))
                for label, params in candidates.items()
            },
            family="Delta Size",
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
