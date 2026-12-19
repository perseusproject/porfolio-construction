"""
Momentum alpha.

Follow past cumulative returns, optionally skipping the latest hours.
The hypothesis is that trends persist beyond the estimation period.

Usage, in a notebook:

    import alpha_momentum
    positions, parameters = alpha_momentum.build_positions(data, universe)

All signals are computed at the current close. The team's PnL function
handles the delay between the signal and the earned return.
"""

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

WINDOWS_DAYS = [1, 3, 7, 14, 30, 60, 90]
SHIFTS_HOURS = [0, 24, 72]


def compute_alpha(returns, window=30, shift=0):
    """Rolling return sum; window in days and skip/shift in hours."""

    if shift < 0:
        raise ValueError("shift must be nonnegative to avoid look-ahead")

    hours = 24 * window

    return returns.rolling(hours, hours // 5).sum().shift(shift)


def build_positions(
    data,
    universe,
    window=None,
    shift=None,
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
    :param window: int, momentum lookback in days, or None
    :param shift: int, hours of recent observations to skip, or None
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

    def alpha_of(w, lag):
        return compute_alpha(data["returns"], w, lag)

    def positions_of(alpha):
        positions = alpha_to_positions(alpha.where(universe))
        return positions.reindex(
            index=data["close"].index, columns=data["close"].columns
        )

    windows = WINDOWS_DAYS if window is None else [window]
    shifts = SHIFTS_HOURS if shift is None else [shift]

    candidates = {
        f"{w}d lookback, {lag}h skip": (w, lag)
        for w in windows
        for lag in shifts
    }

    # Select using the team's net-of-costs performance criterion.
    if len(candidates) > 1:
        best = select_parameter(
            candidates={
                label: (lambda params=params: alpha_of(*params))
                for label, params in candidates.items()
            },
            family="Momentum",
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

    parameters = dict(zip(('window', 'shift'), selected))

    return positions_of(alpha_of(*selected)), parameters
