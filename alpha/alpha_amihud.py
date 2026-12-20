"""
Amihud illiquidity alpha: long the coins that are the most expensive to trade

Average absolute return per dollar traded (Amihud, 2002): the price impact of
trading a coin. Investors want to be paid for holding what is costly to trade
(Amihud and Mendelson, 1986), and illiquid coins are less arbitraged.

Raw, the alpha mostly buys small coins: it holds the size premium too,
measured by trading activity rather than by market cap. size_neutral=True
keeps only the illiquidity that size does not explain.

Positions are ranked (proportional to the ranks of the alpha) or directional
(proportional to the alpha itself, so the distances between coins count).

Usage, in a notebook:

    import alpha_amihud
    positions, parameters = alpha_amihud.build_positions(data, universe)
"""

from functools import lru_cache

from signal_analytics import (
    BIPS_MARKET_IMPACT_COST,
    BIPS_TRANSACTION_COST,
    CAPITAL,
    DESIGN_PERIOD,
    PERIODS,
    RFR_HOURLY,
    alpha_to_positions,
    compute_pnl_net_of_costs,
    cross_sectional_residual,
    np,
    select_parameter,
)

# Horizons of the returns tried: hourly, or daily as in Amihud (2002)
HORIZONS = ["1h", "24h"]

# Averaging windows tried, in days
WINDOWS_DAYS = [7, 14, 30, 60, 90]

# Positions tried: ranked (True) or directional (False)
RANKINGS = [True, False]


def compute_price_impact(close, returns, volume, horizon):
    """
    Absolute return per USD traded

    :param close: pd.DataFrame of close prices
    :param returns: pd.DataFrame containing hourly returns of instruments
    :param volume: pd.DataFrame containing volumes of instruments in USD
    :param horizon: str, "1h" or "24h", the horizon of the returns
    """

    if horizon == "1h":
        return returns.abs().div(volume.replace(0, np.nan))

    return close.pct_change(24, fill_method=None).abs().div(
        volume.rolling(24, 12).sum().replace(0, np.nan))


def compute_alpha(price_impact, window_days):
    """
    Amihud illiquidity alpha: log of the average price impact over a window
    (the log leaves the ranks unchanged, and tames the skew of the directional
    positions)

    :param price_impact: pd.DataFrame, absolute return per USD traded
    :param window_days: int, days of the average
    """

    hours = 24 * window_days
    amihud = price_impact.rolling(hours, hours // 5).mean()

    return np.log(amihud.where(amihud > 0))


def neutralize_size(alpha, market_cap, universe):
    """
    Illiquidity that size does not explain: residual of a regression on the
    log market cap, across the instruments traded, each hour

    :param alpha: pd.DataFrame, the Amihud alpha
    :param market_cap: pd.DataFrame of market capitalisations
    :param universe: pd.DataFrame of booleans, the instruments traded
    """

    log_market_cap = np.log(market_cap.where(market_cap > 0))

    return cross_sectional_residual(
        alpha.where(universe), log_market_cap.where(universe))


def build_positions(
    data,
    universe,
    horizon=None,
    window_days=None,
    ranked=None,
    size_neutral=False,
    capital=CAPITAL,
    bips_transaction_cost=BIPS_TRANSACTION_COST,
    bips_market_impact_cost=BIPS_MARKET_IMPACT_COST,
    periods=PERIODS,
    design_period=DESIGN_PERIOD,
    rfr_hourly=RFR_HOURLY,
):
    """
    Positions of the Amihud alpha, the matrix that enters the combination:
    ranked or directional, dollar neutral, leverage of 1, on the universe

    :param data: dict of pd.DataFrame from load_data
    :param universe: pd.DataFrame of booleans, the instruments traded
    :param horizon: str, "1h" or "24h", or None to choose it
    :param window_days: int, days of the average, or None to choose it
    :param ranked: bool, positions proportional to the ranks of the alpha if
                   True, to the alpha itself (directional) if False, or None
                   to choose it
    :param size_neutral: bool, keep only the illiquidity that size does not
                         explain if True, the raw alpha otherwise
    :param capital: float, the capital invested in the strategy in USD
    :param bips_transaction_cost: float, linear costs in bips
    :param bips_market_impact_cost: float, market impact in bips
    :param periods: dict of (first date, last date) per period name
    :param design_period: str, the period of the choices
    :param rfr_hourly: float, the hourly risk free rate
    :return: pd.DataFrame of positions on every instrument of data, and the
             dict of the parameters used (horizon, window_days, ranked)
    """

    close, returns, volume = data["close"], data["returns"], data["volume"]

    # The ranked and directional candidates of an alpha come one after the
    # other: keep the last alpha rather than computing it twice
    @lru_cache(maxsize=1)
    def build_alpha(horizon, window_days):
        alpha = compute_alpha(
            compute_price_impact(close, returns, volume, horizon), window_days)
        if size_neutral:
            alpha = neutralize_size(alpha, data["market_cap"], universe)
        return alpha

    def positions_of(alpha, ranked):
        positions = alpha_to_positions(alpha.where(universe), ranked=ranked)
        return positions.reindex(columns=close.columns)

    # Parameters not given: chosen over the design period, on the sharpe net
    # of costs of the alpha as it is traded (raw or size neutral)
    horizons = HORIZONS if horizon is None else [horizon]
    windows = WINDOWS_DAYS if window_days is None else [window_days]
    rankings = RANKINGS if ranked is None else [ranked]
    candidates = {
        f"{h} returns, {days}d, {'ranked' if r else 'directional'}": (h, days, r)
        for h in horizons for days in windows for r in rankings
    }
    if len(candidates) > 1:
        best = select_parameter(
            candidates={
                label: (lambda h=h, days=days, r=r:
                        positions_of(build_alpha(h, days), r))
                for label, (h, days, r) in candidates.items()
            },
            family="Amihud Illiquidity",
            candidate_pnl=lambda positions: compute_pnl_net_of_costs(
                positions,
                returns,
                volume,
                capital,
                bips_transaction_cost,
                bips_market_impact_cost,
            ),
            periods=periods,
            design_period=design_period,
            rfr_hourly=rfr_hourly,
        )
    else:
        best = next(iter(candidates))
    horizon, window_days, ranked = candidates[best]

    parameters = {"horizon": horizon, "window_days": window_days, "ranked": ranked}

    return positions_of(build_alpha(horizon, window_days), ranked), parameters
