"""
Supply dilution alpha: short the coins whose circulating supply grows fastest

Circulating supply is market cap over price. Coins whose supply grows fast
(emissions, token unlocks, staking rewards) dilute their holders, and those
who receive the new tokens sell them: the crypto analogue of the net share
issuance anomaly (Pontiff and Woodgate, 2008). The exploration of the data
(timing of the market cap, DOGE) is in supply_dilution_signal.ipynb.

Usage, in a notebook:

    import alpha_supply_dilution
    positions, window_days = alpha_supply_dilution.build_positions(data, universe)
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
    np,
    select_parameter,
)

# Coins whose market cap source switches supply definition
# (DOGE: fake +10% supply jumps from December 2025)
EXCLUDED_COINS = ["DOGE"]

# Growth windows tried, in days
WINDOWS_DAYS = [7, 14, 30, 60, 90]


def compute_clean_supply(market_cap, close, excluded_coins=EXCLUDED_COINS):
    """
    Implied circulating supply, smoothed and lagged

    :param market_cap: pd.DataFrame of market capitalisations
    :param close: pd.DataFrame of close prices
    :param excluded_coins: list of str, coins left out
    """

    market_cap = market_cap.drop(columns=excluded_coins, errors="ignore")

    # The market cap of hour t is computed with the close of hour t-1:
    # dividing it by the close of the same hour would put the return of the
    # hour into the supply
    supply = market_cap.div(close.shift(1)).replace([np.inf, -np.inf], np.nan)

    # 7 days rolling median, lagged by 24 hours: removes the price noise left
    # by the timing of the market cap and the glitches of the provider
    return supply.rolling(24 * 7, 24).median().shift(24)


def compute_alpha(supply_clean, window_days):
    """
    Supply dilution alpha: minus the growth of the cleaned supply

    :param supply_clean: pd.DataFrame, cleaned implied supply
    :param window_days: int, days of the growth
    """

    return -supply_clean.pct_change(24 * window_days, fill_method=None)


def build_positions(
    data,
    universe,
    window_days=None,
    capital=CAPITAL,
    bips_transaction_cost=BIPS_TRANSACTION_COST,
    bips_market_impact_cost=BIPS_MARKET_IMPACT_COST,
    periods=PERIODS,
    design_period=DESIGN_PERIOD,
    rfr_hourly=RFR_HOURLY,
):
    """
    Positions of the supply dilution alpha, the matrix that enters the
    combination: ranked, dollar neutral, leverage of 1, on the universe

    :param data: dict of pd.DataFrame from load_data
    :param universe: pd.DataFrame of booleans, the instruments traded
    :param window_days: int, days of the growth, or None to choose it over
                        the design period on the sharpe net of costs
    :param capital: float, the capital invested in the strategy in USD
    :param bips_transaction_cost: float, linear costs in bips
    :param bips_market_impact_cost: float, market impact in bips
    :param periods: dict of (first date, last date) per period name
    :param design_period: str, the period of the choice
    :param rfr_hourly: float, the hourly risk free rate
    :return: pd.DataFrame of positions on every instrument of data, and the
             window in days
    """

    supply_clean = compute_clean_supply(data["market_cap"], data["close"])

    def positions_of(alpha):
        positions = alpha_to_positions(alpha.where(universe))
        return positions.reindex(columns=data["close"].columns)

    # Window chosen over the design period, on the sharpe net of costs
    windows = WINDOWS_DAYS if window_days is None else [window_days]
    candidates = {f"{days}d growth": days for days in windows}
    if len(candidates) > 1:
        best = select_parameter(
            candidates={
                label: (lambda days=days: compute_alpha(supply_clean, days))
                for label, days in candidates.items()
            },
            family="Supply Dilution",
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
        window_days = candidates[best]

    return positions_of(compute_alpha(supply_clean, window_days)), window_days
