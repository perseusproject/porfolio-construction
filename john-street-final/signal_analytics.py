"""
Shared toolkit for the signal notebooks: display style, data loading,
portfolio construction and the full set of analytics.

The analytics are the union of those of every notebook (L1 course notebook
and the signal notebooks), so that every signal is assessed the same way:

    - cumulative returns for several execution lags
    - statistics per period: return, sharpe, volatility, market correlation,
      p-value, max drawdown, win rate
    - monthly / yearly returns heat map
    - rolling sharpe
    - leverage and turnover
    - rolling volatility, rolling beta and correlation to the market
    - drawdowns
    - distribution of the positions (weights, % of ADV, volatilities)
    - dominant instrument of each month

Usage in a notebook:

    from signal_analytics import *
    set_style()
    data = load_data()
"""

import calendar

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
from IPython.display import HTML, display

__all__ = [
    "DATA_PATH", "RISK_FREE_RATE", "RFR_HOURLY", "ANALYTICS_ROLLING_WINDOW",
    "CAPITAL", "graph_style", "set_style", "load_data", "compute_market_pnl",
    "alpha_to_positions", "compute_transaction_costs", "compute_pnl",
    "compute_sharpe", "compute_p_value",
    "compute_pnl_statistics", "plot_pnl_lags", "compute_heat_map",
    "compute_rolling_sharpe", "plot_leverage", "plot_turnover",
    "plot_rolling_std", "plot_rolling_beta", "plot_drawdowns",
    "plot_positions", "plot_monthly_returns", "compute_weight_dominance", "analyze_alpha",
    "assess_parameter_sensitivity", "bundle_deck",
    "PERIODS", "DESIGN_PERIOD", "ADV_WINDOW", "MIN_ADV",
    "BIPS_TRANSACTION_COST", "BIPS_MARKET_IMPACT_COST",
    "compute_liquid_universe", "compute_pnl_net_of_costs", "compute_period_sharpes",
    "compute_daily_pnl", "select_parameter", "cross_sectional_residual",
    "combine_positions",
    "pd", "np", "plt", "display", "PercentFormatter",
]


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

# Data path on the course platform
DATA_PATH = "/home/users/.shared/pub/data/risk-taking-in-financial-markets/"

# Risk free rate assumption
RISK_FREE_RATE = 0.05  # % per year
RFR_HOURLY = (1 + RISK_FREE_RATE)**(1 / (24*365)) - 1

# Rolling window in hours
ANALYTICS_ROLLING_WINDOW = 24 * 90

# Capital invested in USD
CAPITAL = 1_000_000

# Periods of final_alpha_combination.ipynb: alpha parameters are chosen on the
# design period only, the two others judge them
PERIODS = {
    "2024 (design)": ("2024-01-01", "2024-12-31"),
    "2025 (training)": ("2025-01-01", "2025-12-31"),
    "2026-H1 (validation)": ("2026-01-01", "2026-06-30"),
}
DESIGN_PERIOD = "2024 (design)"

# Tradable universe: average daily volume (USD) over the last ADV_WINDOW hours
ADV_WINDOW = 24 * 30
MIN_ADV = 1_000_000

# Transaction costs, as in final_alpha_combination.ipynb
BIPS_TRANSACTION_COST = 1      # bips of the traded amount
BIPS_MARKET_IMPACT_COST = 0    # bips for a trade of 1% of the hourly volume


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

graph_style = {
    "background": "#F7F4EC",
    "blue": "#2A3452",
    "grey": "#5B5C60",
    "taupe": "#8C836E",
    "sand": "#BEAC7C",
    "red": "#7C1919",
}

graph_style["heat_map"] = LinearSegmentedColormap.from_list(
    "heat_map",
    [graph_style["red"], graph_style["background"], graph_style["blue"]],
)
graph_style["heat_map"].set_bad(graph_style["background"])

graph_style["lags"] = LinearSegmentedColormap.from_list(
    "lags",
    [graph_style["blue"], graph_style["sand"]],
)


def set_style():
    """
    Apply the display parameters of the course notebooks
    """

    from matplotlib_inline.backend_inline import set_matplotlib_formats

    pd.options.display.float_format = '{:.4f}'.format

    display(HTML(
        "<style>"
        ".jp-Cell {max-width: 1000px}"
        ".jp-Cell .jp-MarkdownOutput {padding-left: 0; padding-right: 0}"
        ".jp-Cell .jp-OutputArea-output {padding-right: 0}"
        "</style>"
    ))

    plt.rcParams["figure.facecolor"] = graph_style["background"]
    plt.rcParams["axes.facecolor"] = graph_style["background"]

    plt.rcParams["axes.edgecolor"] = graph_style["blue"]
    plt.rcParams["axes.labelcolor"] = graph_style["blue"]
    plt.rcParams["text.color"] = graph_style["blue"]
    plt.rcParams["xtick.color"] = graph_style["blue"]
    plt.rcParams["ytick.color"] = graph_style["blue"]

    # Ten distinct colors, so that each line of a plot can be identified
    plt.rcParams["axes.prop_cycle"] = plt.cycler(color=[
        graph_style["blue"],
        graph_style["sand"],
        graph_style["red"],
        "#4F7A5A",  # green
        "#C27C3A",  # orange
        "#6E8FC4",  # light blue
        "#7B4F7E",  # purple
        "#3E8C8C",  # teal
        graph_style["grey"],
        "#D4A5A5",  # pink
    ])

    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["legend.facecolor"] = graph_style["background"]
    plt.rcParams["legend.edgecolor"] = graph_style["background"]

    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.size"] = 12
    plt.rcParams["font.serif"] = [
        "Times New Roman",
        "Liberation Serif",
        "DejaVu Serif",
    ]

    plt.rcParams["figure.figsize"] = (10, 4)
    plt.rcParams["figure.dpi"] = 100
    plt.rcParams["figure.autolayout"] = True

    set_matplotlib_formats("retina", bbox_inches=None)

    plt.rcParams["axes.formatter.min_exponent"] = 2


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_data(data_path=DATA_PATH, file_name="risk_taking_ohlcvm_is.csv"):
    """
    Load the hourly market data

    :param data_path: str, folder of the data
    :param file_name: str, name of the csv file
    :return: dict of pd.DataFrame: open, high, low, close, volume,
             market_cap, returns (index: tz-naive UTC timestamps)
    """

    # Main data
    data = pd.read_csv(
        f"{data_path}{file_name}",
        header=[0, 1],
        index_col=0,
        parse_dates=True,
    )

    # Same tz-naive UTC index for every field
    data.index = pd.to_datetime(data.index, utc=True).tz_localize(None)

    fields = {
        "open": data["open"],
        "high": data["high"],
        "low": data["low"],
        "close": data["close"],
        "volume": data["volume"],
        # Mask the market cap without price
        "market_cap": data["market_cap"].where(data["close"].notna()),
    }

    # Compute returns
    fields["returns"] = fields["close"].pct_change(fill_method=None)

    return fields


def compute_market_pnl(market_cap, returns):
    """
    Compute the p&l of the market portfolio (market cap weighted)

    :param market_cap: pd.DataFrame of market capitalisations
    :param returns: pd.DataFrame containing returns of instruments
    """

    # Positions are proportional to the market cap
    positions_market = market_cap.div(market_cap.abs().sum(axis=1), axis=0)

    # Compute p&l
    return positions_market.shift(1).mul(returns).sum(axis=1)


# ---------------------------------------------------------------------------
# Portfolio construction
# ---------------------------------------------------------------------------

def alpha_to_positions(alpha, ranked=True):
    """
    Normalize an alpha to make it an investable portfolio

    :param alpha: pd.DataFrame containing expectations
                  about future instruments prices variations
    :param ranked: bool, positions proportional to the ranks of the alpha
                   if True, to the alpha itself otherwise
    """

    # Positions will be proportional to (ranked) alpha
    positions = alpha.rank(axis=1) if ranked else alpha

    # Make the portfolio dollar neutral
    positions = positions.sub(positions.mean(axis=1), axis=0)

    # Re-scale the leverage
    positions = positions.div(positions.abs().sum(axis=1), axis=0)

    return positions


def compute_transaction_costs(
    positions,
    volume,
    capital,
    bips_transaction_cost,
    bips_market_impact_cost,
):
    """
    Compute the hourly transaction costs of the positions: linear costs
    and market impact (square root model), as in final_alpha_combination.ipynb

    :param positions: pd.DataFrame, some positions that have been reached
    :param volume: pd.DataFrame containing volumes of instruments in USD
    :param capital: float, the capital invested in the strategy in USD
    :param bips_transaction_cost: float, the transaction costs in bips of the
                                  traded amount
    :param bips_market_impact_cost: float, the market impact costs in bips of
                                    a trade of 1% of the volume
    """

    # Compute trades
    trades = positions.fillna(0).diff()

    # Compute linear transaction costs
    linear_costs = trades.abs().sum(axis=1) * bips_transaction_cost / 10000

    # Percentage of the hourly volume taken by the trades, at most 100%
    pct_volume = trades.abs() * capital / volume.reindex_like(trades) * 100
    pct_volume = pct_volume.fillna(100).clip(upper=100)

    # Compute market impact costs with the square root model
    market_impact_costs = (
        trades.abs() * bips_market_impact_cost / 10000 * np.sqrt(pct_volume)
    ).sum(axis=1)

    return linear_costs + market_impact_costs


def compute_pnl(positions, returns, costs=None):
    """
    Compute the p&l of the positions, net of the costs if given

    :param positions: pd.DataFrame, some positions that have been reached
    :param returns: pd.DataFrame containing returns of instruments
    :param costs: pd.Series of hourly transaction costs, or None
    """

    pnl = positions.shift(1).mul(returns).sum(axis=1, min_count=1)
    pnl = pnl.reindex(positions.index)

    if costs is not None:
        pnl = pnl - costs.reindex(pnl.index).fillna(0)

    return pnl


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def compute_sharpe(pnl_portfolio, rfr_hourly=RFR_HOURLY):
    """
    Compute the sharpe ratio

    :param pnl_portfolio: pd.Series of returns of the portfolio considered
    :param rfr_hourly: float, the hourly risk free rate
    """

    # Compute excess returns
    excess_returns = pnl_portfolio - rfr_hourly

    # Compute sharpe ratio
    sharpe_ratio = (
        excess_returns.mean() / excess_returns.std() * np.sqrt(24 * 365)
    )

    return round(sharpe_ratio, 2)


def compute_p_value(positions, returns):
    """
    Compute the p-value of the t-statistic of the beta obtained
    by a regression of the future returns on the positions

    :param positions: pd.DataFrame, some positions that have been reached
    :param returns: pd.DataFrame containing returns of instruments
    """

    # Align positions and future returns
    well_indexed_data = pd.concat({
        "future_returns": returns.stack(),
        "positions": positions.shift(1).stack(),
    }, axis=1).dropna()

    # Regress future returns on positions
    ols = sm.OLS(
        endog=well_indexed_data["future_returns"],
        exog=sm.add_constant(well_indexed_data["positions"]),
    ).fit()

    return float(ols.pvalues["positions"])


def compute_pnl_statistics(
    pnl_portfolio,
    rfr_hourly,
    pnl_market,
    positions,
    returns,
):
    """
    Compute the statistics of the p&l over the full sample
    and over the most recent periods

    :param pnl_portfolio: pd.Series of returns of the portfolio considered
    :param rfr_hourly: float, the hourly risk free rate
    :param pnl_market: pd.Series of returns of the market portfolio
    :param positions: pd.DataFrame, some positions that have been reached
    :param returns: pd.DataFrame containing returns of instruments
    """

    pnl_portfolio = pnl_portfolio.dropna()

    # Last date of the p&l
    last_date = pnl_portfolio.index[-1]

    # First date of each period
    start_dates = {
        "Full Sample": pnl_portfolio.index[0],
        "1 Year": last_date - pd.Timedelta(days=365),
        "6 Months": last_date - pd.Timedelta(days=180),
        "3 Months": last_date - pd.Timedelta(days=90),
        "1 Month": last_date - pd.Timedelta(days=30),
    }

    # We will store the statistics of each period
    pnl_statistics = pd.DataFrame()

    for period_label, start_date in start_dates.items():

        # Extract the period
        pnl_period = pnl_portfolio.loc[start_date:]

        # Compute return
        pnl_statistics.loc["Return", period_label] = (
            (1 + pnl_period).prod() - 1)

        # Compute sharpe
        pnl_statistics.loc["Sharpe", period_label] = compute_sharpe(
            pnl_period, rfr_hourly)

        # Compute annualized volatility
        pnl_statistics.loc["Volatility", period_label] = (
            pnl_period.std() * np.sqrt(24 * 365))

        # Compute market correlation
        pnl_statistics.loc["Market Correlation", period_label] = (
            pnl_period.corr(pnl_market))

        # Compute p-value
        pnl_statistics.loc["P-Value", period_label] = compute_p_value(
            positions=positions.loc[start_date:],
            returns=returns.loc[start_date:],
        )

        # Compute max drawdown
        cumulative_pnl = (1 + pnl_period).cumprod()
        pnl_statistics.loc["Max Drawdown", period_label] = (
            1 - cumulative_pnl / cumulative_pnl.cummax().clip(lower=1)).max()

        # Compute win rate: share of the hours with a positive p&l
        pnl_statistics.loc["Win Rate", period_label] = (pnl_period > 0).mean()

    # Annualize the return of the full sample
    pnl_statistics.loc["Return", "Full Sample"] = (
        pnl_portfolio.mean() * 24 * 365)

    # Reformat figures
    pnl_statistics = pnl_statistics.style.format("{:.2%}")

    # Reformat sharpe
    pnl_statistics = pnl_statistics.format(
        "{:.2f}", subset=pd.IndexSlice[["Sharpe"], :])

    # Set background
    return pnl_statistics.set_properties(
        **{"background-color": graph_style["background"]})


def compute_heat_map(pnl_portfolio):
    """
    Compute the heat map of the returns per month and per year

    :param pnl_portfolio: pd.Series of returns of the portfolio considered
    """

    # Compute monthly returns
    heat_map = (1 + pnl_portfolio).groupby(
        [pnl_portfolio.index.year, pnl_portfolio.index.month]
    ).prod(min_count=1).unstack() - 1

    # Name the months
    heat_map = heat_map.rename(columns=dict(enumerate(calendar.month_abbr)))
    heat_map = heat_map.rename_axis(index=None, columns=None)

    # Largest monthly return
    max_return = heat_map.abs().max().max()

    # Add yearly returns
    heat_map["Year"] = (1 + pnl_portfolio).groupby(
        pnl_portfolio.index.year).prod(min_count=1) - 1

    # Format the heat map
    heat_map = heat_map.style.format("{:+.2%}", na_rep="").background_gradient(
        cmap=graph_style["heat_map"],
        vmin=-max_return,
        vmax=max_return,
        axis=None,
        text_color_threshold=0.2,
    )

    # Fit the page width
    return heat_map.set_table_styles([
        {"selector": "", "props": "width: 100%; table-layout: auto"},
        {"selector": "th, td", "props": "padding: 0.5em 0; text-align: center"},
    ])


def compute_weight_dominance(positions, returns):
    """
    For each month, the instrument with the largest average absolute weight,
    its average weight and its return over the month

    :param positions: pd.DataFrame, some positions that have been reached
    :param returns: pd.DataFrame containing returns of instruments
    """

    # Average absolute weight and return of each instrument per month
    monthly_weights = positions.abs().resample("MS").mean()
    monthly_returns = (1 + returns).resample("MS").prod(min_count=1) - 1

    # Keep the months with positions
    monthly_weights = monthly_weights.dropna(how="all")

    # Dominant instrument of each month
    weight_dominance = pd.DataFrame({
        "Instrument": monthly_weights.idxmax(axis=1),
        "Average Weight": monthly_weights.max(axis=1),
    })

    weight_dominance["Monthly Return"] = [
        monthly_returns.loc[date, instrument]
        for date, instrument in weight_dominance["Instrument"].items()
    ]

    weight_dominance.index = weight_dominance.index.strftime("%Y-%m")

    return weight_dominance.style.format({
        "Average Weight": "{:.2%}",
        "Monthly Return": "{:+.2%}",
    })


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _save_figure(save_as):
    """
    Save the current figure if a file is given (folders are created)

    :param save_as: str or Path, file where the figure is saved, or None
    """

    if save_as is None:
        return

    from pathlib import Path

    save_as = Path(save_as)
    save_as.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(
        save_as,
        dpi=200,
        bbox_inches="tight",
        facecolor=graph_style["background"],
    )


def plot_monthly_returns(pnl_portfolio, title="a Nice Try", save_as=None):
    """
    Display the heat map of the returns per month and per year as a figure

    :param pnl_portfolio: pd.Series of returns of the portfolio considered
    :param title: str, name of the portfolio for the plot
    :param save_as: str or Path, file where the figure is saved (optional)
    """

    # Compute monthly returns
    heat_map = (1 + pnl_portfolio).groupby(
        [pnl_portfolio.index.year, pnl_portfolio.index.month]
    ).prod(min_count=1).unstack() - 1
    heat_map = heat_map.reindex(columns=range(1, 13))

    # Add yearly returns
    heat_map[13] = (1 + pnl_portfolio).groupby(
        pnl_portfolio.index.year).prod(min_count=1) - 1

    # Color scale symmetric around 0, on the monthly returns
    max_return = heat_map.iloc[:, :12].abs().max().max()

    fig, ax = plt.subplots(figsize=(12, 0.55 * len(heat_map) + 0.9))
    ax.imshow(
        heat_map.iloc[:, :12].reindex(columns=range(1, 14)).values,
        cmap=graph_style["heat_map"],
        vmin=-max_return,
        vmax=max_return,
        aspect="auto",
    )

    # Write each return
    for i in range(heat_map.shape[0]):
        for j in range(heat_map.shape[1]):
            value = heat_map.iat[i, j]
            if pd.notna(value):
                ax.text(j, i, f"{value:+.2%}", ha="center", va="center",
                        fontsize=9, fontweight="bold" if j == 12 else None)

    ax.set_xticks(range(13), list(calendar.month_abbr)[1:] + ["Year"])
    ax.set_yticks(range(len(heat_map)), heat_map.index)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(f"Monthly returns of {title}")

    _save_figure(save_as)
    plt.show()

def plot_pnl_lags(
    positions,
    returns,
    rfr_hourly,
    title="a Nice Try",
    lags=(0, 1, 2, 3, 6, 12),
    save_as=None,
):
    """
    Display the cumulative returns of the positions for different lags

    :param positions: pd.DataFrame, some positions that have been reached
    :param returns: pd.DataFrame containing returns of instruments
    :param rfr_hourly: float, the hourly risk free rate
    :param title: str, name of the portfolio for the plot
    :param lags: list of int, corresponding to the number of hours to
                 reach the positions
    :param save_as: str or Path, file where the figure is saved (optional)
    """

    # Compute p&l and sharpe for different lags
    pnl_lags = {}
    for lag in lags:
        pnl_lag = positions.shift(1 + lag).mul(returns).sum(axis=1, min_count=1)
        lag_label = f"Lag {lag}, sharpe={compute_sharpe(pnl_lag, rfr_hourly)}"
        pnl_lags[lag_label] = pnl_lag

    # Compute cumulative returns
    pnl_lags = pd.concat(pnl_lags, axis=1).dropna()
    cumulative_pnl_lags = (1 + pnl_lags).cumprod().resample("24h").last()

    # Display
    cumulative_pnl_lags.plot(
        title=f"Cumulative returns of {title}",
        logy=True,
        colormap=graph_style["lags"],
    )
    _save_figure(save_as)
    plt.show()


def compute_rolling_sharpe(
    pnl_portfolio,
    rfr_hourly,
    window,
    title="a Nice Try",
):
    """
    Compute and display the sharpe ratio over a rolling window

    :param pnl_portfolio: pd.Series of returns of the portfolio considered
    :param rfr_hourly: float, the hourly risk free rate
    :param window: int, the number of hours of the rolling window
    :param title: str, name of the portfolio for the plot
    """

    # Compute excess returns
    excess_returns = pnl_portfolio - rfr_hourly

    # Compute rolling sharpe
    rolling_sharpe = (
        excess_returns.rolling(window, window // 5).mean()
        / excess_returns.rolling(window, window // 5).std()
        * np.sqrt(24 * 365)
    )

    # Display
    rolling_sharpe.resample("24h").last().plot(
        title=f"Rolling sharpe of {title}",
    )
    plt.show()


def plot_leverage(positions, title="a Nice Try"):
    """
    Display the leverage over time

    :param positions: pd.DataFrame, some positions that have been reached
    :param title: str, name of the portfolio for the plot
    """

    # Compute leverage
    leverage = positions.abs().sum(axis=1)

    # Display
    leverage.resample("24h").last().plot(
        title=f"Leverage of {title}",
        ylim=(0, None),
    )
    plt.show()


def plot_turnover(positions, title="a Nice Try"):
    """
    Display the daily turnover over time

    :param positions: pd.DataFrame, some positions that have been reached
    :param title: str, name of the portfolio for the plot
    """

    # Compute trades
    trades = positions.fillna(0).diff()

    # Compute daily turnover
    turnover = trades.abs().sum(axis=1).resample("24h").sum()

    # Display
    turnover.plot(
        title=f"Daily turnover of {title}, mean={round(turnover.mean(), 2)}",
        ylim=(0, None),
    )
    plt.show()


def plot_rolling_std(pnl_portfolio, window, title="a Nice Try", save_as=None):
    """
    Display the volatility over a rolling window

    :param pnl_portfolio: pd.Series of returns of the portfolio considered
    :param window: int, the number of hours of the rolling window
    :param title: str, name of the portfolio for the plot
    :param save_as: str or Path, file where the figure is saved (optional)
    """

    # Compute Annualized Volatility
    rolling_std = pnl_portfolio.rolling(window, window // 5).std()
    rolling_std = rolling_std * np.sqrt(24 * 365) * 100

    # Display
    rolling_std.resample("24h").last().plot(
        title=f"Rolling volatility of {title}",
        ylim=(0, None),
    )

    # Scale in percent
    plt.gca().yaxis.set_major_formatter(PercentFormatter())
    _save_figure(save_as)
    plt.show()


def plot_rolling_beta(
    pnl_portfolio,
    pnl_market,
    window,
    title="a Nice Try",
    save_as=None,
):
    """
    Display the beta to the market and the correlation with the market
    over a rolling window

    :param pnl_portfolio: pd.Series of returns of the portfolio considered
    :param pnl_market: pd.Series of returns of the market portfolio
    :param window: int, the number of hours of the rolling window
    :param title: str, name of the portfolio for the plot
    :param save_as: str or Path, file where the figure is saved (optional)
    """

    rolling_statistics = {}

    # Compute rolling correlation
    rolling_corr = pnl_portfolio.rolling(window, window // 5).corr(pnl_market)

    # Ratio of the volatilities
    std_ratio = pnl_portfolio.rolling(window, window // 5).std().div(
        pnl_market.rolling(window, window // 5).std())

    # Compute rolling beta
    rolling_statistics["beta"] = rolling_corr * std_ratio
    rolling_statistics["correlation"] = rolling_corr

    # Display
    rolling_statistics = pd.concat(rolling_statistics, axis=1)
    rolling_statistics.resample("24h").last().plot(
        title=f"Rolling beta and correlation to the market of {title}",
    )
    _save_figure(save_as)
    plt.show()


def plot_drawdowns(pnl_portfolio, title="a Nice Try", save_as=None):
    """
    Display the drawdowns over time

    :param pnl_portfolio: pd.Series of returns of the portfolio considered
    :param title: str, name of the portfolio for the plot
    :param save_as: str or Path, file where the figure is saved (optional)
    """

    # Compute cumulative returns
    cumulative_pnl = (1 + pnl_portfolio).cumprod()

    # Compute drawdowns in percent
    drawdowns = (1 - cumulative_pnl / cumulative_pnl.cummax()) * 100

    # Display the worst of each day
    drawdowns.resample("24h").max().plot(
        title=f"Drawdowns of {title}, max={drawdowns.max():.2f}%",
        ylim=(0, None),
    )

    # Scale in percent
    plt.gca().yaxis.set_major_formatter(PercentFormatter())
    _save_figure(save_as)
    plt.show()


def plot_positions(
    positions,
    returns,
    volume,
    capital,
    window,
    title="a Nice Try",
):
    """
    Display the distribution of the positions

    :param positions: pd.DataFrame, some positions that have been reached
    :param returns: pd.DataFrame containing returns of instruments
    :param volume: pd.DataFrame containing volumes of instruments in USD
    :param capital: float, the capital invested in the strategy in USD
    :param window: int, the number of hours of the rolling window
    :param title: str, name of the portfolio for the plot
    """

    positions_statistics = {}

    # Weights in percent
    positions_statistics["Weights (%)"] = positions.stack() * 100

    # Sizes in percent of average daily volume (ADV)
    positions_statistics["Sizes (% of ADV)"] = (
        positions.abs() * capital
        / (volume.rolling(window, window // 5).mean() * 24)
        * 100
    ).stack()

    # Volatilities in percent
    positions_statistics["Volatilities (%)"] = (
        positions.abs()
        * returns.rolling(window, window // 5).std() * np.sqrt(24 * 365)
        * 100
    ).stack()

    # Display the distributions
    pd.concat(positions_statistics, axis=1).hist(
        bins=100, log=True, grid=False, layout=(1, 3))
    plt.suptitle(f"Positions of {title}")
    plt.show()


# ---------------------------------------------------------------------------
# Full analysis
# ---------------------------------------------------------------------------

def analyze_alpha(
    alpha,
    returns,
    rfr_hourly=RFR_HOURLY,
    pnl_market=None,
    volume=None,
    capital=CAPITAL,
    window=ANALYTICS_ROLLING_WINDOW,
    title="a Nice Try",
    display_full_analytics=False,
    output_sharpe=False,
    ranked=True,
):
    """
    Provide an economic analysis of some alpha

    :param alpha: pd.DataFrame containing expectations
                  about future instruments prices variations
    :param returns: pd.DataFrame containing returns of instruments
    :param rfr_hourly: float, the hourly risk free rate
    :param pnl_market: pd.Series of returns of the market portfolio
    :param volume: pd.DataFrame containing volumes of instruments in USD
    :param capital: float, the capital invested in the strategy in USD
    :param window: int, the number of hours of the rolling window
    :param title: str, name of the alpha for cumulative p&l plot
    :param display_full_analytics: bool, display all the analytics if True
    :param output_sharpe: bool, only output the sharpe ratio if True
    :param ranked: bool, positions proportional to the ranked alpha if True,
                   to the alpha itself otherwise
    """

    # Take positions as a function of expected returns
    positions = alpha_to_positions(alpha, ranked=ranked)

    # Compute p&l
    pnl = positions.shift(1).mul(returns).sum(axis=1, min_count=1)

    # Output sharpe if requested
    if output_sharpe:
        return compute_sharpe(pnl, rfr_hourly)

    # Display the cumulative returns for different lags
    plot_pnl_lags(
        positions=positions,
        returns=returns,
        rfr_hourly=rfr_hourly,
        title=title,
    )

    # Display the statistics
    display(compute_pnl_statistics(
        pnl_portfolio=pnl,
        rfr_hourly=rfr_hourly,
        pnl_market=pnl_market,
        positions=positions,
        returns=returns,
    ))

    # Display full analytics if requested
    if display_full_analytics:

        # Heat map
        display(compute_heat_map(pnl_portfolio=pnl))

        # Rolling sharpe
        compute_rolling_sharpe(
            pnl_portfolio=pnl,
            rfr_hourly=rfr_hourly,
            window=window,
            title=title,
        )

        # Leverage
        plot_leverage(positions=positions, title=title)

        # Turnover
        plot_turnover(positions=positions, title=title)

        # Rolling volatility
        plot_rolling_std(pnl_portfolio=pnl, window=window, title=title)

        # Rolling beta and correlation
        plot_rolling_beta(
            pnl_portfolio=pnl,
            pnl_market=pnl_market,
            window=window,
            title=title,
        )

        # Drawdowns
        plot_drawdowns(pnl_portfolio=pnl, title=title)

        # Positions
        if volume is not None:
            plot_positions(
                positions=positions,
                returns=returns,
                volume=volume,
                capital=capital,
                window=window,
                title=title,
            )

        # Dominant instrument of each month
        display(compute_weight_dominance(positions=positions, returns=returns))


def assess_parameter_sensitivity(sharpes):
    """
    Compute the heat map of the sharpe ratios per set of parameters

    :param sharpes: pd.DataFrame of sharpe ratios, one per set of parameters
    """

    # Largest sharpe
    max_sharpe = sharpes.abs().max().max()

    # Format the heat map
    return sharpes.style.format("{:.2f}").background_gradient(
        cmap=graph_style["heat_map"],
        vmin=-max_sharpe,
        vmax=max_sharpe,
        axis=None,
        text_color_threshold=0.2,
    )


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------

def bundle_deck(report_dir, key_numbers, file_name):
    """
    Pack a deck into one self-contained HTML file: figures and key numbers are
    embedded, so it opens in any browser and prints to PDF (no Chrome needed
    on the server)

    :param report_dir: str or Path, folder of deck.html and of its figures/
    :param key_numbers: dict, values shown in the slides' [data-key] fields
    :param file_name: str, name of the HTML file written in report_dir
    :return: Path, file written
    """

    import base64
    import json
    import re
    from pathlib import Path

    report_dir = Path(report_dir)
    html = (report_dir / "deck.html").read_text(encoding="utf-8")

    # Figures as data URIs; missing ones keep their path and show as placeholders
    def embed_figure(match):
        path = report_dir / match.group(1)
        if not path.exists():
            return match.group(0)
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        return f'data-src="data:image/png;base64,{data}"'

    html = re.sub(r'data-src="([^"]+\.png)"', embed_figure, html)

    # Key numbers inline, in place of the key_numbers.js file
    html = html.replace(
        '<script src="key_numbers.js"></script>',
        f"<script>window.KEY_NUMBERS = {json.dumps(key_numbers)};</script>",
    )

    output = report_dir / file_name
    output.write_text(html, encoding="utf-8")
    return output


# ---------------------------------------------------------------------------
# Alpha files and their combination
# ---------------------------------------------------------------------------

def compute_liquid_universe(close, returns, volume, adv_window=ADV_WINDOW,
                            min_adv=MIN_ADV):
    """
    Instruments that can be traded at each hour: a price, a return and an
    average daily volume above a threshold, as in final_alpha_combination.ipynb

    :param close: pd.DataFrame of close prices
    :param returns: pd.DataFrame containing returns of instruments
    :param volume: pd.DataFrame containing volumes of instruments in USD
    :param adv_window: int, hours of the average daily volume
    :param min_adv: float, minimum average daily volume in USD
    :return: pd.DataFrame of booleans
    """

    # Average daily volume in USD, known at each hour
    adv = volume.rolling(adv_window, adv_window // 5).mean() * 24

    return close.notna() & returns.notna() & (adv >= min_adv)


def compute_pnl_net_of_costs(
    positions,
    returns,
    volume,
    capital=CAPITAL,
    bips_transaction_cost=BIPS_TRANSACTION_COST,
    bips_market_impact_cost=BIPS_MARKET_IMPACT_COST,
    lag=0,
):
    """
    Hourly p&l of positions reached lag hours late, net of transaction costs

    :param positions: pd.DataFrame, some positions that have been reached
    :param returns: pd.DataFrame containing returns of instruments
    :param volume: pd.DataFrame containing volumes of instruments in USD
    :param capital: float, the capital invested in the strategy in USD
    :param bips_transaction_cost: float, linear costs in bips of the traded amount
    :param bips_market_impact_cost: float, market impact in bips of a trade of
                                    1% of the volume
    :param lag: int, the number of hours to reach the positions
    """

    positions = positions.shift(lag)
    costs = compute_transaction_costs(
        positions=positions,
        volume=volume,
        capital=capital,
        bips_transaction_cost=bips_transaction_cost,
        bips_market_impact_cost=bips_market_impact_cost,
    )

    return compute_pnl(positions, returns, costs)


def compute_period_sharpes(pnl, periods=PERIODS, rfr_hourly=RFR_HOURLY):
    """
    Sharpe of a p&l over each period

    :param pnl: pd.Series of returns of the portfolio considered
    :param periods: dict of (first date, last date) per period name
    :param rfr_hourly: float, the hourly risk free rate
    """

    return pd.Series({
        period: compute_sharpe(pnl.loc[start:last], rfr_hourly)
        for period, (start, last) in periods.items()
    })


def compute_daily_pnl(pnl):
    """
    Daily compounded returns of an hourly p&l

    :param pnl: pd.Series or pd.DataFrame of hourly returns
    """

    return (1 + pnl).resample("24h").prod(min_count=1) - 1


def select_parameter(
    candidates,
    family,
    candidate_pnl,
    periods=PERIODS,
    design_period=DESIGN_PERIOD,
    rfr_hourly=RFR_HOURLY,
):
    """
    Sharpe of each candidate alpha over each period, and the best one over the
    design period. Only the design period is used for the choice: the others
    are shown to judge it.

    :param candidates: dict of functions without argument building each alpha
    :param family: str, name of the alpha family for the display
    :param candidate_pnl: function giving the hourly p&l of an alpha
    :param periods: dict of (first date, last date) per period name
    :param design_period: str, the period of the choice
    :param rfr_hourly: float, the hourly risk free rate
    :return: str, label of the candidate kept
    """

    sharpes = pd.DataFrame({
        label: compute_period_sharpes(
            candidate_pnl(build_alpha()), periods, rfr_hourly)
        for label, build_alpha in candidates.items()
    }).T

    display(assess_parameter_sensitivity(sharpes))
    best = sharpes[design_period].idxmax()
    print(f"{family}: {best} kept (best sharpe over {design_period})")

    return best


def cross_sectional_residual(y, x):
    """
    Residual of the regression of y on x across instruments, each hour:
    the part of y that x does not explain

    :param y: pd.DataFrame, the characteristic to clean
    :param x: pd.DataFrame, the characteristic to remove from y
    """

    x = x.reindex_like(y)
    both = y.notna() & x.notna()
    y_demeaned = y.where(both).sub(y.where(both).mean(axis=1), axis=0)
    x_demeaned = x.where(both).sub(x.where(both).mean(axis=1), axis=0)

    beta = (x_demeaned * y_demeaned).sum(axis=1) / (x_demeaned ** 2).sum(axis=1)

    return y_demeaned.sub(x_demeaned.mul(beta, axis=0))


def combine_positions(positions_by_alpha, weights=None):
    """
    Portfolio holding the positions of several alphas with given weights, an
    instrument missing from an alpha counting as 0 in it, brought back to a
    leverage of 1

    :param positions_by_alpha: dict of pd.DataFrame, positions of each alpha
                               (dollar neutral, leverage of 1)
    :param weights: dict of float, weight of each alpha (None: equal weights)
    :return: pd.DataFrame of positions, and pd.Series of the leverage of the
             weighted sum before it is brought back to 1
    """

    if weights is None:
        weights = {name: 1 / len(positions_by_alpha) for name in positions_by_alpha}

    # Every hour and instrument of any alpha
    index = positions_by_alpha[next(iter(positions_by_alpha))].index
    columns = pd.Index([])
    for positions in positions_by_alpha.values():
        index = index.union(positions.index)
        columns = columns.union(positions.columns)
    aligned = {
        name: positions.reindex(index=index, columns=columns)
        for name, positions in positions_by_alpha.items()
    }

    # Weighted sum of the positions
    combined = sum(
        weights[name] * positions.fillna(0) for name, positions in aligned.items()
    )

    # Instruments held by at least one alpha
    held = pd.DataFrame(False, index=index, columns=columns)
    for positions in aligned.values():
        held = held | positions.notna()
    combined = combined.where(held)

    # Leverage back to 1
    gross_exposure = combined.abs().sum(axis=1)
    return combined.div(gross_exposure.replace(0, np.nan), axis=0), gross_exposure
