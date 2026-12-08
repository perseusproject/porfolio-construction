
import pandas as pd


def compute_triple_returns(returns, corr_window, number_pair):
    """
    Compute the returns of the pair of each instrument. Its pair is the
    instrument most correlated with it. The pairs change every month.

    :param returns: pd.DataFrame containing returns of instruments
    :param corr_window: int, the number of days to compute the correlations
    :param number_pair: int, the number of asset to compute the returns spread
    """

    pair_returns = []

    monthly_index = returns.resample(
        "MS").mean().index  # just to recup month index

    for start_date in monthly_index:

        # Correlations over the days before the month
        pair_corr = returns.loc[
            start_date - pd.Timedelta(days=corr_window):
            start_date - pd.Timedelta(hours=1)
        ].corr(min_periods=24 * corr_window // 5)  # if we do not have - 1h is it data leakage ?

        # Leave each instrument out of its own pair
        for instrument in pair_corr.index:
            pair_corr.loc[instrument, instrument] = np.nan

        # Select the most correlated instrument
        if number_pair == 1:
            pairs = pair_corr.dropna(how="all").idxmax(axis=1)
        else:
            pairs = pair_corr.dropna(how="all").apply(
                lambda row: row.nlargest(number_pair).index.tolist(), axis=1)

        # Returns of the month following pair identification
        last_date = start_date + \
            pd.DateOffset(months=1) - pd.Timedelta(hours=1)
        period_returns = returns.loc[start_date:last_date]

        # Returns of the pair of each instrument over the month
        if number_pair == 1:
            period_pair_returns = {
                instrument: period_returns[pair]
                for instrument, pair in pairs.items()
            }
        else:
            period_pair_returns = {
                instrument: period_returns[pair].mean(axis=1)
                for instrument, pair in pairs.items()
            }
        pair_returns.append(
            pd.DataFrame(period_pair_returns, index=period_returns.index))

    return pd.concat(pair_returns)


sharpes = pd.DataFrame()
for nb in [1, 2, 3]:
    pair_returns = compute_triple_returns(
        returns=returns, corr_window=30, number_pair=nb)

    # We will store the sharpes of each window

    # Windows in hours
    for window in [1, 2, 3, 6, 12, 24, 48]:

        # Create a pair trading alpha on the spread to the pair
        alpha_name = f"Pair Trading {window}h with {nb} asset"

        # Compute spread to the pair
        spread = returns - pair_returns

        # The cumulated spread over a window is supposed to revert
        alpha = -spread.rolling(window, 1).mean()

        # Compute its sharpe over the period to design the alphas
        sharpe = analyze_alpha(
            alpha=alpha.loc[start_date_alphas:last_date_alphas],
            returns=returns.loc[start_date_alphas:last_date_alphas],
            rfr_hourly=rfr_hourly,
            pnl_market=pnl_market,
            output_sharpe=True,
        )

        # Store it
        sharpes.loc[f"sharpe with {nb} asset", f"{window}h"] = sharpe

# Compute and display the heat map
assess_parameter_sensitivity(sharpes)
