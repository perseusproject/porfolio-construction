"""
Cointegration alpha: mean reversion of cointegrated log-price spreads.

For each instrument, preselect several correlated partners using only
historical data. Select the partner with the smallest acceptable
Engle-Granger p-value, estimate a hedge ratio, and reverse the standardized
spread over the following month. The signal is hourly even when the
estimation uses a coarser frequency.

Usage, in a notebook:

    import alpha_cointegration
    positions, parameters = alpha_cointegration.build_positions(data, universe)

Dependencies: statsmodels, joblib, pandas, numpy and the team's
signal_analytics module.
"""

from functools import lru_cache

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from statsmodels.tsa.stattools import coint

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

# Parameter grid used in the notebook.
WINDOWS_DAYS = [30, 60, 90, 120]
P_THRESHOLDS = [0.01, 0.025, 0.05]

# Fixed settings for the build_positions search.
N_CANDIDATES = 5
ESTIMATION_STEP = 4
MAXLAG = 2
N_JOBS = 4


def compute_cointegration_alpha(
    close,
    window=60,
    n_candidates=5,
    p_threshold=0.05,
    estimation_step=1,
    maxlag=6,
    n_jobs=4,
    return_pvalues=False,
):
    """
    Multi-candidate monthly cointegration signal.

    :param close: pd.DataFrame of hourly closing prices
    :param window: int, historical estimation window in days
    :param n_candidates: int, most correlated partners to test per coin
    :param p_threshold: float, maximum acceptable cointegration p-value
    :param estimation_step: int, spacing of estimation observations in hours
    :param maxlag: int, fixed ADF lag in estimation observations
    :param n_jobs: int, number of parallel monthly workers
    :param return_pvalues: bool, also return monthly selected p-values
    :return: hourly alpha, or (hourly alpha, monthly p-values) if requested

    Defaults reproduce the supplied standalone function. For grid searches,
    build_positions uses the faster 4-hour estimation configuration.
    """

    if window < 1 or n_candidates < 1 or estimation_step < 1 or maxlag < 0:
        raise ValueError("Invalid lookback, candidate count, step or ADF lag")
    if not 0 < p_threshold <= 1:
        raise ValueError("p_threshold must be in (0, 1]")

    log_close = np.log(close.where(close > 0))
    log_close = log_close.sort_index().asfreq("h")

    monthly_index = log_close.resample("MS").size().index

    def compute_month(start_date):

        hist = log_close.loc[
            start_date - pd.Timedelta(days=window):
            start_date - pd.Timedelta(hours=1)
        ]

        hist = hist.dropna(axis=1)
        hist = hist.iloc[::estimation_step]
        hist = hist.loc[:, hist.std() > 0]

        last_date = (
            start_date + pd.DateOffset(months=1)
            - pd.Timedelta(hours=1)
        )

        period = log_close.loc[start_date:last_date]

        selected_pvalues = pd.Series(
            np.nan, index=hist.columns, name=start_date, dtype=float
        )

        if hist.shape[1] < 2 or len(hist) < 2 * maxlag + 8:
            return pd.DataFrame(index=period.index), selected_pvalues

        # Correlation-based candidate selection
        corr = hist.diff().corr().to_numpy(copy=True)
        np.fill_diagonal(corr, np.nan)

        candidates = np.argsort(
            -corr, axis=1, kind="stable"
        )[:, :n_candidates]

        # Work with NumPy arrays inside the expensive loop.
        historical = np.ascontiguousarray(hist.to_numpy().T)
        prices = period[hist.columns].to_numpy()

        result = np.full(prices.shape, np.nan)

        for i in range(len(hist.columns)):

            best_pvalue = p_threshold
            best_pair = None

            for j in candidates[i]:

                if not np.isfinite(corr[i, j]):
                    continue

                stat, pvalue, _ = coint(
                    historical[i],
                    historical[j],
                    maxlag=maxlag,
                    autolag=None,
                )

                if np.isfinite(stat) and pvalue < best_pvalue:
                    best_pvalue = pvalue
                    best_pair = j

            if best_pair is None:
                continue

            beta, intercept = np.polyfit(
                historical[best_pair],
                historical[i],
                1,
            )

            spread_hist = (
                historical[i]
                - intercept
                - beta * historical[best_pair]
            )

            spread_mean = spread_hist.mean()
            spread_std = spread_hist.std(ddof=1)

            if spread_std < 1e-8:
                continue

            spread = (
                prices[:, i]
                - intercept
                - beta * prices[:, best_pair]
            )

            result[:, i] = -(spread - spread_mean) / spread_std
            selected_pvalues.iloc[i] = best_pvalue

        alpha_month = pd.DataFrame(
            result,
            index=period.index,
            columns=hist.columns,
        )

        return alpha_month, selected_pvalues

    # Limit numerical-library threads to avoid CPU oversubscription.
    with parallel_config(backend="loky", inner_max_num_threads=1):

        monthly_results = Parallel(n_jobs=n_jobs)(
            delayed(compute_month)(date)
            for date in monthly_index
        )

    if not monthly_results:
        alpha = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
        monthly_pvalues = pd.DataFrame(
            index=monthly_index, columns=close.columns, dtype=float
        )
    else:
        alpha = pd.concat(
            [signal for signal, _ in monthly_results]
        ).reindex(index=close.index, columns=close.columns)

        monthly_pvalues = pd.DataFrame(
            [pvalues for _, pvalues in monthly_results]
        ).reindex(index=monthly_index, columns=close.columns)

    if return_pvalues:
        return alpha, monthly_pvalues

    return alpha


def build_positions(
    data,
    universe,
    window=None,
    p_threshold=None,
    n_candidates=N_CANDIDATES,
    estimation_step=ESTIMATION_STEP,
    maxlag=MAXLAG,
    n_jobs=N_JOBS,
    ranked=True,
    capital=CAPITAL,
    bips_transaction_cost=BIPS_TRANSACTION_COST,
    bips_market_impact_cost=BIPS_MARKET_IMPACT_COST,
    periods=PERIODS,
    design_period=DESIGN_PERIOD,
    rfr_hourly=RFR_HOURLY,
):
    """
    Build dollar-neutral, unit-gross positions on the trading universe.

    :param data: dict of hourly DataFrames from load_data
    :param universe: pd.DataFrame of booleans, tradable instruments
    :param window: int, estimation window in days, or None to optimize
    :param p_threshold: float, cointegration p-value limit, or None to optimize
    :param n_candidates: int, correlated partners tested per instrument
    :param estimation_step: int, estimation spacing in hours
    :param maxlag: int, fixed ADF lag in estimation observations
    :param n_jobs: int, parallel workers
    :param ranked: bool, rank alpha before portfolio construction (team default);
        False uses the actual spread z-scores
    :param capital: float, strategy capital in USD
    :param bips_transaction_cost: float, linear costs in bips
    :param bips_market_impact_cost: float, market impact in bips
    :param periods: dict of (first date, last date) per period
    :param design_period: str, period for net Sharpe parameter selection
    :param rfr_hourly: float, hourly risk-free rate
    :return: (pd.DataFrame of positions, dict of selected parameters)
    """

    close = data["close"]

    windows = WINDOWS_DAYS if window is None else [window]
    thresholds = P_THRESHOLDS if p_threshold is None else [p_threshold]
    max_threshold = max(thresholds)

    # A stricter p-value limit cannot select a different partner: either
    # the minimum-p-value partner still passes, or the coin is excluded.
    # Fit once at the largest threshold, then mask for smaller thresholds.
    # Cache only the most recent window to limit hourly matrix memory.
    @lru_cache(maxsize=1)
    def fitted_of(days):

        alpha, monthly_pvalues = compute_cointegration_alpha(
            close,
            window=days,
            n_candidates=n_candidates,
            p_threshold=max_threshold,
            estimation_step=estimation_step,
            maxlag=maxlag,
            n_jobs=n_jobs,
            return_pvalues=True,
        )

        hourly_pvalues = None
        if len(thresholds) > 1:
            hourly_pvalues = monthly_pvalues.reindex(
                alpha.index, method="ffill"
            )

        return alpha, hourly_pvalues

    def alpha_of(days, threshold):
        alpha, hourly_pvalues = fitted_of(days)

        if threshold == max_threshold:
            return alpha

        return alpha.where(hourly_pvalues < threshold)

    def positions_of(alpha):
        positions = alpha_to_positions(alpha.where(universe), ranked=ranked)
        return positions.reindex(index=close.index, columns=close.columns)

    candidates = {
        f"{days}d, p={threshold:g}": (days, threshold)
        for days in windows
        for threshold in thresholds
    }

    # Same cost-aware design-period selection as the other alpha modules.
    if len(candidates) > 1:
        best = select_parameter(
            candidates={
                label: (lambda params=params: alpha_of(*params))
                for label, params in candidates.items()
            },
            family="Cointegration",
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

    window, p_threshold = selected

    parameters = {
        "window": window,
        "p_threshold": p_threshold,
        "n_candidates": n_candidates,
        "estimation_step": estimation_step,
        "maxlag": maxlag,
        "ranked": ranked,
    }

    return positions_of(alpha_of(*selected)), parameters
