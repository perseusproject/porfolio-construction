"""
Portfolio construction: an hourly optimizer turning expected returns into
positions, with the penalties and constraints of the third lecture (Further
Biases & Portfolio Construction).

At each hour t, with w_prev the positions of the previous hour:

    max  mu' w  -  tc_penalty * fee * sum |w - w_prev|                 (p. 6-7)
                -  impact_penalty * sum c_i |w_i - w_prev_i| ** 1.5      (p. 6)
                -  volatility_penalty * w' Omega w                      (p. 14)

    subject to
        sum |w_i| <= leverage                                           (p. 3)
        |sum w_i| <= dollar_exposure                                    (p. 4)
        |sum w_i beta_i,M| <= market_exposure                           (p. 11)
        |sum w_i beta_i,F| <= factor_exposure, for each factor F        (p. 13)
        sqrt(w' Omega w) <= volatility_target                           (p. 14-16)
        |w_i| <= max_weight                                             (p. 17)
        |w_i| sigma_i <= max_weight_volatility                          (p. 17)
        |w_i| capital / ADV_i <= max_adv                                (p. 18)
        |sum w_i z_i,F| <= max_score_correlation * leverage             (p. 19-20)
        |sum of w_i in each group| <= group_exposure                    (p. 22)
        |w_i - w_prev_i| <= max_trade, sum |w - w_prev| <= max_turnover (p. 23)

Omega is a one-factor (market) risk model, Omega = sigma_M^2 beta beta' + D
(p. 15). Every risk input at hour t only uses returns up to t. Positions are
reached at the close of t and earn the return of t + 1, as in the rest of the
repository; the drift of the positions between two hours is neglected, as in
the course.

Usage, in a notebook:

    import portfolio_optimizer as po
    inputs = po.build_inputs(predictions, data, universe, ...)
    positions, report = po.optimize_positions(inputs, {"max_weight": 0.02})
"""

import time
import warnings

import cvxpy as cp
import numpy as np
import pandas as pd

from signal_analytics import (
    CAPITAL,
    RFR_HOURLY,
    alpha_to_positions,
    compute_pnl,
    compute_pnl_net_of_costs,
    compute_period_sharpes,
)

HOURS_PER_YEAR = 24 * 365

# Every setting of the optimizer. None (or 0 for a penalty): the trick is off.
DEFAULT_CONFIG = dict(
    # "predictions": the model's forecasts of the next hour return, used as is;
    # "regression": their cross-sectional z-score times the rolling slope of
    # the next hour returns on it (p. 7)
    expected_returns="predictions",
    leverage=1.0,                 # L, sum of |w|
    dollar_exposure=0.0,          # DE, |sum of w|
    tc_penalty=0.0,               # lambda on the broker fee of the trades
    fee_bips=2.0,                 # broker fee in the penalty, bips of the traded amount
    impact_penalty=0.0,           # lambda on the square-root market impact
    impact_bips=5.0,              # bips for a trade of 1% of the hourly volume
    market_exposure=None,         # ME, |beta of the portfolio to the market|
    factor_exposure=None,         # FE, |beta to each factor| (size, volatility, ...)
    volatility_target=None,       # VC, annualized volatility of the portfolio
    volatility_penalty=0.0,       # lambda on the hourly variance of the portfolio
    max_weight=None,              # max |w_i|
    max_weight_volatility=None,   # max |w_i| x annualized volatility of instrument i
    max_adv=None,                 # max |w_i| x capital / ADV_i
    max_score_correlation=None,   # max |correlation| with each factor score
    group_exposure=None,          # max |sum of w| in each size group
    max_trade=None,               # max |w_i - w_prev_i| per hour
    max_turnover=None,            # max sum |w - w_prev| per hour
)

# Factors of the beta and score correlation constraints
FACTORS = ["size", "low volatility", "momentum", "reversal"]


# ---------------------------------------------------------------------------
# Inputs: expected returns and risk model, one row per hour
# ---------------------------------------------------------------------------

def rolling_beta(returns, factor, window):
    """
    Rolling sensitivity of each instrument's returns to a factor return, over
    the last window hours (the hour itself included)

    :param returns: pd.DataFrame of hourly returns of instruments
    :param factor: pd.Series of hourly returns of the factor
    :param window: int, number of hours of the estimation
    :return: pd.DataFrame of betas, and pd.Series of the factor variance
    """

    min_periods = window // 5
    factor = factor.reindex(returns.index)

    # Only the hours where both the instrument and the factor have a return
    both = returns.notna() & factor.notna().to_numpy()[:, None]
    r = returns.where(both)
    f = pd.DataFrame(
        np.where(both, factor.to_numpy()[:, None], np.nan),
        index=returns.index, columns=returns.columns,
    )

    mean_r = r.rolling(window, min_periods).mean()
    mean_f = f.rolling(window, min_periods).mean()
    covariance = (r * f).rolling(window, min_periods).mean() - mean_r * mean_f
    variance_f = (f ** 2).rolling(window, min_periods).mean() - mean_f ** 2

    factor_variance = factor.rolling(window, min_periods).var()

    return covariance / variance_f.where(variance_f > 0), factor_variance


def compute_factor_scores(returns, market_cap, score_window):
    """
    Score of each instrument on each factor of FACTORS (sign is irrelevant:
    the scores and betas are only used to neutralize the portfolio)

    :param returns: pd.DataFrame of hourly returns
    :param market_cap: pd.DataFrame of market capitalisations
    :param score_window: int, hours of the volatility and momentum windows
    """

    min_periods = score_window // 5

    return {
        "size": np.log(market_cap.where(market_cap > 0)),
        "low volatility": -returns.rolling(score_window, min_periods).std(),
        "momentum": returns.rolling(score_window, min_periods).sum(),
        "reversal": -returns.rolling(24, 12).sum(),
    }


def cross_sectional_zscore(frame, mask):
    """Center and standardize each row over the instruments of the mask"""

    frame = frame.where(mask)
    frame = frame.sub(frame.mean(axis=1), axis=0)

    return frame.div(frame.std(axis=1).replace(0, np.nan), axis=0)


def regression_expected_returns(predictions, returns, mask, window):
    """
    Expected returns scaled by a regression (p. 7): mu_t = beta_t S_t, with
    S_t the cross-sectional z-score of the predictions and beta_t the pooled
    slope of r_{s+1} on S_s over the last window hours (s + 1 <= t: only
    returns known at t)

    :param predictions: pd.DataFrame of the model's predictions
    :param returns: pd.DataFrame of hourly returns
    :param mask: pd.DataFrame of booleans, the instruments that can be traded
    :param window: int, number of hours of the regression
    """

    score = cross_sectional_zscore(predictions, mask)
    next_returns = returns.shift(-1).reindex_like(score)

    # Products of the hour s, known at s + 1, hence shifted by one hour
    both = score.notna() & next_returns.notna()
    numerator = (score * next_returns).where(both).sum(axis=1).shift(1)
    denominator = (score ** 2).where(both).sum(axis=1).shift(1)

    slope = (
        numerator.rolling(window, window // 5).sum()
        / denominator.rolling(window, window // 5).sum()
    )

    return score.mul(slope, axis=0)


def build_inputs(
    predictions,
    data,
    universe,
    pnl_market,
    capital=CAPITAL,
    risk_window=24 * 30,
    score_window=24 * 30,
    adv_window=24 * 30,
    regression_window=24 * 90,
    n_groups=3,
):
    """
    Every input of the optimizer, as numpy arrays of one row per hour of the
    predictions and one column per instrument tradable at least once

    :param predictions: pd.DataFrame of expected next hour returns
    :param data: dict of pd.DataFrame from load_data
    :param universe: pd.DataFrame of booleans, the liquid universe
    :param pnl_market: pd.Series of hourly returns of the market portfolio
    :param capital: float, the capital invested in USD
    :param risk_window: int, hours of the betas and volatilities
    :param score_window: int, hours of the volatility and momentum scores
    :param adv_window: int, hours of the average volume
    :param regression_window: int, hours of the regression of expected returns
    :param n_groups: int, number of size groups (market cap quantiles)
    """

    returns, volume, market_cap = data["returns"], data["volume"], data["market_cap"]

    # Hours of the predictions, instruments tradable at least once
    in_universe = universe.reindex_like(predictions).fillna(False).astype(bool)
    tradable = predictions.notna() & in_universe
    tradable = tradable.loc[tradable.any(axis=1), tradable.any(axis=0)]
    index, columns = tradable.index, tradable.columns
    full_mask = universe.reindex(columns=columns).fillna(False).astype(bool)

    def rows(frame, fill):
        return (frame.reindex(index=index, columns=columns)
                .fillna(fill).to_numpy(dtype=float))

    def rows_median(frame, floor):
        """Rows, a missing value replaced by the median of its hour (universe)"""
        values = frame.where(full_mask).reindex(index=index, columns=columns).to_numpy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # hours without values
            hour_median = np.nanmedian(values, axis=1)
        hour_median = np.nan_to_num(hour_median, nan=np.nanmedian(values))
        values = np.where(np.isnan(values), hour_median[:, None], values)
        return np.maximum(values, floor)

    # Expected returns, raw and scaled by a regression
    mu = predictions.reindex(index=index, columns=columns).where(tradable)
    mu_regression = regression_expected_returns(
        predictions.reindex(columns=columns), returns.reindex(columns=columns),
        full_mask.reindex(predictions.index).fillna(False), regression_window,
    ).reindex(index=index).where(tradable)

    # Market risk model: beta, idiosyncratic and total volatility
    r = returns.reindex(columns=columns)
    beta_market, market_variance = rolling_beta(r, pnl_market, risk_window)
    total_variance = r.rolling(risk_window, risk_window // 5).var()
    idio_variance = total_variance - beta_market ** 2 * market_variance.to_numpy()[:, None]
    idio_variance = idio_variance.clip(lower=0.1 * total_variance)

    # Liquidity: average hourly volume in USD
    hourly_volume = volume.reindex(columns=columns).rolling(
        adv_window, adv_window // 5).mean()

    # Factors: scores, ranked dollar neutral portfolios and betas to them
    scores = compute_factor_scores(r, market_cap.reindex(columns=columns), score_window)
    factor_betas, factor_zscores = [], []
    for name in FACTORS:
        score = scores[name].where(full_mask)
        factor_pnl = compute_pnl(alpha_to_positions(score), r)
        factor_betas.append(rows(rolling_beta(r, factor_pnl, risk_window)[0], 0))
        factor_zscores.append(rows(cross_sectional_zscore(scores[name], full_mask), 0))

    # Size groups: market cap quantiles among the tradable instruments
    size_rank = market_cap.reindex(index=index, columns=columns).where(tradable).rank(axis=1, pct=True)
    groups = np.ceil(size_rank.to_numpy() * n_groups) - 1
    groups = np.where(np.isnan(groups), -1, groups).astype(int)

    return dict(
        index=index,
        columns=columns,
        capital=capital,
        tradable=tradable.to_numpy(),
        expected_returns={
            "predictions": mu.fillna(0).to_numpy(),
            "regression": mu_regression.fillna(0).to_numpy(),
        },
        beta_market=rows(beta_market, 1),
        market_volatility=np.sqrt(market_variance.reindex(index).bfill().ffill().to_numpy()),
        # Floors: 0.01% of hourly volatility, 1 USD of hourly volume
        idio_volatility=rows_median(np.sqrt(idio_variance), 1e-4),
        total_volatility=rows_median(np.sqrt(total_variance), 1e-4),
        hourly_volume=rows_median(hourly_volume, 1.0),
        factor_betas=np.stack(factor_betas, axis=2).astype(np.float32),
        factor_zscores=np.stack(factor_zscores, axis=2).astype(np.float32),
        groups=groups,
        n_groups=n_groups,
    )


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------

def build_problem(n, n_factors, n_groups, config):
    """
    The optimization problem of one hour, with parameters filled at each hour
    (disciplined parametrized programming: compiled once, solved every hour)

    :param n: int, number of instruments
    :param n_factors: int, number of factors
    :param n_groups: int, number of size groups
    :param config: dict, the settings (see DEFAULT_CONFIG)
    :return: cp.Problem, cp.Variable of the positions, dict of cp.Parameter
    """

    w = cp.Variable(n)
    trades = cp.Variable(n)
    params = dict(
        mu=cp.Parameter(n),
        w_prev=cp.Parameter(n),
        cap=cp.Parameter(n, nonneg=True),
    )

    objective = params["mu"] @ w
    constraints = [
        trades == w - params["w_prev"],
        cp.norm1(w) <= config["leverage"],
        cp.abs(cp.sum(w)) <= config["dollar_exposure"],
        cp.abs(w) <= params["cap"],
    ]

    if config["tc_penalty"]:
        objective -= config["tc_penalty"] * config["fee_bips"] / 1e4 * cp.norm1(trades)

    if config["impact_penalty"]:
        params["impact"] = cp.Parameter(n, nonneg=True)
        objective -= config["impact_penalty"] * (
            params["impact"] @ cp.power(cp.abs(trades), 1.5))

    if config["market_exposure"] is not None:
        params["beta_market"] = cp.Parameter(n)
        constraints.append(
            cp.abs(params["beta_market"] @ w) <= config["market_exposure"])

    if config["factor_exposure"] is not None:
        params["factor_betas"] = cp.Parameter((n, n_factors))
        constraints.append(
            cp.abs(params["factor_betas"].T @ w) <= config["factor_exposure"])

    if config["volatility_target"] is not None or config["volatility_penalty"]:
        # w' Omega w = sum (sigma_idio_i w_i)^2 + (sigma_M beta' w)^2
        params["idio_volatility"] = cp.Parameter(n, nonneg=True)
        params["market_beta_volatility"] = cp.Parameter(n)
        risk = cp.hstack([
            cp.multiply(params["idio_volatility"], w),
            cp.reshape(params["market_beta_volatility"] @ w, (1,), order="C"),
        ])
        if config["volatility_target"] is not None:
            constraints.append(
                cp.norm(risk, 2) <= config["volatility_target"] / np.sqrt(HOURS_PER_YEAR))
        if config["volatility_penalty"]:
            objective -= config["volatility_penalty"] * cp.sum_squares(risk)

    if config["max_score_correlation"] is not None:
        params["factor_zscores"] = cp.Parameter((n, n_factors))
        constraints.append(
            cp.abs(params["factor_zscores"].T @ w)
            <= config["max_score_correlation"] * config["leverage"])

    if config["group_exposure"] is not None:
        params["groups"] = cp.Parameter((n, n_groups), nonneg=True)
        constraints.append(cp.abs(params["groups"].T @ w) <= config["group_exposure"])

    if config["max_trade"] is not None:
        params["max_trade"] = cp.Parameter(n, nonneg=True)
        constraints.append(cp.abs(trades) <= params["max_trade"])

    if config["max_turnover"] is not None:
        params["max_turnover"] = cp.Parameter(nonneg=True)
        constraints.append(cp.norm1(trades) <= params["max_turnover"])

    problem = cp.Problem(cp.Maximize(objective), constraints)
    assert problem.is_dpp(), "the problem must be DPP to be compiled once"

    return problem, w, params


def instrument_caps(inputs, t, config):
    """Largest |w_i| allowed at hour t by the per-instrument constraints"""

    cap = np.full(len(inputs["columns"]), float(config["leverage"]))
    if config["max_weight"] is not None:
        cap = np.minimum(cap, config["max_weight"])
    if config["max_weight_volatility"] is not None:
        annual_volatility = inputs["total_volatility"][t] * np.sqrt(HOURS_PER_YEAR)
        cap = np.minimum(cap, config["max_weight_volatility"] / annual_volatility)
    if config["max_adv"] is not None:
        adv = inputs["hourly_volume"][t] * 24
        cap = np.minimum(cap, config["max_adv"] * adv / inputs["capital"])

    cap = np.where(inputs["tradable"][t], cap, 0)

    return np.nan_to_num(cap, nan=0.0)


def set_parameters(params, inputs, t, config, mu, w_prev):
    """Fill the parameters of the problem with the inputs of hour t"""

    params["mu"].value = mu[t]
    params["w_prev"].value = w_prev
    params["cap"].value = instrument_caps(inputs, t, config)

    if "impact" in params:
        params["impact"].value = config["impact_bips"] / 1e4 * np.sqrt(
            100 * inputs["capital"] / inputs["hourly_volume"][t])
    if "beta_market" in params:
        params["beta_market"].value = inputs["beta_market"][t]
    if "factor_betas" in params:
        params["factor_betas"].value = inputs["factor_betas"][t].astype(float)
    if "idio_volatility" in params:
        params["idio_volatility"].value = inputs["idio_volatility"][t]
        params["market_beta_volatility"].value = (
            inputs["market_volatility"][t] * inputs["beta_market"][t])
    if "factor_zscores" in params:
        params["factor_zscores"].value = inputs["factor_zscores"][t].astype(float)
    if "groups" in params:
        params["groups"].value = (
            inputs["groups"][t][:, None] == np.arange(inputs["n_groups"])).astype(float)
    if "max_trade" in params:
        params["max_trade"].value = np.full(len(w_prev), float(config["max_trade"]))
    if "max_turnover" in params:
        params["max_turnover"].value = float(config["max_turnover"])


def relax_trade_constraints(params, config):
    """
    Trade constraints can make the problem infeasible, for example when an
    instrument leaves the universe with a position larger than the max trade
    (p. 24): they are lifted for that hour
    """

    largest_trade = 2.0 * config["leverage"]
    if "max_trade" in params:
        params["max_trade"].value = np.full(params["max_trade"].shape, largest_trade)
    if "max_turnover" in params:
        params["max_turnover"].value = 2 * largest_trade


def solve(problem, solver):
    """Solve, and say whether the solution can be used"""

    try:
        problem.solve(solver=solver)
    except cp.SolverError:
        return False

    return problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)


def optimize_positions(inputs, config, solver=cp.CLARABEL, name=None):
    """
    Positions of every hour, solving the problem hour after hour from flat

    :param inputs: dict from build_inputs
    :param config: dict, settings that differ from DEFAULT_CONFIG
    :param solver: str, the cvxpy solver
    :param name: str, label of the configuration for the report
    :return: pd.DataFrame of positions (NaN outside the tradable instruments),
             and dict reporting the hours relaxed or failed and the run time
    """

    config = {**DEFAULT_CONFIG, **config}
    unknown = set(config) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"Unknown settings: {sorted(unknown)}")

    mu = inputs["expected_returns"][config["expected_returns"]]
    n_hours, n = mu.shape
    problem, w, params = build_problem(
        n, len(FACTORS), inputs["n_groups"], config)

    weights = np.zeros((n_hours, n))
    w_prev = np.zeros(n)
    relaxed, failed = 0, 0
    start = time.time()

    for t in range(n_hours):
        set_parameters(params, inputs, t, config, mu, w_prev)
        solved = solve(problem, solver)

        if not solved and ("max_trade" in params or "max_turnover" in params):
            relax_trade_constraints(params, config)
            solved = solve(problem, solver)
            relaxed += solved

        if solved:
            w_t = np.asarray(w.value, dtype=float)
        else:
            # Hold what can be held: the previous positions within the caps
            failed += 1
            cap = params["cap"].value
            w_t = np.clip(w_prev, -cap, cap)

        w_t[np.abs(w_t) < 1e-7] = 0
        weights[t] = w_t
        w_prev = w_t

    positions = pd.DataFrame(weights, index=inputs["index"], columns=inputs["columns"])
    positions = positions.where((positions != 0) | inputs["tradable"])

    report = dict(
        configuration=name,
        hours=n_hours,
        relaxed_hours=relaxed,
        failed_hours=failed,
        minutes=round((time.time() - start) / 60, 1),
    )

    return positions, report


def optimize_configurations(inputs, configurations, solver=cp.CLARABEL, n_jobs=1):
    """
    Positions of several configurations, in parallel when n_jobs > 1

    :param inputs: dict from build_inputs
    :param configurations: dict of name -> settings
    :param solver: str, the cvxpy solver
    :param n_jobs: int, configurations solved at the same time
    :return: dict of name -> pd.DataFrame of positions, pd.DataFrame report
    """

    if n_jobs == 1:
        results = [
            optimize_positions(inputs, config, solver, name)
            for name, config in configurations.items()
        ]
    else:
        from joblib import Parallel, delayed

        results = Parallel(n_jobs=n_jobs, verbose=10)(
            delayed(optimize_positions)(inputs, config, solver, name)
            for name, config in configurations.items()
        )

    positions = {name: result[0] for name, result in zip(configurations, results)}
    report = pd.DataFrame([result[1] for result in results]).set_index("configuration")

    return positions, report


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_positions(
    positions_by_name,
    returns,
    volume,
    pnl_market,
    periods,
    capital=CAPITAL,
    fee_bips=2.0,
    impact_bips=0.0,
    lags=(0, 1),
    rfr_hourly=RFR_HOURLY,
):
    """
    Net sharpe per period and lag, and the characteristics of each portfolio

    :param positions_by_name: dict of name -> pd.DataFrame of positions
    :param returns: pd.DataFrame of hourly returns
    :param volume: pd.DataFrame of hourly volumes in USD
    :param pnl_market: pd.Series of hourly returns of the market portfolio
    :param periods: dict of period name -> (first date, last date)
    :param capital: float, the capital invested in USD
    :param fee_bips: float, broker fee in bips of the traded amount
    :param impact_bips: float, market impact in bips for 1% of the hourly volume
    :param lags: iterable of int, hours to reach the positions
    :param rfr_hourly: float, the hourly risk free rate
    :return: pd.DataFrame of sharpes, pd.DataFrame of characteristics
    """

    sharpes, characteristics = {}, {}

    for name, positions in positions_by_name.items():
        positions = positions.reindex(columns=returns.columns)
        index = positions.index

        def net_pnl(lag):
            return compute_pnl_net_of_costs(
                positions.reindex(returns.index), returns, volume, capital,
                fee_bips, impact_bips, lag,
            ).reindex(index)

        sharpes[name] = pd.concat({
            f"lag {lag}": compute_period_sharpes(net_pnl(lag), periods, rfr_hourly)
            for lag in lags
        })

        pnl = net_pnl(lags[-1])
        held = positions.fillna(0)
        characteristics[name] = {
            "annual return": pnl.mean() * HOURS_PER_YEAR,
            "annual volatility": pnl.std() * np.sqrt(HOURS_PER_YEAR),
            "market correlation": pnl.corr(pnl_market.reindex(index)),
            "annual turnover": held.diff().abs().sum(axis=1).mean() * HOURS_PER_YEAR,
            "leverage": held.abs().sum(axis=1).mean(),
            "instruments held": (held != 0).sum(axis=1).mean(),
            "largest weight": held.abs().max(axis=1).mean(),
        }

    sharpes = pd.DataFrame(sharpes).T
    sharpes.columns = [f"{period}, {lag}" for lag, period in sharpes.columns]

    return sharpes, pd.DataFrame(characteristics).T
