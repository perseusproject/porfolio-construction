# John Street: an hourly crypto long/short strategy

Final project of Risk Taking in Financial Markets. Twelve cross-sectional alphas
on hourly crypto data are combined by a walk-forward Elastic Net into a forecast
of each coin's next-hour return. An hourly optimizer, with the techniques of the
third lecture, turns the forecasts into dollar-neutral positions with a leverage
of 1 on the liquid universe (average daily volume above 1M USD).

## Run the final strategy

`runnable_notebook.ipynb` runs the whole strategy on the course data, from
1 January 2024 to 30 June 2026, and ends with its P&L net of transaction costs.
It must run on the course platform: the data is read from
`/home/users/.shared/pub/data/risk-taking-in-financial-markets/` (`DATA_PATH` in
`signal_analytics.py`), so there is nothing to download.

1. **Clone the repository.** In JupyterLab, open a terminal (File › New ›
   Terminal) and run:

   ```bash
   git clone https://git.maqi.ai.msct.fr/thibaud.montagne/john-street-final.git
   ```

   Git asks for your login on git.maqi.ai.msct.fr.
2. **Open the notebook.** In the file browser, open
   `john-street-final/runnable_notebook.ipynb` and choose the Python 3 kernel if
   asked. Leave the notebook in that folder: it reads `alpha/`, `alt_data/`,
   `signal_analytics.py` and `portfolio_optimizer.py` from there.
3. **Run everything.** Use Kernel › Restart Kernel and Run All Cells.
   - If the first cell fails with `No module named 'cvxpy'`, run
     `%pip install cvxpy` in a new cell, restart the kernel and run all cells
     again.
   - Allow about 30 to 45 minutes. The optimizer (section 7) takes most of it:
     it solves one problem per hour.
   - cvxpy may print "Solution may be inaccurate" warnings. They are expected.
4. **Read the results.**
   - Section 8 gives the final P&L net of a 2 bps broker fee, with positions
     reached one hour late (lag 1): a table in USD and the cumulative P&L chart.
   - Section 9 gives the analytics of the course on the final strategy.

## How the strategy is built

Each choice is made before the period that judges it:

| Period | Use |
| --- | --- |
| 2024 (design) | Each alpha keeps the parameters with the best net Sharpe of its grid (1 bip of costs) |
| 2025 (training) | The models are fitted walk-forward, with the first forecasts in April; the portfolio construction settings are chosen |
| 2026-H1 (validation) | Walk-forward forecasts only, to check the choices |

1. **Alphas.** Each module in `alpha/` has `build_positions(data, universe, ...)`,
   which compares its candidate parameters on 2024 and returns ranked,
   dollar-neutral positions with a leverage of 1, with the parameters it kept.
   Amihud can instead be directional (positions proportional to the alpha),
   chosen with its other parameters.
2. **Features.** Each alpha is ranked across coins, centered and standardized
   every hour.
3. **Combination.** An Elastic Net, refitted at each month end on up to the last
   365 days, forecasts every hour of the next month. The label is shifted after
   each training fold is cut, so no forecast month enters its own fit.
4. **Portfolio construction.** At each hour, the optimizer maximizes the
   expected return of the positions minus the broker fee on the trades. The
   final configuration ("All techniques") keeps the fee penalty and every
   constraint of the lecture together:
   - market and factor betas neutral;
   - a 10% volatility target;
   - per-coin limits in dollars, volatility and % of ADV;
   - low correlation with the factor scores;
   - dollar neutrality within each size tercile;
   - trade and turnover limits.

   It leaves out the market impact and volatility penalties and the regression
   scaling of the forecasts.
5. **Evaluation.** The P&L is net of a 2 bps broker fee, without market impact,
   at lag 1, as in the grading.

## The alphas

| Alpha | What it bets on | Origin |
| --- | --- | --- |
| Supply dilution | Short coins whose circulating supply grows fastest | Ours |
| Amihud illiquidity | Long coins with the most price impact per $ traded | Ours |
| Volume residual reversal | Reverse market-residual moves made on low volume | Ours |
| Cointegration | Reverse the spread of each coin's cointegrated pair | Ours |
| Network adoption | Long coins whose active addresses grow fastest (Coin Metrics data) | Ours |
| Reversal | Reverse the returns of the last hours | Course |
| Momentum | Follow 1–90 day returns, skipping the latest hours | Course |
| Low volatility | Long the least volatile coins | Course |
| Low beta | Long the coins least exposed to the market | Course |
| Delta size | Reverse the growth of market capitalisation | Course |
| Pair trading | Reverse the gap with each coin's most correlated peer | Course |
| Lead-lag | Use the leader's last hour (BTC, ETH or the market) | Course |

## Files

| File | Content |
| --- | --- |
| `runnable_notebook.ipynb` | The final strategy end to end: alphas, features, Elastic Net, optimizer, P&L net of costs and analytics. Start here. |
| `alpha_combination_EN_RF.ipynb` | Research: builds the twelve alphas and compares a walk-forward Elastic Net with a Random Forest. Its last cell saves the forecasts in `outputs/` for the next notebook. |
| `portfolio_construction.ipynb` | Research: tries each technique of the third lecture on the Elastic Net forecasts, alone and together (21 configurations), and explains the choice of "All techniques". |
| `alpha_combination.ipynb` | First version: supply dilution and Amihud illiquidity combined with equal weights. |
| `portfolio_optimizer.py` | The hourly optimizer (cvxpy): its inputs, the problem, the hour-by-hour run and the evaluation. Its docstring gives the lecture page of each technique. |
| `signal_analytics.py` | Shared toolkit: data loading, liquid universe, costs, parameter choice and the analytics of the course. |
| `alpha/` | One module per alpha. |
| `alt_data/active_addresses.csv` | Daily active addresses per chain (Coin Metrics), used by the network adoption alpha. |

`outputs/` holds the forecasts saved by the research notebooks; it is not
versioned.
