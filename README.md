# Risk Taking in Financial Markets

Your own repository for this course:
<https://git.maqi.ai.msct.fr/risk-taking-in-financial-markets/thibaud.montagne>

Each lab arrives here as a commit `deploy <lab>`, in its own folder. Work in
it and commit as you go: a deployment never overwrites a file you changed.

To get it, in a JupyterLab terminal:

```bash
git clone https://git.maqi.ai.msct.fr/risk-taking-in-financial-markets/thibaud.montagne.git ~/risk-taking-in-financial-markets
cd ~/risk-taking-in-financial-markets && git pull      # later, for what is new
```

## Program

## Signals

| File | Content |
| --- | --- |
| `signal_analytics.py` | Shared toolkit: style, data loading, portfolio construction and the full analytics used by every signal |
| `Risk_Taking_in_Financial_Markets_L1.ipynb` | Lecture 1: reversal, momentum, low beta, size, delta size |
| `Risk_Taking_in_Financial_Markets_L1_corrected.ipynb` | Lecture 1 correction (reference, untouched) |
| `supply_dilution_signal.ipynb` | Supply dilution (implied circulating supply growth) |
| `google_trends_signal.ipynb` | Google Trends attention × short-term momentum |
| `fundamental_signals.ipynb` | NVT (market cap over 30-day dollar volume), size, Amihud illiquidity, abnormal volume: full analytics of each on the liquid universe (ADV above 1M USD), sharpe per period and lag on the liquid and full universes, correlations, window sensitivity |
| `combined_alphas_regression.ipynb` | Google Trends, supply dilution, technical indicators, pair trading (`gauthier.py`) and the L1 alphas combined as in the L2 correction: alphas kept on 2024, walk-forward regression refitted monthly on 365 days (`model`: regular, ridge, lasso or elastic net), penalty calibrated on 2025, assessed on 2026-H1; `execution_lag`: 0 or 1 |
| `combined_alphas_elastic_net.ipynb` | Every alpha of the repo combined as in the L2 correction: alphas kept on 2024 (positive sharpe), ranked features, elastic net refitted monthly on 365 days (walk-forward), penalization and l1 ratio chosen on 2025, assessed on 2026-H1, without fees and with 2 bips of broker fees |
| `signals_neutral_vs_directional.ipynb` | Every signal of the combination traded dollar neutral and directional: sharpe and market correlation at lag 0 and 1, return, volatility, net exposure per period, p&l correlations |
| `final_alpha_combination.ipynb` | Final strategy: data loading and preparation (liquid universe), every alpha of the team and of the corrections plus lead-lag, max return and volume reversal, each with its parameter chosen on 2024 only, walk-forward regression of the future returns on the alphas (target horizon, penalty and smoothing calibrated on 2025 net of costs), smoothed positions, analytics of the strategy and of the portfolio net of 1 bip of costs (2026-H1): exposures, cost sensitivity, legs, risk, attribution. No look-ahead: see its NO LOOK-AHEAD section |
| `query_google_trends.ipynb` | Downloads `google_trends.csv` (SerpApi key needed) |

Every signal is assessed with `analyze_alpha(..., display_full_analytics=True)`:
cumulative returns per execution lag, statistics per period (return, sharpe,
volatility, market correlation, p-value, max drawdown, win rate), monthly heat
map, rolling sharpe, leverage, turnover, rolling volatility, rolling beta and
correlation, drawdowns, positions distribution, dominant instrument per month.
A new signal goes in its own notebook starting with `from signal_analytics import *`.

## Working on the platform

- **Servers**: open yours from the portal, <https://maqi.ai.msct.fr>, then **Start my
  server**. Your data key exists only while your server runs.
- **Kernel**: Viterbi 26, the same locked environment on every server.
- **Data**: `import maqi_data as maqi`; `maqi.datasets()` lists what you may
  read, and each dataset's page in the documentation shows how to load it.
