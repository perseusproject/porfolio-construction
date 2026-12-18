# Alpha combination: supply dilution and Amihud illiquidity

Two crypto alphas built from hourly market data, combined with equal weights in
one dollar neutral portfolio.

| File | Content |
| --- | --- |
| `alpha_supply_dilution.py` | Supply dilution alpha: short the coins whose implied circulating supply (market cap over the previous close, 7 days rolling median lagged by 24 hours, DOGE left out) grows fastest |
| `alpha_amihud.py` | Amihud illiquidity alpha: long the coins with the largest price impact per USD traded, raw or orthogonal to size |
| `alpha_combination.ipynb` | Builds both alphas, checks their positions, combines them, and gives the full analytics of each alpha and of the portfolio, net of costs |
| `signal_analytics.py` | Shared toolkit the three files rely on: data loading, liquid universe, costs, parameter choice, combination and analytics |

Each alpha file has `build_positions(data, universe)`, which returns the matrix
that enters the combination: ranked, dollar neutral positions with a leverage
of 1 on the liquid universe (average daily volume above 1M USD). Parameters not
given are chosen over 2024 only, on the sharpe net of 1 bip of costs; 2025 and
2026-H1 judge them.

## Running it

On the course platform, open `alpha_combination.ipynb` and run every cell. The
hourly data is read from `/home/users/.shared/pub/data/risk-taking-in-financial-markets/`
(`DATA_PATH` in `signal_analytics.py`).

The files come from the course repository `risk-taking`: the notebooks their
comments mention (`supply_dilution_signal.ipynb`, `final_alpha_combination.ipynb`)
are there.
