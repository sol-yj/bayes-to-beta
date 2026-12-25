# Bayes to Beta

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-brightgreen.svg)](LICENSE)

**Polling bias, election odds, and sector ETF returns**

[简体中文](README.zh-CN.md) · [Replication](#replication) · [Methods](METHODS.md) · [Notebook](code/figures.ipynb) · [Data sources](#data-sources) · [References](#references) · [License](#license)

How much do election forecasts improve when pollsters ask voters how they think their neighbors will vote?

In simulated elections, **sample size matters more than question wording**. Once the analyst corrects for response bias, 120 additional conventional responses reduce expected Brier loss by 0.031932. An equally large survey about neighbors improves on that result by just 0.000038, even when the responses are unbiased.

A separate study of the 2024 U.S. election finds that rising odds of a Trump victory were associated with **higher excess returns for regional banks and lower excess returns for global clean energy**. Both studies use log-odds, and the ETF regressions rely exclusively on observed market data.

![Sector ETF excess returns per 0.10 increase in Trump victory log-odds, with 95% confidence intervals](figures/exposure.png)

*Note:* This repository provides the code implementation for my earlier working paper, *From Gambling to Investing: Valuation of Betting Strategies in Portfolio Management* (2025), refining and extending its numerical simulations and empirical analysis. See [METHODS.md](METHODS.md) for the derivations, assumptions, and diagnostic details.

## Election odds and sector returns

For each ETF, I regress daily excess returns on the change in the log-odds of a Trump victory implied by Polymarket’s *Yes* price. The model includes an intercept and the Fama–French market, size, and value factors.

The sample spans 108 U.S. trading days from June 4 through November 5, 2024. Estimates are in basis points (bp) of same-day excess return per **0.10 increase in log-odds**. Starting at 50%, that move raises the implied probability to about 52.5%.

| Sector ETF | Estimate (bp) | 95% HAC interval (bp) | Holm-adjusted *p* | ΔR² (pp) |
|---|---:|---:|---:|---:|
| KRE · Regional banks | +17.8 | [6.9, 28.6] | 0.0049 | 0.76 |
| XLF · Financials | −1.2 | [−14.1, 11.6] | 0.8493 | 0.01 |
| XLE · Energy | −11.7 | [−38.2, 14.9] | 0.7703 | 0.70 |
| ICLN · Global clean energy | −55.8 | [−85.1, −26.4] | 0.0011 | 11.91 |

Adding the log-odds change to the three-factor model raised in-sample R² by 11.91 percentage points for ICLN and less than one point for each of the other funds.

- **Quote timing.** At the NYSE close, the latest eligible quote in the hourly archive was almost an hour old (3,595–3,599 seconds). Moving the cutoff two hours earlier reduced KRE’s estimate to +11.5 bp (Holm-adjusted *p* = 0.124).
- **Influence of July 15.** The sampled *Yes* price rose from 59.5% on July 12 to 70.5% on July 15, the first trading day after the [July 13 rally shooting in Butler, Pennsylvania](https://www.fbi.gov/news/press-releases/fbi-statement-on-incident-in-butler-pennsylvania). [Omitting this high-leverage session](results/leave_one_out.csv) moved ICLN’s estimate from −55.8 to −39.3 bp.

These contemporaneous associations cover one election window. Shared news, differences in trading hours, and feedback between markets limit causal interpretation. The regressions cannot establish a risk premium or out-of-sample predictability.

<details>
<summary>Regression specifications and inference</summary>

For a matched *Yes* price $p_t$, the baseline regressor is $\Delta\theta_t = \operatorname{logit}(p_t) - \operatorname{logit}(p_{t-1})$, where $t-1$ denotes the previous trading session.

The [96 estimates](results/exposure.csv) span four ETFs, two measures of belief changes (log-odds and probability), three cutoffs, and four lag lengths. Filter on `shock == "shock_0"` and `hac_lag == 5` for the primary results.

Pointwise confidence intervals use Newey–West HAC standard errors with a finite-sample correction and a *t* distribution with 103 degrees of freedom. Holm adjustment covers the four *p*-values within each specification. [Circular block bootstrap intervals](results/bootstrap.csv) provide a separate check.

</details>

## Replication

Run these commands from the repository root. After installing the [pinned dependencies](pyproject.toml), you can reproduce the study on a CPU.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install ".[figures,data,test]"

python run.py
python run.py --compare
python code/test.py
```

[run.py](run.py) builds `runs/sources/derived.csv` on the first run (reusing it offline thereafter), then runs the calculations and [plotting notebook](code/figures.ipynb) before publishing to `runs/latest/`. Failed numerical checks preserve prior results. `--compare` checks eight CSV files against the [reference tables](results/) and lists any missing or differing files.

<details>
<summary>Environment options and output paths</summary>

- In Windows PowerShell, use `py -3.12 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`.
- On Debian or Ubuntu without `ensurepip`, create the environment with `python3.12 -m venv --without-pip .venv` and install with `python3.12 -m pip --python .venv/bin/python install ".[figures,data,test]"`.
- To run pytest directly without writing bytecode, use `python -B -m pytest -q -W error`.
- For a separate run, use `python run.py --out runs/variant` and `python run.py --compare --out runs/variant`. Choose a directory under `runs/` or outside the repository. Comparison tolerances are `1e-10` absolute and `1e-8` relative.

| Location | Contents |
|---|---|
| `runs/latest/results/` | Eight tables and `run.json` with input hashes and package versions |
| `runs/latest/figures/` and `runs/latest/notebooks/` | Four PNGs and the executed notebook |
| `runs/latest/diagnostics/` | Price drift, forecast scores, disclosure delays, drawdowns, and ETF spread regressions |
| `runs/preview/figures/` | Charts generated interactively from the reference tables |
| `runs/sources/` and `runs/cache/` | Rebuilt data and local tool caches |

</details>

## Simulation studies

### Pricing a binary claim

Under zero net discounting, a claim with binary payoff $Y$ has price $P_t = \mathbb{E}^{\mathbb{Q}}[Y \mid \mathcal{F}_t]$. Gaussian signals update log-odds by their log-likelihood ratios. The log-odds have state-dependent drift, while the price is a bounded martingale. It stays strictly between zero and one until the outcome is revealed, then settles at zero or one.

The simulation follows 100,000 paths per prior (20%, 50%, and 80%). Across 20 signals and settlement, the largest absolute gap between the [mean price](results/pricing.csv) and its prior was 0.233 percentage points.

![Simulated prices through settlement and deviations of mean prices from the three priors](figures/pricing.png)

### What does a neighbor poll add?

Each forecast estimates the probability that a candidate wins a simple majority in one state. All four use the same 120 responses from a conventional poll, which systematically understates support. The comparison assumes equal cost per response and an unbiased neighbor poll.

| Forecast | Information used | Expected Brier loss |
|---|---|---:|
| A · Public | Takes the conventional poll at face value | 0.187588 |
| B · Corrected | Adjusts for known response bias | 0.179443 |
| C · Extra conventional | Adds 120 conventional responses to B and corrects for the same bias | 0.147511 |
| D · Neighbor | Adds 120 responses about neighbors to B | 0.147473 |

Brier loss measures the squared error of a probability forecast. Lower is better. At equal cost, numerical integration gives a loss difference of −0.000038 (D − C). The [paired Monte Carlo estimate](results/scores.csv) is −0.000285 (standard error 0.000297).

The [disclosure experiment](results/trace.csv) imposes delays of zero, two, or five steps. In the example below, the analyst sees the poll at step 7 and the public receives it at step 12.

![Delayed disclosure of the private poll and expected Brier losses for all four forecasts](figures/beliefs.png)

### Position sizing and drawdowns

A trader assigns probability $q$ to *Yes* using forecast D. The baseline purchase price $c$ equals forecast A plus 1.5 cents per dollar of payout, capped at par. Full Kelly invests $(q-c)/(1-c)$ of wealth when $q>c$ and zero otherwise.

Across 4,000 paired paths of 100 independent elections each, switching from full to half Kelly reduced **median maximum drawdown from 85.1% to 50.1%**. The 95th percentile fell from 98.4% to 73.6%.

The baseline assumes repeated mispricing and unlimited liquidity. If the quote absorbs 80% of the forecast gap before execution, median terminal wealth under full Kelly falls from 2,385× to 1.42× initial wealth. The [ten scenarios](results/risk.csv) include a reversed signal and a case with no trading advantage.

![Terminal wealth and maximum drawdown distributions under full and half Kelly sizing](figures/kelly.png)

## Data sources

- **Election odds.** The [Polymarket *Yes* contract](https://polymarket.com/event/presidential-election-winner-2024) pays out if Trump wins the presidency ([market 253591](https://gamma-api.polymarket.com/events?slug=presidential-election-winner-2024)). Sebastian Stöckl’s [eventclock dataset](https://www.sebastianstoeckl.com/eventclock/reference/polymarket2024.html) provides 3,791 hourly UTC observations. The [archived series](https://github.com/sstoeckl/eventclock/blob/a71bec058b0dcf3fce4e383290e0c540d3324c71/data/polymarket2024.rda) contains [sampled prices](https://github.com/sstoeckl/eventclock/blob/master/data-raw/01-fetch-polymarket.R), which may differ from execution prices.
- **Risk factors.** The [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/f-f_factors.html) supplies the [daily factors and risk-free rate](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip). The reference tables use the October 2026 CRSP vintage.
- **ETF returns.** Yahoo Finance supplies split-adjusted closing prices and cash dividends for [KRE](https://finance.yahoo.com/quote/KRE/history/), [XLF](https://finance.yahoo.com/quote/XLF/history/), [XLE](https://finance.yahoo.com/quote/XLE/history/), and [ICLN](https://finance.yahoo.com/quote/ICLN/history/).

### Aligning prices across markets

The code takes the latest quote at or before each cutoff (0, 60, or 120 minutes before the NYSE close). It rejects missing quotes and those more than 65 minutes old at the cutoff. The NYSE calendar accounts for the July 3 early close and the end of daylight saving time in November.

Matching before differencing assigns weekend price changes to the next trading day. The 109 matched levels from June 3 through November 5 yield 108 daily changes. Baseline prices ranged from 44.2% to 70.5% without clipping.

<details>
<summary>Data dictionary and source checks</summary>

The panel (`runs/sources/derived.csv`) has 108 rows and 17 columns. The suffix `m` denotes minutes before the close (`0`, `60`, or `120`).

| Column | Definition |
|---|---|
| `date` | New York trading date |
| `Mkt-RF`, `SMB`, `HML` | Daily factors in decimals, centered over the 108 sessions |
| `KRE`, `XLF`, `XLE`, `ICLN` | Dividend-adjusted ETF returns minus the daily risk-free rate, in decimals |
| `shock_{m}` | Change in natural log-odds between sessions at cutoff `m` |
| `dp_{m}` | Change in implied probability at the same cutoff, in decimals |
| `age_s_{m}` | Seconds from the matched quote to the actual NYSE close |

Centering the factors shifts the [regression intercept](METHODS.md#4-cross-market-exposure) and preserves the event slope, its HAC interval, and incremental R². The [manifest](data/sources.json) records SHA-256 hashes of the event archive, daily factors and risk-free rate, ETF closes, dividends, and derived panel. The repository excludes raw data and the panel.
</details>

### Rebuilding the panel

```bash
python run.py --fetch
python run.py --panel runs/sources/derived.csv --out runs/rebuilt
python run.py --compare --out runs/rebuilt
```

`--fetch` reuses files in `runs/sources/raw/` and downloads missing inputs. For a fresh download, use `python run.py --fetch --out runs/sources-new` with an unused directory. Historical data revisions may shift the three empirical tables slightly relative to [results/](results/), while the five simulation tables depend only on fixed seeds.

## Code and methods

| File | Role |
|---|---|
| [`run.py`](run.py) | Experiment runner, table comparison, and panel reconstruction |
| [`code/belief_shocks.py`](code/belief_shocks.py) | Bayesian updating, Gauss–Legendre quadrature, Kelly sizing, quote alignment, and factor regressions |
| [`code/experiments.py`](code/experiments.py) | Simulations, independent checks of Brier loss and HAC intervals, block bootstraps, and influence diagnostics |
| [`code/figures.ipynb`](code/figures.ipynb) | Plotting code and embedded copies of the [four reference figures](figures/) |
| [`code/test.py`](code/test.py) | Tests of mathematical identities, timing, units, figure consistency, and output preservation |
| [`config.json`](config.json) | Random seeds, sample sizes, stress scenarios, HAC lags, and bootstrap block lengths |

## References

- Chen, Y., & Pennock, D. M. (2007). A utility framework for bounded-loss market makers. *Proceedings of the 23rd Conference on Uncertainty in Artificial Intelligence*, 49–56.
- Fama, E. F., & French, K. R. (1993). Common risk factors in the returns on stocks and bonds. *Journal of Financial Economics, 33*(1), 3–56.
- Groves, R. M., Fowler, F. J., Couper, M. P., Lepkowski, J. M., Singer, E., & Tourangeau, R. (2009). *Survey Methodology* (2nd ed.). Wiley.
- Harrison, J. M., & Kreps, D. M. (1979). Martingales and arbitrage in multiperiod securities markets. *Journal of Economic Theory, 20*(3), 381–408.
- MacLean, L. C., Thorp, E. O., & Ziemba, W. T. (2010). Long-term capital growth: The good and bad properties of the Kelly and fractional Kelly capital growth criteria. *Quantitative Finance, 10*(7), 681–687.
- Tourangeau, R., & Yan, T. (2007). Sensitive questions in surveys. *Psychological Bulletin, 133*(5), 859–883.

## License

All original materials in **Bayes to Beta**, including source code, notebooks, documentation, figures, and results tables, are licensed under the [MIT License](LICENSE).

The locally built panel (`runs/sources/derived.csv`) uses Polymarket prices from [`eventclock`](https://www.sebastianstoeckl.com/eventclock/reference/polymarket2024.html), factors from the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), and ETF prices from [Yahoo Finance](https://help.yahoo.com/kb/SLN2352.html). Third-party data are not redistributed with this repository and remain subject to their providers’ terms.

This project is intended for research and education. Nothing in it constitutes investment advice.
