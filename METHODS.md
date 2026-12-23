# Bayes to Beta · Research design and results

[English overview](README.md) · [简体中文](README.zh-CN.md) · [Executed notebook](code/figures.ipynb) · [Reference tables](results/)

The pricing model studies how information changes the value of a binary claim. The survey and risk simulations study a separate majority-vote event. The ETF regressions use observed market data only. Diagnostic paths below are relative to `runs/latest/diagnostics/`.

## 1. A fair binary claim

### Gaussian signals and posterior prices

Assume zero net discounting. Under a chosen pricing measure $\mathbb Q$, the terminal payoff $Y$ equals one with probability $p_0\in(0,1)$ and zero otherwise. Conditional on $Y$, the signals are independent and satisfy

$$
X_k=(Y-\tfrac12)a_k+\sqrt{a_k}Z_k,\qquad
a_k=\int_{t_{k-1}}^{t_k}\sigma_\theta^2(u)\,du.
$$

The information schedule is deterministic. The $Z_k$ are independent standard normal variables, independent of $Y$. For $a_k>0$, the two conditional normal densities have means $a_k/2$ and $-a_k/2$ and common variance $a_k$. Their log-likelihood ratio at $x$ is

$$
\log\frac{f_k(x\mid Y=1)}{f_k(x\mid Y=0)}
=\frac{(x+a_k/2)^2-(x-a_k/2)^2}{2a_k}=x.
$$

When $a_k=0$, the signal is identically zero and leaves beliefs unchanged. The simulator draws $Y$ at the outset. Before settlement the observer sees only the signals, so $\mathcal F_k=\sigma(X_1,\ldots,X_k)$. Bayes’ rule gives

$$
\theta_k=\operatorname{logit}(p_0)+\sum_{j=1}^k X_j,\qquad
P_k=\operatorname{expit}(\theta_k)=\mathbb E^{\mathbb Q}[Y\mid\mathcal F_k].
$$

By iterated expectations, $\mathbb E^{\mathbb Q}[P_{k+1}\mid\mathcal F_k]=P_k$. The price is a bounded martingale even though the next log-odds increment has conditional mean $(P_k-\tfrac12)a_{k+1}$.

### Continuous time and settlement

One continuous-time observation model consistent with these signals is
$dH_t=(Y-\tfrac12)\sigma_\theta(t)\,dt+dB_t$, where $B$ is a Brownian motion independent of $Y$. Integrating $\sigma_\theta(t)\,dH_t$ over each signal interval yields $X_k$. Let $P_t=\mathbb E^{\mathbb Q}[Y\mid\mathcal F_t^H]$ and $\theta_t=\operatorname{logit}(P_t)$ before settlement. In the observation filtration $\mathcal F_t^H$, the innovation Brownian motion satisfies $d\widetilde B_t=dH_t-(P_t-\tfrac12)\sigma_\theta(t)\,dt$. The resulting dynamics are

$$
d\theta_t=(P_t-\tfrac12)\sigma_\theta^2(t)\,dt+\sigma_\theta(t)\,d\widetilde B_t,
\qquad
dP_t=P_t(1-P_t)\sigma_\theta(t)\,d\widetilde B_t.
$$

Itô’s second-order term cancels the contribution of the log-odds drift to the price drift. With finite cumulative information, the price stays strictly between zero and one before disclosure. At settlement the observer learns $Y$, so $P_T=Y$.

### Numerical checks

[`prices()`](code/belief_shocks.py) uses exact discrete likelihood updates. The [tests](code/test.py) check the density ratio, equal beliefs given equal signals, zero-information updates, and the one-step martingale identity by Gauss–Hermite quadrature.

The simulation uses 100,000 paths per prior (0.2, 0.5, and 0.8), 20 signals with $a_k=0.05$, and a separate settlement step. [pricing.csv](results/pricing.csv) records 16 paths for the 0.5 prior and the mean and Monte Carlo standard error for each prior. At steps 10 and 20, `pricing/conditional.csv` reports the mean next price change in fixed bins of width 0.1 with at least 100 paths. The code flags deviations exceeding five Monte Carlo standard errors.

## 2. Polling bias and majority forecasts

The survey simulation draws two-party support $s\sim\mathrm{Beta}(80,80)$ and sets $I=\mathbf{1}\lbrace s>0.5\rbrace$. The target is a simple majority in one state. The model abstracts from turnout shifts, shared polling errors, cross-state dependence, and the Electoral College.

### Forecast construction

With $x$ favorable responses out of $n$ unbiased draws, the posterior is $\mathrm{Beta}(a,b)$ with $a=80+x$ and $b=80+n-x$. Its mean $a/(a+b)$ estimates support. Its upper-tail probability at 0.5 estimates the chance of a majority.

Let $u=\operatorname{logit}(s)$ and let $b_j$ denote a fixed reporting offset for batch $j$. Conditional on $s$, the batches are independent. The sampling model is

$$
x_j\mid s\sim\mathrm{Binomial}\bigl(n_j,\operatorname{expit}(u+b_j)\bigr).
$$

Up to terms constant in $s$, the log-likelihood is

$$
\ell(s)=\left(\sum_j x_j\right)u-\sum_j n_j\log(1+e^{u+b_j}).
$$

The omitted term $\sum_j x_j b_j$ is constant in $s$ for fixed offsets. Given the batch sizes and offsets, the total count of favorable responses is therefore sufficient for $s$. Each offset still enters the normalization term.

[`lookup()`](code/belief_shocks.py) integrates the product of the prior density and likelihood separately below and above 0.5 using 96 Gauss–Legendre nodes per side. It computes the log of each integral by log-sum-exp and subtracts the lower log mass from the upper one to obtain posterior log-odds.

| Forecast | Initial responses | Additional responses | Treatment of bias |
|---|---:|---|---|
| A · Public | 120 | None | Ignores conventional polling bias |
| B · Corrected | Same 120 | None | Corrects for the known offset |
| C · Extra conventional | Same 120 | 120 conventional | Corrects both conventional batches |
| D · Neighbor | Same 120 | 120 about neighbors | Corrects the initial batch and assumes unbiased neighbor reports |

The baseline conventional offset of −0.08 makes the probability of a favorable answer about 48% at 50% support. C and D have the same budget under equal cost per response.

### Private information and disclosure

Let $q_A,\ldots,q_D$ denote the four majority forecasts. The private update is $\operatorname{logit}(q_D)-\operatorname{logit}(q_B)$. It measures the effect of adding a poll after correcting for bias. Comparing D with C instead holds sample size fixed.

The [illustrative path](results/trace.csv) releases the conventional poll in six batches. The analyst sees the neighbor poll at step 7. After 0, 2, or 5 steps, forecast A incorporates the neighbor responses once and continues to ignore the earlier bias. With no intervening news, `beliefs/window.csv` reports $d\,\mathbb E[|q_D-q_B|]$ and $d\,\Pr(|q_D-q_B|>0.05)$ for each delay $d$. The risk experiment below does not vary the disclosure delay.

### Forecast evaluation

The [forecast table](results/scores.csv) reports Brier and log losses. For the baseline, the `quadrature` estimator sums over the conditional count distribution at each support level and integrates over the two halves of the prior. For D, the count distribution is the convolution of the two binomial distributions. This checks the Monte Carlo averages using the same forecast rules.

The `monte_carlo` estimates average four independent seeds with 100,000 elections each. The column `vs_C` gives the Brier loss difference relative to C within each scenario and estimator. For Monte Carlo rows, `mc_se` is the standard error of that paired difference. For D minus C, the estimate is −0.000285 (SE 0.000297). Numerical integration gives −0.000038.

The file `beliefs/scores_by_seed.csv` reports scores by seed. In `beliefs/signals.csv`, `jump` averages the private log-odds update and `abs_gap` averages the absolute difference between $q_D$ and the simulated quote before costs.

## 3. Position sizing and drawdowns

The trader values a *Yes* payoff using $q_D$. Let $m$ be the market quote and $c$ the purchase price including costs. The quote incorporates a fraction $\rho$ of the gap between D and A. The markup $\kappa$ enters after that adjustment.

$$
m=(1-\rho)q_A+\rho q_D,\qquad c=\min(1,m+\kappa).
$$

In the baseline, $\rho=0$ and $\kappa=0.015$. The trader can fill the entire order at the resulting price.

### Full and fractional Kelly

For $0<c<1$, investing a fraction $f$ of wealth in the claim gives subjective expected log growth

$$
g(f)=q_D\log(1-f+f/c)+(1-q_D)\log(1-f).
$$

Maximizing $g(f)$ over long-only, unlevered positions gives the [full Kelly](https://doi.org/10.1002/j.1538-7305.1956.tb03809.x) fraction $f^\star$. Fractional Kelly scales that position by a chosen multiplier $\lambda$.

$$
f^\star=\max\left(0,\frac{q_D-c}{1-c}\right),\qquad
f_\lambda=\lambda f^\star.
$$

At $c=1$, the strategy takes no position. Cash, half Kelly, and full Kelly use $\lambda=0,0.5,1$, respectively. Each path starts at $W_0=1$. For election $k$, the trader chooses the position before observing $I_k$. Wealth after settlement is

$$
W_k=W_{k-1}\left(1-f_{\lambda,k}+f_{\lambda,k}I_k/c_k\right).
$$

All three strategies face the same quotes and outcomes. Each scenario uses four seeds, 4,000 paths in total, and 100 independent elections per path. Maximum drawdown uses settled wealth and includes initial capital in the running peak. The model excludes intraday marking, short sales, leverage, and price impact.

### Sensitivity analysis

The [configuration](config.json) defines the baseline and nine alternatives.

| Scenario | Change from baseline |
|---|---|
| `no_bias` | Set actual and assumed conventional offsets to zero |
| `partial`, `no_edge` | Set $\rho$ to 0.8 or 1 before adding costs |
| `half_sample` | Reduce each additional batch to 60 responses |
| `residual_bias`, `strong_bias` | Set the neighbor offset to −0.04 or −0.24 while D assumes zero |
| `wrong_sign` | Generate neighbor responses with probability $1-s$ while D interprets them as support |
| `overcorrected` | Set the actual conventional offset to +0.04 while the analyst assumes −0.08 |
| `high_cost` | Raise $\kappa$ to 0.05 |

[risk.csv](results/risk.csv) reports the median and 5th percentile of terminal wealth, the fraction of paths ending below initial wealth, mean per-election log growth and its standard error, and the median and 95th percentile of maximum drawdown. [baseline_paths.csv](results/baseline_paths.csv) retains terminal wealth and drawdown by path and strategy.

The file `risk/risk_by_seed.csv` reports results by seed. For maximum drawdown and log growth, `risk/full_minus_half.csv` reports the mean and standard error of paired pathwise differences between full and half Kelly.

## 4. Cross-market exposure

### Timing and specification

Let $p_t$ be the sampled Polymarket *Yes* price for a Trump presidential victory on U.S. equity trading day $t$. The baseline uses the latest observation at or before the NYSE close. The hourly archive places these observations 3,595–3,599 seconds before the close. Earlier cutoffs move the matching time back by 60 or 120 minutes. The code rejects quotes more than 65 minutes old at the chosen cutoff.

The panel (`runs/sources/derived.csv`) matches prices before differencing. The previous observation is the previous equity session, so weekend changes enter the next trading day. Using June 3 as the initial level gives 108 daily changes from June 4 through November 5, 2024.

Let $F_t$ contain the uncentered daily Fama–French market, size, and value factors in decimal units. The panel stores $F_t-\bar F$, where $\bar F$ is the mean over the 108 regression sessions. For ETF $i$, the fitted model is

$$
\Delta\theta_t=\operatorname{logit}(p_t)-\operatorname{logit}(p_{t-1}),
$$

$$
R_{i,t}-R_{f,t}=a_{i,c}+\beta_i^\top(F_t-\bar F)+\gamma_i\Delta\theta_t+\varepsilon_{i,t}.
$$

The centered intercept satisfies $a_{i,c}=a_{i,\mathrm{raw}}+\beta_i^\top\bar F$, where $a_{i,\mathrm{raw}}$ is the intercept in the same regression using uncentered factors. With a constant, centering preserves slopes, residuals, slope HAC intervals, incremental R², and leverage.

The coefficient $\gamma_i$ measures contemporaneous exposure conditional on factors that may themselves respond to election news. These estimates describe one election window and do not identify a causal effect or a risk premium.

### Units and inference

The [96 estimates](results/exposure.csv) cover four ETFs, three cutoffs, two regressors (changes in log-odds or probability), and four HAC lag lengths (1, 3, 5, and 10). The four primary rows use `shock_0` and `hac_lag == 5`.

Raw coefficients and confidence limits are decimal returns per unit change in the regressor. For a regressor increase of $h$, multiply the coefficient and its limits by $10{,}000h$ to express the associated return in basis points.

| Regressor | Reported move | Multiplier |
|---|---:|---:|
| `shock_0`, `shock_60`, `shock_120` | +0.10 in log-odds | 1,000 |
| `dp_0`, `dp_60`, `dp_120` | +0.025 in probability (2.5 percentage points) | 250 |

The two moves are comparable to first order near $p=0.5$, where $dp/d\theta=p(1-p)=0.25$. The exact change from that starting point is $\operatorname{expit}(0.10)-0.5\approx0.024979$.

The primary specification uses [Newey–West covariance](https://www.nber.org/papers/t0055) with Bartlett weights, five lags, and a finite-sample correction of $108/103$ for 108 observations and five coefficients. Pointwise 95% intervals use a two-sided *t* reference distribution with 103 degrees of freedom. A second implementation checks the primary slopes and intervals using the full Bartlett weight matrix. Holm adjustment applies to the four ETF *p*-values within each specification. Incremental R² measures the in-sample improvement over the three-factor model.

### Sensitivity and influence

- **Paired spreads.** `exposure/contrasts.csv` uses KRE minus XLF and XLE minus ICLN returns on the same dates. For XLE minus ICLN, the unadjusted *p*-value is 0.042 at lag 5 and 0.064 at lag 1.
- **Influential sessions.** [Leave-one-out estimates](results/leave_one_out.csv) omit one aligned row at a time, preserving the original return intervals. Leverage comes from the full-sample design matrix.
- **Sampling uncertainty.** [Bootstrap intervals](results/bootstrap.csv) use 10,000 circular block resamples for each block length (5 and 10 sessions). Each draw resamples the regressors and all four returns together. The reported bounds are the 2.5th and 97.5th percentiles.
