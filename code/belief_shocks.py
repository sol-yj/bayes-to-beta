import numpy as np
import pandas as pd
from scipy.special import expit, logit, logsumexp, roots_legendre
from scipy.stats import beta
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.multitest import multipletests

CUTOFFS = (0, 60, 120)
ETF = ["XLF", "XLE", "ICLN", "KRE"]
FF = ["Mkt-RF", "SMB", "HML"]


def invalid(**masks):
    failed = False
    for field, mask in masks.items():
        if count := np.count_nonzero(mask):
            print(field, count)
            failed = True
    return failed


# Pricing binary contracts on a deterministic information clock
def prices(p0, information, outcome, noise):
    info, result = np.atleast_1d(information, outcome)
    z = np.atleast_2d(noise)
    if invalid(
        alignment=z.shape != (result.size, info.size),
        prior=not 0 < p0 < 1,
        information=~np.isfinite(info) | (info < 0),
        payoff=~np.isin(result, [0, 1]),
        noise=~np.isfinite(z),
    ):
        return

    signals = (result[:, None] - 0.5) * info + np.sqrt(info) * z
    posterior = expit(logit(p0) + signals.cumsum(axis=1))
    return np.column_stack((np.full(result.size, p0), posterior, result))


# Posterior odds of majority support
def conjugate(x, n, prior):
    x, n = np.broadcast_arrays(x, n)
    valid = (0 <= x) & (x <= n) & (x % 1 == 0) & (n % 1 == 0)
    if invalid(counts=~valid):
        return
    a, b = prior[0] + x, prior[1] + n - x
    return beta.logsf(0.5, a, b) - beta.logcdf(0.5, a, b)


def lookup(batches, prior, order=96):
    batches = tuple(batches)
    u, w = roots_legendre(order)
    s = np.r_[(u + 1) / 4, (u + 3) / 4]
    theta = logit(s)
    base = np.log(np.tile(w, 2)) + (prior[0] - 1) * np.log(s) + (prior[1] - 1) * np.log1p(-s)
    for n, bias in batches:
        base -= n * np.logaddexp(0, theta + bias)
    total = sum(n for n, _ in batches)
    successes = np.arange(total + 1)[:, None]
    weights = base + successes * theta
    below, above = np.split(weights, 2, axis=1)
    return logsumexp(above, axis=1) - logsumexp(below, axis=1)


def polls(rng, share, n, bias):
    return rng.binomial(n, expit(logit(share) + bias))


def disclosure(public, private, delay):
    if invalid(delay=delay < 0 or delay % 1):
        return
    waiting = np.repeat(public[-1:], delay, axis=0)
    return np.concatenate([public, waiting, [public[-1] + private]])


# Long-only Kelly sizing and contract settlement
def stake(q, cost, fraction):
    q, cost = np.broadcast_arrays(q, cost)
    valid = (0 <= q) & (q <= 1) & (0 < cost) & (cost <= 1)
    if invalid(fraction=not 0 <= fraction <= 1, quotes=~valid):
        return
    full = np.zeros_like(q, dtype=float)
    np.divide(q - cost, 1 - cost, out=full, where=q > cost)
    return fraction * full


def wealth(q, cost, outcome, fraction):
    f = stake(q, cost, fraction)
    y = np.asarray(outcome)
    if f is None or invalid(alignment=f.shape != y.shape, payoff=~np.isin(y, [0, 1])):
        return
    return settle(f, cost, y)


def settle(f, cost, outcome):
    gains = 1 - f + f * outcome / cost
    return np.column_stack((np.ones(len(f)), gains.cumprod(axis=1)))


def drawdown(values):
    return (1 - values / np.maximum.accumulate(values, axis=1)).max(axis=1)


# Trading-day alignment and Fama–French three-factor regressions
def align(close, quotes, minutes=0):
    if invalid(
        cutoff=minutes < 0,
        close=close.diff().le(pd.Timedelta(0)),
        time=quotes.time.diff().le(pd.Timedelta(0)),
        q=~quotes.q.between(0, 1, inclusive="neither"),
    ):
        return

    cut = (close - pd.Timedelta(minutes=minutes)).reset_index(drop=True).to_frame("cut")
    obs = pd.merge_asof(cut, quotes, left_on="cut", right_on="time", direction="backward")
    obs.index = close.index
    age = (close - obs.time).dt.total_seconds()
    if invalid(age=~age.between(minutes * 60, minutes * 60 + 3900)):
        return
    return pd.DataFrame(
        {
            f"shock_{minutes}": logit(obs.q).diff(),
            f"age_s_{minutes}": age,
            f"dp_{minutes}": obs.q.diff(),
        }
    )


def design_matrices(panel, shocks, lags):
    dates = panel.index
    shocks = list(shocks)
    dof = len(panel) - len(FF) - 2
    if invalid(
        sessions=dates[1:] <= dates[:-1],
        observations=~np.isfinite(panel[FF + ETF + shocks]).all(axis=1),
        lag=[not 0 <= lag < dof for lag in lags],
    ):
        return
    controls = panel[FF].assign(const=1.0)
    matrices = {s: controls.assign(event=panel[s]) for s in shocks}
    if invalid(rank=[np.linalg.matrix_rank(x) < x.shape[1] for x in matrices.values()]):
        return
    return matrices, panel[ETF]


def design(panel, shock="shock_0", lags=()):
    data = design_matrices(panel, [shock], lags)
    if data is not None:
        matrices, y = data
        return matrices[shock], y


def fit(y, x, lag=5):
    if invalid(alignment=not x.index.equals(y.index), lag=not 0 <= lag < len(x) - x.shape[1]):
        return
    return _estimate(y, x, lag)


def _estimate(y, x, lag):
    model = OLS(y, x).fit(
        cov_type="HAC", cov_kwds={"maxlags": lag, "use_correction": True}, use_t=True
    )
    r2 = OLS(y, x.iloc[:, :-1]).fit().rsquared
    return [
        model.params.iloc[-1],
        model.bse.iloc[-1],
        *model.conf_int().iloc[-1],
        model.pvalues.iloc[-1],
        model.rsquared - r2,
    ]


def table(panel, shock="shock_0", lag=5):
    data = design(panel, shock, [lag])
    if data is not None:
        return exposure_table(*data, shock, lag)


def exposure_table(x, y, shock, lag):
    rows = [_estimate(y[symbol], x, lag) for symbol in y]
    columns = ["gamma", "se", "lo", "hi", "p", "delta_r2"]
    estimates = pd.DataFrame(rows, index=y.columns, columns=columns)
    estimates["holm"] = multipletests(estimates.p, method="holm")[1]
    move = {"dp": 0.025, "shock": 0.10}[shock.partition("_")[0]]
    for col in ["gamma", "lo", "hi"]:
        estimates[col + "_bp"] = estimates[col] * (10_000 * move)
    return estimates.rename_axis("ETF").reset_index().assign(shock=shock, hac_lag=lag)