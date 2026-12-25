import numpy as np
import pandas as pd
from scipy.integrate import quad_vec
from scipy.special import expit, logit
from scipy.stats import beta, binom, t
from itertools import product

from belief_shocks import (
    CUTOFFS,
    ETF,
    conjugate,
    design_matrices,
    disclosure,
    drawdown,
    exposure_table,
    fit,
    invalid,
    lookup,
    polls,
    prices,
    settle,
    stake,
)


def diagnostics(out, group):
    folder = out.parent / "diagnostics" / group
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def outside_mc_error(difference, se):
    return np.logical_not(abs(difference) <= 5 * se + 1e-12)


# Price paths and conditional drift
def pricing(cfg, out):
    rng = np.random.default_rng(cfg["seed"])
    n, steps = cfg["paths"], cfg["steps"]
    info = np.full(steps, cfg["information"])
    moments, conditional = {}, []
    priors = cfg["priors"]
    if invalid(prior=[not 0 < p < 1 for p in priors]):
        return False
    example = 0.5 if 0.5 in priors else priors[0]
    for p in priors:
        y = rng.binomial(1, p, n)
        paths = prices(p, info, y, rng.normal(size=(n, steps)))
        if paths is None:
            return False
        live = paths[:, :-1]
        mean = np.array([v.mean() for v in paths.T])
        se = np.array([v.std(ddof=1) for v in paths.T]) / np.sqrt(n)
        interior = ((live > 0) & (live < 1)).all(axis=1)
        if invalid(
            paths=~interior | (paths[:, -1] != y),
            martingale=outside_mc_error(mean - p, se),
        ):
            return False
        moments[f"mean_{p}"] = mean
        moments[f"se_{p}"] = se
        for j in (steps // 2, steps):
            now = paths[:, j]
            delta = paths[:, j + 1] - now
            for k in range(10):
                change = delta[(now >= k / 10) & (now < (k + 1) / 10)]
                size = len(change)
                if size >= 100:
                    se = change.std(ddof=1) / np.sqrt(size)
                    conditional.append([p, j, k / 10, size, change.mean(), se])
        if p == example:
            sample_paths = pd.DataFrame(paths[:16].T.copy()).add_prefix("path_")
    bins = pd.DataFrame(conditional, columns=["p0", "step", "lower", "n", "drift", "se"])
    if invalid(conditional=outside_mc_error(bins.drift, bins.se)):
        return False
    sample_paths.assign(**moments).to_csv(out / "pricing.csv", index_label="step")
    bins.to_csv(diagnostics(out, "pricing") / "conditional.csv", index=False)
    return True


# Matched polls, forecast scores and portfolio risk
def sample(cfg, scenario, seed):
    n = cfg["n"]
    m = scenario.get("extra_n", n)
    assumed = scenario.get("assumed", cfg["assumed_bias"])
    public = scenario.get("public", cfg["assumed_bias"])
    prior = cfg["prior"]
    seeds = np.random.SeedSequence(seed).spawn(4)
    state, base, regular, private = map(np.random.default_rng, seeds)
    shape = (cfg["paths_per_seed"], cfg["elections"])
    share = state.beta(*prior, size=shape)
    x = polls(base, share, n, public)
    more = polls(regular, share, m, public)
    neighbor = polls(
        private, 1 - share if scenario.get("reverse") else share, m, scenario.get("private", 0.0)
    )
    odds = {
        "A": conjugate(np.arange(n + 1), n, prior)[x],
        "B": lookup([(n, assumed)], prior)[x],
        "C": lookup([(n + m, assumed)], prior)[x + more],
        "D": lookup([(n, assumed), (m, 0)], prior)[x + neighbor],
    }
    return share > 0.5, odds


def scores(y, odds):
    losses = {arm: (expit(v) - y) ** 2 for arm, v in odds.items()}
    for arm, v in odds.items():
        diff = losses[arm] - losses["C"]
        logloss = np.logaddexp(0, np.where(y, -v, v))
        se = diff.std(ddof=1) / np.sqrt(y.size)
        yield arm, losses[arm].mean(), logloss.mean(), diff.mean(), se


def trace(cfg, out=None):
    n, prior, b = cfg["n"], cfg["prior"], cfg["assumed_bias"]
    sizes = np.arange(7) * n // 6
    rng = np.random.default_rng(cfg["trace_seed"])
    share = rng.beta(*prior)
    counts = np.cumsum([0] + [polls(rng, share, size, b) for size in np.diff(sizes)])
    extra = polls(rng, share, n, 0.0)
    before = [lookup([(size, b)], prior)[x] for size, x in zip(sizes, counts)]
    after = lookup([(n, b), (n, 0)], prior)[counts[-1] + extra]
    batches = np.column_stack((counts, sizes))
    paths = []
    for delay in cfg["delays"]:
        public = disclosure(batches, [extra, n], delay)
        if public is None:
            return
        x, released = public.T
        market = conjugate(x, released, prior)
        informed = np.r_[before, np.repeat(after, delay + 1)]
        step = np.arange(len(x))
        frame = pd.DataFrame({"delay": delay, "step": step, "public_x": x, "public_n": released})
        frame["market"] = expit(market)
        frame["informed"] = expit(informed)
        frame["private_logit"] = informed
        frame["jump"] = np.where(step == len(before), after - before[-1], 0.0)
        paths.append(frame.assign(share=share, outcome=int(share > 0.5)))
    result = pd.concat(paths, ignore_index=True)
    if out is not None:
        result.to_csv(out / "trace.csv", index=False)
    return result


def simulate(cfg, out):
    scenarios = cfg["scenarios"]
    sizes = [cfg["n"]] + [s["extra_n"] for s in scenarios.values() if "extra_n" in s]
    if invalid(
        seeds=pd.Index(cfg["seeds"]).duplicated(),
        batch=[n < 0 or n % 1 for n in sizes],
        absorption=[not 0 <= s.get("absorption", 0) <= 1 for s in scenarios.values()],
    ):
        return False
    example = trace(cfg)
    if example is None:
        return False
    pop = population(cfg)
    if pop is None:
        return False

    score_rows, risk_rows, signal_rows, windows = [], [], [], []
    for (scenario, params), seed in product(scenarios.items(), cfg["seeds"]):
        y, odds = sample(cfg, params, seed)
        if "absorption" not in params and "cost" not in params:
            score_rows.extend([scenario, seed, *s] for s in scores(y, odds))

        q = expit(odds["D"])
        mix = params.get("absorption", 0.0)
        quote = mix * q + (1 - mix) * expit(odds["A"])
        cost = np.minimum(1.0, quote + params.get("cost", cfg["cost"]))
        full = stake(q, cost, 1.0)
        if full is None:
            return False
        for fraction in (0.0, 0.5, 1.0):
            values = settle(fraction * full, cost, y)
            paths = pd.DataFrame({"terminal": values[:, -1], "mdd": drawdown(values)})
            risk_rows.append(paths.assign(fraction=fraction, scenario=scenario, seed=seed))

        jump = odds["D"] - odds["B"]
        quote_gap = abs(q - quote).mean()
        signal_rows.append(
            [scenario, jump.mean(), abs(jump).mean(), quote_gap, (q > cost).mean(), full.mean()]
        )
        if scenario == "baseline":
            gap = abs(q - expit(odds["B"]))
            for delay in cfg["delays"]:
                windows.append([delay, delay * gap.mean(), delay * (gap > 0.05).mean()])

    risk = pd.concat(risk_rows, ignore_index=True)
    control = risk.query("scenario == 'no_edge' or fraction == 0")
    if invalid(
        wealth=~np.isfinite(risk.terminal) | (risk.terminal <= 0),
        control=(control.terminal != 1) | (control.mdd != 0),
    ):
        return False
    risk["log_growth"] = np.log(risk.terminal) / cfg["elections"]
    if not save_forecasts(score_rows, signal_rows, pop, len(cfg["seeds"]), out):
        return False
    example.to_csv(out / "trace.csv", index=False)
    pd.DataFrame(windows, columns=["delay", "gap_area", "steps_above_5pp"]).groupby(
        "delay"
    ).mean().to_csv(diagnostics(out, "beliefs") / "window.csv")
    save_risk(risk, out)
    return True


def save_forecasts(score_rows, signal_rows, pop, n_seeds, out):
    scores_df = pd.DataFrame(
        score_rows, columns=["scenario", "seed", "arm", "brier", "log_loss", "vs_C", "paired_se"]
    )
    summary = scores_df.groupby(["scenario", "arm"], sort=False)
    forecast = summary[["brier", "log_loss", "vs_C"]].mean()
    forecast["mc_se"] = np.sqrt(summary.paired_se.apply(lambda x: (x * x).sum())) / n_seeds
    pop["vs_C"] = pop.brier - pop.loc["C", "brier"]
    mc = forecast.loc[("baseline", "D")]
    if invalid(Brier=outside_mc_error(mc.vs_C - pop.loc["D", "vs_C"], mc.mc_se)):
        return False

    folder = diagnostics(out, "beliefs")
    scores_df.to_csv(folder / "scores_by_seed.csv", index=False)
    estimates = pd.concat(
        [
            forecast.reset_index().assign(estimator="monte_carlo"),
            pop.reset_index().assign(scenario="baseline", estimator="quadrature"),
        ],
        ignore_index=True,
    )
    columns = ["scenario", "arm", "estimator", "brier", "log_loss", "vs_C", "mc_se"]
    estimates[columns].to_csv(out / "scores.csv", index=False)
    pd.DataFrame(
        signal_rows,
        columns=["scenario", "jump", "abs_jump", "abs_gap", "trade_rate", "mean_stake"],
    ).groupby("scenario", sort=False).mean().to_csv(folder / "signals.csv")
    return True


def save_risk(risk, out):
    folder = diagnostics(out, "risk")
    risk.groupby(["scenario", "seed", "fraction"]).agg(
        {"terminal": "median", "log_growth": "mean", "mdd": "median"}
    ).to_csv(folder / "risk_by_seed.csv")
    summary = risk.groupby(["scenario", "fraction"], sort=False)
    stats = summary.agg(
        wealth_median=("terminal", "median"),
        growth=("log_growth", "mean"),
        growth_se=("log_growth", "sem"),
        mdd_median=("mdd", "median"),
    )
    stats["mdd_p95"] = summary.mdd.quantile(0.95)
    stats["wealth_p05"] = summary.terminal.quantile(0.05)
    stats["loss_rate"] = summary.terminal.apply(lambda x: (x < 1).mean())
    stats.to_csv(out / "risk.csv")
    risk["path"] = risk.groupby(["scenario", "seed", "fraction"]).cumcount()
    paired = risk.pivot(
        index=["scenario", "seed", "path"], columns="fraction", values=["mdd", "log_growth"]
    )
    delta = paired.xs(1.0, level="fraction", axis=1) - paired.xs(0.5, level="fraction", axis=1)
    summary = delta.groupby(level="scenario")
    summary.mean().join(summary.sem().add_suffix("_se")).to_csv(folder / "full_minus_half.csv")
    risk.loc[risk.scenario == "baseline", ["seed", "fraction", "terminal", "mdd"]].to_csv(
        out / "baseline_paths.csv", index=False
    )


# Numerical cross-checks
def population(cfg):
    n, prior, b = cfg["n"], cfg["prior"], cfg["assumed_bias"]
    counts = np.arange(n + 1)
    logits = [
        conjugate(counts, n, prior),
        lookup([(n, b)], prior),
        lookup([(2 * n, b)], prior),
        lookup([(n, b), (n, 0)], prior),
    ]

    def integrand(s):
        conventional = expit(logit(s) + b)
        regular = binom.pmf(counts, n, conventional)
        joint = np.convolve(regular, binom.pmf(counts, n, s))
        return (
            beta.pdf(s, *prior)
            * np.r_[regular, binom.pmf(np.arange(2 * n + 1), 2 * n, conventional), joint]
        )

    risks = np.zeros((4, 2))
    for y, interval in enumerate([(0, 0.5), (0.5, 1)]):
        mass, error = quad_vec(integrand, *interval, epsabs=1e-12, epsrel=1e-11)
        one, both, mixed = np.split(mass, [n + 1, 3 * n + 2])
        expected = beta.cdf(0.5, *prior) if y == 0 else beta.sf(0.5, *prior)
        totals = [v.sum() for v in (one, both, mixed)]
        if invalid(
            quadrature=not error <= 1e-9, mass=~np.isclose(totals, expected, atol=1e-11, rtol=0)
        ):
            return
        for i, (weights, z) in enumerate(zip([one, one, both, mixed], logits)):
            risks[i] += [
                weights @ ((expit(z) - y) ** 2),
                weights @ np.logaddexp(0, (1 - 2 * y) * z),
            ]
    return pd.DataFrame(risks, columns=["brier", "log_loss"], index=list("ABCD")).rename_axis("arm")


def manual_hac(x, y, lag):
    n, k = x.shape
    w = np.linalg.pinv(x)
    beta_hat = w @ y
    scores = (y - x @ beta_hat) * w[-1, :, None]
    distance = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    kernel = np.maximum(1 - distance / (lag + 1), 0)
    var = np.diag(scores.T @ kernel @ scores) * n / (n - k)
    radius = np.sqrt(var) * t.ppf(0.975, n - k)
    return np.column_stack([beta_hat[-1], beta_hat[-1] - radius, beta_hat[-1] + radius])


# ETF exposures and sensitivity analysis
def bootstrap(x, y, block, reps, seed):
    n = len(x)
    if invalid(block=not 1 <= block <= n):
        return
    rng = np.random.default_rng(seed)
    draws = []
    for start in range(0, reps, 128):
        batch = min(128, reps - start)
        idx = rng.integers(0, n, size=(batch, (n + block - 1) // block, 1))
        ix = (idx + np.arange(block)).reshape(batch, -1)[:, :n] % n
        sampled = x[ix]
        if invalid(bootstrap=np.linalg.matrix_rank(sampled) < x.shape[1]):
            return
        draws.append((np.linalg.pinv(sampled) @ y[ix])[:, -1, :])
    return np.percentile(np.vstack(draws) * 1000, [2.5, 97.5], axis=0).T


def empirical(panel, cfg, out):
    lags = tuple(dict.fromkeys(cfg["lags"]))
    shocks = [f"{measure}_{m}" for measure, m in product(("shock", "dp"), CUTOFFS)]
    data = design_matrices(panel, shocks, {5, *lags})
    if data is None:
        return False
    matrices, y = data
    x = matrices["shock_0"]
    a, b = x.to_numpy(), y.to_numpy()
    base = exposure_table(x, y, "shock_0", 5)
    expected = manual_hac(a, b, 5)
    agrees = np.isclose(expected, base[["gamma", "lo", "hi"]], atol=1e-12, rtol=0)
    if invalid(HAC=~agrees.all(axis=1)):
        return False

    cases = [base]
    for shock, matrix in matrices.items():
        cases.extend(
            exposure_table(matrix, y, shock, lag) for lag in lags if (shock, lag) != ("shock_0", 5)
        )

    fits = [np.linalg.lstsq(x.drop(i), y.drop(i), rcond=None) for i in x.index]
    if invalid(omissions=[rank < x.shape[1] for _, _, rank, _ in fits]):
        return False
    loo = [coef[-1] * 1000 for coef, _, _, _ in fits]
    omission = pd.DataFrame(loo, index=x.index, columns=ETF)
    omission["leverage"] = np.diag(a @ np.linalg.pinv(a))
    rows = []
    for left, right in [("KRE", "XLF"), ("XLE", "ICLN")]:
        for lag in lags:
            rows.append([left, right, lag, *fit(y[left] - y[right], x, lag)])
    contrasts = pd.DataFrame(
        rows, columns=["long", "short", "lag", "gamma", "se", "lo", "hi", "p", "delta_r2"]
    )
    intervals = []
    for block in cfg["blocks"]:
        ci = bootstrap(a, b, block, cfg["replicates"], cfg["seed"])
        if ci is None:
            return False
        intervals.append(
            pd.DataFrame(ci, columns=["lo_bp", "hi_bp"], index=ETF).assign(block=block)
        )

    pd.concat(cases).to_csv(out / "exposure.csv", index=False)
    omission.to_csv(out / "leave_one_out.csv", index_label="omitted")
    contrasts.to_csv(diagnostics(out, "exposure") / "contrasts.csv", index=False)
    pd.concat(intervals).to_csv(out / "bootstrap.csv", index_label="ETF")
    return True