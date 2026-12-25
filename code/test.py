import base64
import gzip
import json
import subprocess
import sys
from pathlib import Path
from shutil import copy2, copytree
from unittest.mock import Mock

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import exchange_calendars as xc
import nbformat
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit
from scipy.stats import beta, norm

import experiments
import run
from belief_shocks import (
    align,
    conjugate,
    design,
    disclosure,
    drawdown,
    fit,
    lookup,
    prices,
    stake,
    table,
    wealth,
)


def test_likelihood_ratio_and_no_leakage():
    a = np.array([0.2, 0.4])
    y = np.array([0, 1])
    signal = np.array([0.3, -0.2])
    z = (signal - (y[:, None] - 0.5) * a) / np.sqrt(a)
    p = prices(0.3, a, y, z)
    lr = norm.logpdf(signal, a / 2, np.sqrt(a)) - norm.logpdf(signal, -a / 2, np.sqrt(a))
    np.testing.assert_allclose(p[0, 1:-1], expit(logit(0.3) + lr.cumsum()))
    np.testing.assert_allclose(p[0, :-1], p[1, :-1])
    np.testing.assert_array_equal(p[:, -1], y)


def test_no_information():
    p = prices(0.7, [0, 0], [0, 1], np.ones((2, 2)))
    np.testing.assert_allclose(p[:, :-1], 0.7)


@pytest.mark.parametrize(
    "p,a,y,z",
    [
        (0, [0.1], [1], [[0]]),
        (0.4, [-0.1], [1], [[0]]),
        (0.4, [0.1], [2], [[0]]),
        (0.4, [0.1], [0], [[np.nan]]),
    ],
)
def test_bad_inputs(p, a, y, z, capsys):
    assert prices(p, a, y, z) is None
    assert capsys.readouterr().out in {"prior 1\n", "information 1\n", "payoff 1\n", "noise 1\n"}


def test_signal_noise_is_not_reused_across_steps(capsys):
    assert prices(0.5, [0.1, 0.1], [0, 1], [[0.3], [-0.2]]) is None
    assert capsys.readouterr().out == "alignment 1\n"


def test_conditional_martingale_gauss_hermite():
    z, w = np.polynomial.hermite.hermgauss(64)
    for p0 in [0.02, 0.2, 0.5, 0.9, 0.99]:
        q = 0
        for outcome, mass in [(1, p0), (0, 1 - p0)]:
            p = prices(p0, [0.7], np.full(len(z), outcome), z[:, None] * np.sqrt(2))
            q += mass * w @ p[:, 1] / np.sqrt(np.pi)
        assert q == pytest.approx(p0, abs=1e-12)


# Polling posteriors and information disclosure
def test_unbiased_grid_and_extreme_counts():
    prior = (80, 80)
    x = np.arange(241)
    actual = lookup([(120, 0), (120, 0)], prior)
    np.testing.assert_allclose(actual, conjugate(x, 240, prior), atol=2e-11)
    np.testing.assert_allclose(actual, -actual[::-1], atol=2e-11)
    assert np.all(np.diff(actual) > 0)


def test_majority_vs_support():
    q = expit(conjugate(55, 100, (1, 1)))
    assert q == pytest.approx(beta.sf(0.5, 56, 46))
    assert q > 0.8


def test_batch_order_and_convergence():
    batches = [(80, -0.15), (40, 0.03)]
    v = lookup(batches, (9, 11))
    np.testing.assert_allclose(v, lookup(batches[::-1], (9, 11), order=192), atol=1e-10)
    assert lookup([(100, -0.1)], (80, 80))[50] > 0


def test_disclosure_only_once():
    a, b = (disclosure([0, 5, 8], extra, 3) for extra in [10, 25])
    np.testing.assert_array_equal(a[:-1], b[:-1])
    np.testing.assert_array_equal(a, [0, 5, 8, 8, 8, 8, 18])
    assert b[-1] == 33
    assert disclosure([0], 1, -1) is None


def test_equal_budget_null():
    cfg = {"n": 12, "prior": [12, 12], "assumed_bias": 0, "paths_per_seed": 60, "elections": 20}
    exact = experiments.population(cfg)
    np.testing.assert_allclose(exact.loc["C"], exact.loc["D"], atol=1e-12)
    y, odds = experiments.sample(cfg, {}, 4)
    y2, changed = experiments.sample(cfg, {"reverse": True}, 4)
    np.testing.assert_array_equal(y, y2)
    np.testing.assert_allclose(odds["A"], odds["B"], atol=1e-12)
    for arm in "ABC":
        np.testing.assert_array_equal(odds[arm], changed[arm])


@pytest.mark.parametrize("x", [-1, 5.1, 11])
def test_bad_counts(x, capsys):
    assert conjugate(x, 10, (1, 1)) is None
    assert capsys.readouterr().out == "counts 1\n"


# Position sizes, wealth and drawdowns
def test_exact_payoffs():
    assert stake(0.7, 0.5, 1) == pytest.approx(0.4)
    w = wealth([[0.7, 0.7]], 0.5, [[0, 1]], 1)
    np.testing.assert_allclose(w, [[1, 0.6, 0.84]])
    np.testing.assert_allclose(drawdown(w), [0.4])
    np.testing.assert_allclose(wealth([[0.7, 0.7]], 0.5, [[0, 1]], 0.5), [[1, 0.8, 0.96]])


def test_no_edge_and_no_leverage():
    np.testing.assert_array_equal(stake([0.3, 0.7, 1], [0.3, 0.8, 1], 1), [0, 0, 0])
    np.testing.assert_allclose(wealth([[0.8]], 0.4, [[1]], 0), 1)
    np.testing.assert_allclose(drawdown(wealth([[1]], 0.4, [[0]], 1)), 1)


@pytest.mark.parametrize("args", [(1.2, 0.3, 1), (0.5, 0, 0.2), (0.3, 0.2, 1.2), (0.3, 0.4, -0.1)])
def test_invalid(args, capsys):
    assert stake(*args) is None
    assert capsys.readouterr().out in {"fraction 1\n", "quotes 1\n"}


# Independent checks of quote timing, regression units and statistical inference
def test_weekend_dst_early_close_and_lookahead(capsys):
    dates = ["2024-07-03", "2024-07-05", "2024-11-01", "2024-11-04"]
    close = xc.get_calendar("XNYS").schedule.loc[dates, "close"]
    assert close.dt.hour.tolist() == [17, 20, 20, 21]
    times = pd.DatetimeIndex(
        [v + pd.Timedelta(seconds=s) for v in close for s in (-3598, 2)]
    ).astype(close.dtype)
    quotes = pd.DataFrame({"time": times, "q": [0.45, 0.99, 0.55, 0.99, 0.60, 0.99, 0.50, 0.99]})
    data = align(close, quotes)
    np.testing.assert_allclose(data.shock_0.iloc[1:], np.diff(logit([0.45, 0.55, 0.6, 0.5])))
    np.testing.assert_allclose(data.age_s_0, 3598)
    assert np.isnan(data.dp_0.iloc[0])
    assert align(close, quotes.iloc[1:]) is None
    assert align(close, quotes.assign(q=1.0)) is None
    assert align(close, quotes.iloc[::-1]) is None
    assert capsys.readouterr().out.splitlines() == ["age 1", "q 8", "time 7"]


def test_reference_table_and_independent_hac():
    panel = run.read_panel(run.PANEL)
    x, y = design(panel)
    actual = table(panel)

    np.testing.assert_allclose(
        experiments.manual_hac(x.to_numpy(), y.to_numpy(), 5),
        actual[["gamma", "lo", "hi"]],
        atol=1e-12,
    )

    assert (actual.holm >= actual.p).all()


def test_bad_design(capsys):
    panel = run.read_panel(run.PANEL)
    assert design(panel.assign(shock_0=0.0)) is None
    assert design(panel.iloc[::-1]) is None
    assert design(panel.assign(KRE=np.nan)) is None
    x, y = design(panel)
    assert fit(y.XLF.iloc[::-1], x) is None
    assert capsys.readouterr().out.splitlines() == [
        "rank 1",
        "sessions 107",
        "observations 108",
        "alignment 1",
    ]


def test_bootstrap_reproducible_and_paired():
    x, y = design(run.read_panel(run.PANEL))
    y = np.column_stack([y.KRE, -y.KRE])
    a = experiments.bootstrap(x.to_numpy(), y, 5, 132, 42)
    np.testing.assert_allclose(a, experiments.bootstrap(x.to_numpy(), y, 5, 132, 42))
    np.testing.assert_allclose(a[0], -a[1, ::-1])
    assert a[0, 0] < a[0, 1]


def test_cutoff_columns_are_distinct_and_dp_is_the_close():
    closes = pd.Series(pd.date_range("2024-07-15 20:00", periods=3, tz="UTC"))
    quotes = pd.DataFrame(
        {
            "time": [t - pd.Timedelta(minutes=m) for t in closes for m in (121, 61, 1)],
            "q": [0.30, 0.40, 0.50, 0.31, 0.43, 0.56, 0.35, 0.44, 0.54],
        }
    )
    windows = [align(closes, quotes, m) for m in (0, 60, 120)]
    panel = pd.concat(windows, axis=1, verify_integrity=True)
    assert "dp" not in panel
    np.testing.assert_allclose(panel.dp_0.iloc[1:], [0.06, -0.02])
    np.testing.assert_allclose(panel.dp_60.iloc[1:], [0.03, 0.01])
    np.testing.assert_allclose(panel.dp_120.iloc[1:], [0.01, 0.04])


@pytest.mark.parametrize(
    "column", ["dp", "dp_0", "dp_60", "dp_120", "shock_0", "shock_60", "shock_120"]
)
def test_effect_and_both_interval_endpoints_use_the_correct_units(column):
    panel = run.read_panel(run.PANEL)
    if column == "dp":
        panel = panel.assign(dp=panel.dp_0)  # Support custom panels with a column named dp.
    estimates = table(panel, column)
    factor = 250 if column in {"dp", "dp_0", "dp_60", "dp_120"} else 1000
    for name in ["gamma", "lo", "hi"]:
        np.testing.assert_allclose(estimates[name + "_bp"], estimates[name] * factor)


# Consistency of saved tables and figures
def test_trace_timing(tmp_path):
    cfg = json.loads(run.CONFIG.read_text())["polls"]
    experiments.trace(cfg, tmp_path)
    frame = pd.read_csv(tmp_path / "trace.csv")
    for delay, path in frame.groupby("delay"):
        assert len(path) == 8 + delay
        assert path.iloc[-1].public_n == 2 * cfg["n"]
        assert path.query("step==7").jump.item() != 0
        assert path.query("step!=7").jump.eq(0).all()
        assert path.query("step>=6 and step<@delay+7").market.nunique() == 1
        assert path.query("step>=7").informed.nunique() == 1


def test_published_aggregates():
    out = run.ROOT / "results"
    paths = pd.read_csv(out / "baseline_paths.csv")
    risk = pd.read_csv(out / "risk.csv").query("scenario=='baseline'").set_index("fraction")
    np.testing.assert_allclose(paths.groupby("fraction").mdd.median(), risk.mdd_median)
    np.testing.assert_allclose(paths.groupby("fraction").mdd.quantile(0.95), risk.mdd_p95)
    np.testing.assert_allclose(paths.groupby("fraction").terminal.median(), risk.wealth_median)


def test_reference_metadata_matches_inputs():
    record = json.loads((run.ROOT / "results/run.json").read_text())
    sources = json.loads(run.REFERENCE.read_text())
    assert record["panel_sha256"] == sources["derived.csv"]
    cfg = json.loads(run.CONFIG.read_text())
    assert record["config_sha256"] == run.digest(run.CONFIG)
    assert record["paths_per_prior"] == cfg["martingale"]["paths"]
    assert record["information"] == cfg["martingale"]["information"]
    assert record["elections_per_path"] == cfg["polls"]["elections"]


def embedded_pngs(path):
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    return [
        base64.b64decode(item.data["image/png"])
        for cell in notebook.cells
        for item in cell.get("outputs", [])
        if "image/png" in item.get("data", {})
    ]


def test_notebook_embeds_reference_figures():
    assert embedded_pngs(run.NOTEBOOK) == [
        (run.ROOT / "figures" / f"{name}.png").read_bytes()
        for name in ["exposure", "pricing", "beliefs", "kelly"]
    ]


def test_notebook_reproduces_reference_figures(tmp_path):
    copytree(run.ROOT / "results", tmp_path / "results")
    run.render(tmp_path)
    executed = tmp_path / "notebooks" / run.NOTEBOOK.name
    assert embedded_pngs(executed) == embedded_pngs(run.NOTEBOOK)
    for reference in (run.ROOT / "figures").glob("*.png"):
        assert (tmp_path / "figures" / reference.name).read_bytes() == reference.read_bytes()


def test_release_window_and_no_edge(tmp_path):
    out = tmp_path / "results"
    out.mkdir()
    cfg = json.loads(run.CONFIG.read_text())["polls"]
    cfg.update(paths_per_seed=20, elections=25, seeds=[2024, 2025])
    cfg["scenarios"] = {k: cfg["scenarios"][k] for k in ("baseline", "no_edge")}
    assert experiments.simulate(cfg, out)
    beliefs = tmp_path / "diagnostics/beliefs"
    window = pd.read_csv(beliefs / "window.csv").set_index("delay")
    assert window.loc[0, "gap_area"] == 0
    np.testing.assert_allclose(window.loc[2] / 2, window.loc[5] / 5)
    signals = pd.read_csv(beliefs / "signals.csv").set_index("scenario")
    assert signals.loc["no_edge", "trade_rate"] == 0
    assert signals.loc["no_edge", "mean_stake"] == 0

    by_seed = pd.read_csv(beliefs / "scores_by_seed.csv")
    scores = pd.read_csv(out / "scores.csv").query("estimator == 'monte_carlo'")
    np.testing.assert_allclose(scores.brier, by_seed.groupby("arm").brier.mean())
    risk = tmp_path / "diagnostics/risk"
    assert (risk / "risk_by_seed.csv").is_file()
    assert (risk / "full_minus_half.csv").is_file()


# Reject invalid inputs and preserve previous results
def previous_run(root):
    saved = root / "results/exposure.csv"
    saved.parent.mkdir(parents=True)
    saved.write_text("previous")
    return saved


def test_bad_quote_age_skips_computation(tmp_path, monkeypatch, capsys):
    saved = previous_run(tmp_path)
    panel = run.read_panel(run.PANEL)
    panel.loc[panel.index[:2], "age_s_60"] = [0, 9000]
    source = tmp_path / "quotes.csv"
    panel.to_csv(source)
    pricing = Mock()
    monkeypatch.setattr(run, "pricing", pricing)
    assert not run.run(source, tmp_path)
    pricing.assert_not_called()
    assert capsys.readouterr().out == "age_s_60 2\n"
    assert saved.read_text() == "previous"


def test_failed_pricing_preserves_files(tmp_path, monkeypatch, capsys):
    saved = tmp_path / "pricing.csv"
    saved.write_text("previous")
    cfg = json.loads(run.CONFIG.read_text())["martingale"]
    cfg.update(paths=1000, priors=[0.5], steps=2)

    def drift(*args):
        paths = prices(*args)
        paths[:, 1] = 0.7
        return paths

    monkeypatch.setattr(experiments, "prices", drift)
    assert not experiments.pricing(cfg, tmp_path)
    assert capsys.readouterr().out == "martingale 1\n"
    assert saved.read_text() == "previous"


def test_bad_priors_skip_pricing(tmp_path, capsys):
    cfg = json.loads(run.CONFIG.read_text())["martingale"]
    cfg["priors"] = [-0.1, 0.5, 1.2]
    assert not experiments.pricing(cfg, tmp_path)
    assert capsys.readouterr() == ("prior 2\n", "")
    assert not list(tmp_path.iterdir())


def test_bad_delay_keeps_trace(tmp_path, capsys):
    saved = tmp_path / "trace.csv"
    saved.write_text("previous")
    cfg = json.loads(run.CONFIG.read_text())["polls"]
    cfg["delays"] = [0, -1]
    assert experiments.trace(cfg, tmp_path) is None
    assert capsys.readouterr() == ("delay 1\n", "")
    assert saved.read_text() == "previous"


def test_bad_batches_skip_sampling(tmp_path, monkeypatch, capsys):
    cfg = json.loads(run.CONFIG.read_text())["polls"]
    cfg["scenarios"]["half_sample"]["extra_n"] = 60.5
    monkeypatch.setattr(experiments, "sample", Mock())
    assert not experiments.simulate(cfg, tmp_path)
    experiments.sample.assert_not_called()
    assert capsys.readouterr().out == "batch 1\n"
    assert not list(tmp_path.iterdir())


def test_failed_brier_preserves_simulation(tmp_path, monkeypatch, capsys):
    out = tmp_path / "results"
    out.mkdir()
    saved = out / "trace.csv"
    saved.write_text("previous")
    cfg = json.loads(run.CONFIG.read_text())["polls"]
    cfg.update(paths_per_seed=20, elections=25, scenarios={"baseline": {}})
    pop = experiments.population(cfg)
    pop.loc["D", "brier"] += 0.5
    monkeypatch.setattr(experiments, "population", lambda cfg: pop)
    assert not experiments.simulate(cfg, out)
    assert capsys.readouterr().out == "Brier 1\n"
    assert saved.read_text() == "previous"
    assert list(out.iterdir()) == [saved]
    assert not (tmp_path / "diagnostics").exists()


def test_failed_hac_preserves_all_tables(tmp_path, monkeypatch, capsys):
    saved = previous_run(tmp_path)
    monkeypatch.setattr(experiments, "manual_hac", lambda *args: np.zeros((4, 3)))
    cfg = json.loads(run.CONFIG.read_text())["regression"]
    assert not experiments.empirical(run.read_panel(run.PANEL), cfg, saved.parent)
    assert capsys.readouterr().out == "HAC 4\n"
    assert list(saved.parent.iterdir()) == [saved]
    assert saved.read_text() == "previous"


@pytest.mark.parametrize("sessions, lags, count", [(10, [1], 1), (108, [-1, 5, 103], 2)])
def test_bad_lags_skip_regression(sessions, lags, count, tmp_path, monkeypatch, capsys):
    saved = previous_run(tmp_path)
    panel = run.read_panel(run.PANEL).iloc[:sessions]
    monkeypatch.setattr(experiments, "exposure_table", Mock())
    assert not experiments.empirical(panel, {"lags": lags}, saved.parent)
    experiments.exposure_table.assert_not_called()
    assert capsys.readouterr() == (f"lag {count}\n", "")
    assert saved.read_text() == "previous"


def test_secondary_shock_requires_full_rank(tmp_path, capsys):
    panel = run.read_panel(run.PANEL).assign(dp_120=0.0)
    cfg = json.loads(run.CONFIG.read_text())["regression"]
    assert not experiments.empirical(panel, cfg, tmp_path)
    assert capsys.readouterr().out == "rank 1\n"
    assert not list(tmp_path.iterdir())


def test_omitting_the_only_shock_preserves_results(tmp_path, capsys):
    panel = run.read_panel(run.PANEL)
    panel["shock_0"] = 0.0
    panel.loc[panel.index[0], "shock_0"] = 1.0
    cfg = {"lags": [5], "blocks": [len(panel)], "replicates": 8, "seed": 42}
    saved = previous_run(tmp_path)
    assert not experiments.empirical(panel, cfg, saved.parent)
    assert capsys.readouterr().out == "omissions 1\n"
    assert saved.read_text() == "previous"
    assert list(saved.parent.iterdir()) == [saved]


def test_late_rejection_does_not_write_tables(tmp_path, capsys):
    saved = previous_run(tmp_path)
    cfg = {"lags": [5], "blocks": [0], "replicates": 2, "seed": 42}
    assert not experiments.empirical(run.read_panel(run.PANEL), cfg, saved.parent)
    assert capsys.readouterr().out == "block 1\n"
    assert saved.read_text() == "previous"
    assert list(saved.parent.iterdir()) == [saved]


def test_run_does_not_publish_partial_results(tmp_path, monkeypatch, capsys):
    saved = previous_run(tmp_path)

    def pricing(cfg, out):
        (out / "exposure.csv").write_text("unverified")
        return True

    monkeypatch.setattr(run, "pricing", pricing)
    monkeypatch.setattr(run, "simulate", lambda cfg, out: False)
    monkeypatch.setattr(run, "empirical", Mock())
    assert not run.run(run.PANEL, tmp_path)
    run.empirical.assert_not_called()
    assert saved.read_text() == "previous"

    monkeypatch.setattr(run, "simulate", lambda cfg, out: True)
    monkeypatch.setattr(run, "render", Mock(side_effect=OSError))
    with pytest.raises(OSError):
        run.run(run.PANEL, tmp_path)
    assert saved.read_text() == "previous"
    assert capsys.readouterr().out == ""


def test_invalid_source_preserves_panel_and_metadata(tmp_path, monkeypatch, capsys):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "pm.rda").write_text("previous")
    monkeypatch.setattr(run, "urlopen", Mock())
    for name in ["derived.csv", "sources.json"]:
        (tmp_path / name).write_text("previous")
    assert not run.rebuild(tmp_path)
    run.urlopen.assert_not_called()
    assert capsys.readouterr().out == "archive 1\n"
    assert all(p.read_text() == "previous" for p in tmp_path.rglob("*") if p.is_file())


def test_compare_lists_only_different_files(tmp_path, capsys):
    copytree(run.ROOT / "results", tmp_path / "results")
    paths = tmp_path / "results/baseline_paths.csv"
    paths.with_suffix(".csv.gz").write_bytes(gzip.compress(paths.read_bytes()))
    paths.unlink()
    assert run.compare(tmp_path)
    assert capsys.readouterr().out == ""
    path = tmp_path / "results/scores.csv"
    frame = pd.read_csv(path)
    frame.loc[0, "brier"] += 0.01
    frame.to_csv(path, index=False)
    assert not run.compare(tmp_path)
    assert capsys.readouterr().out == "scores.csv\n"


def test_missing_reference_table_does_not_pass(tmp_path, monkeypatch, capsys):
    reference = tmp_path / "reference"
    copytree(run.ROOT / "results", reference / "results")
    (reference / "results/risk.csv").unlink()
    observed = run.ROOT
    monkeypatch.setattr(run, "ROOT", reference)
    assert not run.compare(observed)
    assert capsys.readouterr().out == "risk.csv\n"


def test_all_responses_used_in_uneven_batches(tmp_path):
    cfg = json.loads(run.CONFIG.read_text())["polls"]
    cfg["n"] = 121
    experiments.trace(cfg, tmp_path)
    paths = pd.read_csv(tmp_path / "trace.csv")
    assert (paths.groupby("delay").public_n.max() == 242).all()


def test_fetch_protects_reference_data(tmp_path, monkeypatch, capsys):
    panel = tmp_path / "derived.csv"
    panel.write_text("previous")
    monkeypatch.setattr(run, "REFERENCE", tmp_path / "sources.json")
    monkeypatch.setattr(run, "build", Mock())
    assert not run.main(["--fetch", "--out", str(tmp_path)])
    run.build.assert_not_called()
    assert capsys.readouterr().out == "cache 1\n"
    assert panel.read_text() == "previous"


def test_cli_preserves_local_python_files(tmp_path):
    script = copy2(run.ROOT / "run.py", tmp_path)
    copytree(run.ROOT / "results", tmp_path / "results")
    code = tmp_path / "code"
    code.mkdir()
    for name in ("belief_shocks.py", "experiments.py"):
        copy2(run.CODE / name, code)
    markers = [code / folder / "keep" for folder in ("bayes_to_beta.egg-info", "__pycache__")]
    for path in markers:
        path.parent.mkdir()
        path.write_text("untouched")

    before = set(tmp_path.rglob("*"))
    subprocess.run([sys.executable, "-E", script, "--compare", "--out", run.ROOT], check=True)
    assert set(tmp_path.rglob("*")) == before
    assert all(path.read_text() == "untouched" for path in markers)


@pytest.mark.parametrize("flags", [[], ["--fetch"]])
def test_cli_keeps_outputs_under_runs(tmp_path, monkeypatch, flags):
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(run, "read_panel", Mock(return_value=None))
    monkeypatch.setattr(run, "build", Mock(return_value=None))
    assert not run.main([*flags, "--out", str(tmp_path / "code" / "trial")])
    assert not (tmp_path / "code").exists()
    run.read_panel.assert_not_called()
    run.build.assert_not_called()


def test_compare_does_not_rerun_experiments(tmp_path, monkeypatch, capsys):
    copytree(run.ROOT / "results", tmp_path / "results")
    (tmp_path / "results/scores.csv").unlink()
    monkeypatch.setattr(run, "run", Mock())
    assert not run.main(["--compare", "--out", str(tmp_path)])
    run.run.assert_not_called()
    assert capsys.readouterr().out == "scores.csv\n"


def test_pricing_summary_and_settlement(tmp_path):
    cfg = json.loads(run.CONFIG.read_text())["martingale"]
    out = tmp_path / "results"
    out.mkdir()
    assert experiments.pricing(cfg, out)
    pricing = pd.read_csv(out / "pricing.csv", index_col="step")
    reference = pd.read_csv(run.ROOT / "results/pricing.csv", index_col="step")
    assert run.matches(pricing, reference)
    paths = pricing.filter(regex="^path_")
    assert paths.shape == (cfg["steps"] + 2, 16)
    assert paths.iloc[0].eq(0.5).all()
    assert paths.iloc[-1].isin([0, 1]).all()
    for prior in cfg["priors"]:
        error = abs(pricing[f"mean_{prior}"] - prior)
        assert (error <= 5 * pricing[f"se_{prior}"] + 1e-12).all()


def test_score_estimators_are_separate():
    scores = pd.read_csv(run.ROOT / "results/scores.csv")
    assert not scores.duplicated(["scenario", "arm", "estimator"]).any()
    integrated = scores.query("estimator == 'quadrature'").set_index("arm")
    sampled = scores.query("estimator == 'monte_carlo'")
    assert integrated.scenario.eq("baseline").all()
    assert len(integrated) == 4 and len(sampled) == 28
    assert integrated.mc_se.isna().all() and sampled.mc_se.notna().all()
    cfg = json.loads(run.CONFIG.read_text())["polls"]
    expected = experiments.population(cfg)
    np.testing.assert_allclose(integrated[["brier", "log_loss"]], expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(integrated.vs_C, expected.brier - expected.loc["C", "brier"])


def test_exposure_contains_one_primary_fit_per_asset():
    estimates = pd.read_csv(run.ROOT / "results/exposure.csv")
    assert len(estimates) == 96
    assert not estimates.duplicated(["ETF", "shock", "hac_lag"]).any()
    main = estimates.query(
        "shock == 'shock_0' and hac_lag == 5"
    ).reset_index(drop=True)
    assert set(main.ETF) == set(run.ETF)
    np.testing.assert_allclose(
        main.gamma_bp,
        [-1.231390, -11.671441, -55.760298, 17.751751],
        atol=1e-5,
    )
    assert set(main.loc[main.holm < 0.05, "ETF"]) == {"KRE", "ICLN"}


def test_exact_reference_exposures():
    path = run.PANEL
    expected = json.loads(run.REFERENCE.read_text())
    assert json.loads(path.with_name("sources.json").read_text()) == expected
    assert run.digest(path) == expected["derived.csv"]
    estimates = pd.read_csv(run.ROOT / "results/exposure.csv")
    main = estimates.query(
        "shock == 'shock_0' and hac_lag == 5"
    ).reset_index(drop=True)
    pd.testing.assert_frame_equal(
        main, table(run.read_panel(path)), atol=1e-12, rtol=0
    )


def test_source_manifest_prevents_changed_input(tmp_path, monkeypatch, capsys):
    panel = tmp_path / "derived.csv"
    panel.write_text("edited")
    (tmp_path / "sources.json").write_text(json.dumps({"derived.csv": run.digest(run.PANEL)}))
    monkeypatch.setattr(run, "PANEL", panel)
    assert run.read_panel(panel) is None
    assert capsys.readouterr().out == "checksum 1\n"


def test_small_run_layout(tmp_path, monkeypatch, capsys):
    config = json.loads(run.CONFIG.read_text())
    config["martingale"].update(paths=2000, steps=6)
    config["polls"].update(paths_per_seed=25, elections=40)
    config["regression"].update(replicates=20, lags=[1, 3])
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(config))
    monkeypatch.setattr(run, "CONFIG", cfg_path)
    monkeypatch.setattr(run, "RUNS", tmp_path / "runs")
    assert run.main([])
    assert capsys.readouterr() == ("", "")
    latest = run.RUNS / "latest"
    result_names = {p.name for p in (run.ROOT / "results").iterdir()}
    assert {p.name for p in (latest / "results").iterdir()} == result_names
    record = json.loads((latest / "results/run.json").read_text())
    assert record["config_sha256"] == run.digest(cfg_path)
    assert (latest / "notebooks/figures.ipynb").is_file()
    assert {p.name for p in (latest / "figures").glob("*.png")} == {
        "pricing.png",
        "beliefs.png",
        "kelly.png",
        "exposure.png",
    }
    diagnostics = latest / "diagnostics"
    assert {p.relative_to(diagnostics).as_posix() for p in diagnostics.rglob("*.csv")} == {
        "pricing/conditional.csv",
        "beliefs/signals.csv",
        "beliefs/window.csv",
        "beliefs/scores_by_seed.csv",
        "risk/full_minus_half.csv",
        "risk/risk_by_seed.csv",
        "exposure/contrasts.csv",
    }
    fits = pd.read_csv(latest / "results/exposure.csv")
    assert len(fits.query("shock == 'shock_0' and hac_lag == 5")) == 4


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-W", "error"]))
