import argparse
import json
import os
import platform
import sys
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

if __name__ == "__main__":
    sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().with_name("code")))

from belief_shocks import CUTOFFS, ETF, FF, align, invalid
from experiments import empirical, pricing, simulate

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"
NOTEBOOK = CODE / "figures.ipynb"
CONFIG = ROOT / "config.json"
REFERENCE = ROOT / "data/sources.json"
RUNS = ROOT / "runs"

PANEL = RUNS / "sources/derived.csv"
TABLES = (
    "baseline_paths", "bootstrap", "exposure", "leave_one_out",
    "pricing", "risk", "scores", "trace",
)

PM = "https://raw.githubusercontent.com/sstoeckl/eventclock/a71bec058b0dcf3fce4e383290e0c540d3324c71/data/polymarket2024.rda"
FF_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip"
YAHOO = "https://query1.finance.yahoo.com/v8/finance/chart/{}?period1=1717027200&period2=1730937600&interval=1d&events=div%2Csplits%2CcapitalGains"
PM_SHA = "c69bab3a39849bd6185e368394775ea391005147d119aeb67f51fcd580be2f73"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def in_source_tree(path):
    return path.is_relative_to(ROOT) and not path.is_relative_to(RUNS)


def publish(staged, target):
    for source in Path(staged).rglob("*"):
        if source.is_file():
            destination = target / source.relative_to(staged)
            destination.parent.mkdir(parents=True, exist_ok=True)
            source.replace(destination)


# Offline replication
def read_panel(path):
    import exchange_calendars as xc
    manifest = path.with_name("sources.json")
    if path.name == "derived.csv" and (path == PANEL or manifest.exists()):
        hashes = json.loads(manifest.read_text())
        if invalid(checksum=digest(path) != hashes["derived.csv"]):
            return
    frame = pd.read_csv(path, index_col="date", parse_dates=["date"])
    dates = xc.get_calendar("XNYS").schedule.loc[
        "2024-06-03":"2024-11-05"
    ].index[1:]
    if invalid(sessions=not frame.index.equals(dates)):
        return
    stale = {
        f"age_s_{m}": ~frame[f"age_s_{m}"].between(m * 60, m * 60 + 3900)
        for m in CUTOFFS
    }
    if invalid(**stale, observations=~np.isfinite(frame).all(axis=1)):
        return
    return frame


def render(directory):
    import nbformat
    from nbclient import NotebookClient

    notebook = nbformat.read(NOTEBOOK, as_version=4)
    client = NotebookClient(notebook, timeout=120, record_timing=False)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    client.execute(cwd=str(directory.resolve()), env=env, transport_encryption="auto")
    notebooks = directory / "notebooks"
    notebooks.mkdir()
    nbformat.write(notebook, notebooks / NOTEBOOK.name)


def run(panel_path, target):
    target = target.resolve()
    if invalid(output=in_source_tree(target)):
        return False
    panel = read_panel(panel_path)
    if panel is None:
        return False
    cfg = json.loads(CONFIG.read_text())
    record = {
        "device": "cpu",
        "paths_per_prior": cfg["martingale"]["paths"],
        "information": cfg["martingale"]["information"],
        "elections_per_path": cfg["polls"]["elections"],
        "python": platform.python_version(),
        "panel_sha256": digest(panel_path),
        "config_sha256": digest(CONFIG),
        "packages": {
            k: version(k) for k in ["numpy", "scipy", "pandas", "matplotlib", "statsmodels"]
        },
    }
    target.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target) as tmp:
        staged = Path(tmp)
        results = staged / "results"
        results.mkdir()
        if not (
            pricing(cfg["martingale"], results)
            and simulate(cfg["polls"], results)
            and empirical(panel, cfg["regression"], results)
        ):
            return False
        (results / "run.json").write_text(json.dumps(record, indent=2) + "\n")
        render(staged)
        publish(staged, target)
    return True


# Comparison with reference tables
def matches(a, b):
    if len(a) != len(b) or not a.dtypes.equals(b.dtypes):
        return False
    numeric = a.select_dtypes(include="number").columns
    labels = a.columns.difference(numeric)
    return a[labels].equals(b[labels]) and np.allclose(
        a[numeric], b[numeric], atol=1e-10, rtol=1e-8, equal_nan=True
    )


def compare(root):
    reference = ROOT / "results"
    observed = root / "results"
    if invalid(reference=reference == observed.resolve()):
        return False
    same = True
    for name in TABLES:
        saved = reference / f"{name}.csv"
        path = observed / saved.name
        if name == "baseline_paths" and not path.is_file():
            path = path.with_suffix(".csv.gz")
        if saved.is_file() and path.is_file() and matches(pd.read_csv(saved), pd.read_csv(path)):
            continue
        print(saved.name)
        same = False
    return same


# Download source data and rebuild the panel
def fetch(cache, name, url, staged):
    path = cache / name
    if path.exists():
        return path
    with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as reply:
        path = staged / name
        path.write_bytes(reply.read())
    return path


def french(path):
    ff = pd.read_csv(path, skiprows=4, index_col=0)
    ff = ff.loc[ff.index.astype(str).str.fullmatch(r"\d{8}")].copy()
    ff.index = pd.to_datetime(ff.index.astype(str), format="%Y%m%d")
    return ff[FF + ["RF"]].astype(float) / 100


def trading_day(seconds):
    time = pd.to_datetime(seconds, unit="s", utc=True)
    return time.tz_convert("America/New_York").tz_localize(None).normalize()


def etf_inputs(path):
    r = json.loads(path.read_bytes())["chart"]["result"][0]
    dates = trading_day(r["timestamp"])
    symbol = r["meta"]["symbol"]
    prices = pd.Series(r["indicators"]["quote"][0]["close"], index=dates, name=symbol)
    cash = pd.Series(0.0, index=dates, name=symbol)
    for event in r["events"]["dividends"].values():
        cash.at[trading_day(event["date"])] += event["amount"]
    return prices, cash


def build(cache, staged):
    import exchange_calendars as xc
    import pyreadr

    raw_dir = staged / "raw"
    raw_dir.mkdir()
    market = fetch(cache / "raw", "pm.rda", PM, raw_dir)
    if invalid(archive=digest(market) != PM_SHA):
        return
    close = xc.get_calendar("XNYS").schedule.loc["2024-06-03":"2024-11-05", "close"]
    pm = pyreadr.read_r(str(market))["polymarket2024"]
    pm.time = pd.to_datetime(pm.time, utc=True).astype(close.dtype)

    windows = []
    for m in CUTOFFS:
        aligned = align(close, pm, m)
        if aligned is None:
            return
        windows.append(aligned)

    urls = {"ff.zip": FF_URL, **{s: YAHOO.format(s) for s in ETF}}
    raw = {name: fetch(cache / "raw", name, url, raw_dir) for name, url in urls.items()}
    ff = french(raw["ff.zip"]).reindex(close.index)
    quotes, dividends = zip(*(etf_inputs(raw[s]) for s in ETF))
    prices = pd.concat(quotes, axis=1).reindex(close.index)
    cash = pd.concat(dividends, axis=1).reindex(close.index)
    if invalid(
        asset=prices.columns != ETF,
        prices=~(prices > 0).all(axis=1),
        factors=~(ff.abs() < 0.5).all(axis=1),
    ):
        return
    returns = prices / (prices.shift() - cash) - 1
    excess = returns.sub(ff.RF, axis=0)
    controls = ff[FF] - ff[FF].iloc[1:].mean()
    panel = pd.concat([controls, excess, *windows], axis=1).iloc[1:]
    if invalid(sessions=len(panel) != 108, observations=~np.isfinite(panel).all(axis=1)):
        return
    raw_hashes = {"pm.rda": PM_SHA, **{k: digest(v) for k, v in raw.items()}}
    (raw_dir / "sources.json").write_text(json.dumps(raw_hashes, indent=2) + "\n")

    hashes = {"pm.rda": PM_SHA}
    for name, frame in [("FF3_RF", ff), ("close", prices), ("dividends", cash)]:
        hashes[name] = sha256(frame.to_csv(lineterminator="\n").encode()).hexdigest()
    return panel, hashes


def rebuild(cache):
    cache = cache.resolve()
    if invalid(cache=in_source_tree(cache) or cache == REFERENCE.parent):
        return False
    cache.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=cache) as tmp:
        staged = Path(tmp)
        result = build(cache, staged)
        if result is None:
            return False
        panel, hashes = result
        panel.to_csv(staged / "derived.csv", index_label="date", lineterminator="\n")
        hashes["derived.csv"] = digest(staged / "derived.csv")
        (staged / "sources.json").write_text(json.dumps(hashes, indent=2) + "\n")
        publish(staged, cache)
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run the CPU experiments, compare results or rebuild the input panel."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--panel", type=Path, help="input panel for a new run")
    mode.add_argument(
        "--compare", action="store_true", help="check an existing run against results/"
    )
    mode.add_argument("--fetch", action="store_true", help="rebuild the panel from source data")
    parser.add_argument(
        "--out", type=Path, help="output directory under runs/ or outside the repository"
    )
    args = parser.parse_args(argv)

    if args.fetch:
        return rebuild(args.out or RUNS / "sources")

    target = args.out or RUNS / "latest"

    if args.compare:
        return compare(target)

    if args.panel is None and not PANEL.exists():
        if not rebuild(PANEL.parent):
            return False

    return run(args.panel or PANEL, target)


if __name__ == "__main__":
    success = main()
    if success:
        print("All tasks completed successfully.")
    sys.exit(not success)