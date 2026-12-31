"""Run LEAN in a private build directory and reconcile every daily mark and fill."""

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import pandas as pd

from src.data import DataCache, MarketDataRequest
from src.data.lean_converter import write_lean_daily_zip
from src.data.prices import prepare_daily

from .portfolio import Rule, target

SYMBOLS = ("QQQ", "TLT", "GLD", "IWM")
ROOT = "https://raw.githubusercontent.com/QuantConnect/Lean/ea76fb1daa8687c7ea61be6a4dbef8e83d1b4827/Data/"
FILES = {
    "alternative/interest-rate/usa/interest-rate.csv": "1d0e6f2ab20e61a4330e8a38735bc73cde4034e7293a45d23b5ebdc6467f7899",
    "market-hours/market-hours.json": "271d86f4f0fa04504af72facad9c57cc00adc4d2586dd3c134d453473271a1af",
    "symbol-properties/symbol-properties-database.csv": "44dc6576f3e888fed52187a10484af2dafe630d0f11f50f01ea6aa40861a8c9e",
}


def reference(frame, style):
    # Match LEAN's 1/10000 price ticks and use integer cash accounting.
    prices = np.rint(frame.to_numpy() * 10000).astype(np.int64)
    shares = np.zeros(len(frame.columns), dtype=np.int64)
    cash = 1000000 * 10000
    rule = Rule(63, 2, 21, style)
    nav = []
    fills = []
    for i, day in enumerate(frame.index.strftime("%Y-%m-%d")):
        if i == len(frame) - 1 or (i >= 64 and (i - 64) % 21 == 0):
            desired = np.zeros_like(shares)
            if i != len(frame) - 1:
                # Submit next-close whole-share orders using yesterday's wealth.
                selected = target(prices, i, rule) > 0
                desired[selected] = nav[-1][1] * 45 // (100 * prices[i - 1, selected])
            for j, q in enumerate(desired - shares):
                if q:
                    fills.append((day, frame.columns[j], int(q), int(prices[i, j])))
                    cash -= int(q * prices[i, j])
            shares = desired
        nav.append((day, int(cash + shares @ prices[i])))
    return nav, sorted(fills)


def check(path, prices, style):
    if (path / "state.txt").read_text().strip() != "Completed":
        raise ValueError("LEAN did not complete")
    expected, orders = reference(prices, style)
    with (path / "nav.csv").open() as f:
        marks = [(d, round(float(v) * 10000)) for d, v in csv.reader(f)]
    with (path / "fills.csv").open() as f:
        fills = sorted(
            (d, s, float(q), round(float(p) * 10000)) for d, s, q, p in csv.reader(f)
        )
    for name, left, right in [
        ("fills", orders, fills),
        ("account values", expected, marks),
    ]:
        if len(left) != len(right):
            raise ValueError(f"{name}: expected {len(left)}, received {len(right)}")
        for a, b in zip(left, right, strict=True):
            if a != b:
                raise ValueError(f"{name}: first mismatch {a} vs {b}")
    return {
        "style": style,
        "sessions": len(marks),
        "fills": len(fills),
        "ending_equity": marks[-1][1] / 10000,
        "passed": True,
    }


def seed(out, cache):
    for folder in ("map_files", "factor_files"):
        (out / "data/equity/usa" / folder).mkdir(parents=True, exist_ok=True)
    values = {}
    for symbol in SYMBOLS:
        req = MarketDataRequest(symbol, date(2015, 1, 1), date(2026, 12, 29))
        raw = cache.load(req)
        if raw is None:
            raise ValueError(f"Incomplete cache for {symbol}")
        bars = prepare_daily(raw, adjusted=True)
        values[symbol] = bars.close
        write_lean_daily_zip(
            bars, symbol, out / f"data/equity/usa/daily/{symbol.lower()}.zip"
        )
    frame = pd.DataFrame(values)
    (out / "sessions.txt").write_text("\n".join(frame.index.strftime("%Y-%m-%d")))
    return frame


def run(cache):
    source = Path(__file__).with_name("engine")
    with TemporaryDirectory() as tmp:
        build = Path(tmp)
        for name in ("Program.cs", "Replay.csproj"):
            shutil.copy(source / name, build)
        subprocess.run(
            ["dotnet", "build", "-o", "out"], cwd=build, timeout=360, check=True
        )
        out = build / "out"
        shutil.copy(source / "config.json", out)
        for name, digest in FILES.items():
            path = out / "data" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with urlopen(ROOT + name, timeout=60) as response:
                content = response.read()
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f"Metadata mismatch for {name}")
            path.write_bytes(content)
        prices = seed(out, cache)
        for style in ("momentum", "reversal"):
            for name in ("state.txt", "nav.csv", "fills.csv"):
                (out / name).unlink(missing_ok=True)
            (out / "style.txt").write_text(style)
            subprocess.run(["dotnet", "Replay.dll"], cwd=out, timeout=180, check=True)
            print(json.dumps(check(out, prices, style)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    run(DataCache(parser.parse_args().cache_dir))
