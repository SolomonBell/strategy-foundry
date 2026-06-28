# Phase 3B: LEAN Local Integration Plan

**Status:** Design — no code written yet  
**Prerequisite:** Phase 3A complete (BacktestEngine abstraction, BacktestRegistry, BacktestExecutionResult)  
**Scope:** Local LEAN backtesting only. No QuantConnect cloud, no live trading, no paper trading.

---

## Table of Contents

1. [Why LEAN](#1-why-lean)
2. [Local Setup Requirements](#2-local-setup-requirements)
3. [CLI Command Design](#3-cli-command-design)
4. [Generated LEAN Project Layout](#4-generated-lean-project-layout)
5. [StrategyIR → LEAN Algorithm Mapping](#5-strategyir--lean-algorithm-mapping)
6. [Expected Artifacts and Results](#6-expected-artifacts-and-results)
7. [Risks and Mitigations](#7-risks-and-mitigations)
8. [Implementation Checklist](#8-implementation-checklist)

---

## 1. Why LEAN

### Decision

LEAN (QuantConnect's open-source backtesting engine) is the first execution engine target for Phase 3B. It is not the only future engine — Backtrader and vectorbt remain on the roadmap — but it is the right starting point.

### Comparison

| Criterion | LEAN (local) | Backtrader | vectorbt |
|---|---|---|---|
| **Order simulation quality** | Institutional-grade. Handles slippage models, fill models, brokerage models. | Good. Fill models configurable. | None. Signal-to-return only, no order book. |
| **Indicator library** | 200+ built-in (SMA, EMA, RSI, Bollinger, etc.). | Requires manual implementation or `bt` library. | NumPy/Pandas manually or `vbt.indicators`. |
| **Data format** | LEAN CSV zip format. Free daily equity data via QuantConnect data library. | CSV (any format via `DataFeed`). | Pandas DataFrame passed in directly. |
| **Algorithm API** | `QCAlgorithm` base class. `Initialize()` + `OnData()` pattern. Direct mapping to our IR. | `Strategy` class with `next()`. Less structured. | Function-style or class-style; hard to map event-driven logic. |
| **Local execution** | Docker via `lean-cli`. Reproducible environment. | Pure Python, no Docker needed. | Pure Python. |
| **QuantConnect cloud path** | Zero code changes required. Local LEAN is identical to cloud LEAN. | No path to QuantConnect. | No path to QuantConnect. |
| **Production use** | Used by 250k+ researchers. Actively maintained. | Maintained but slower-moving. | Active, but research-only by design. |
| **IR mapping fit** | `SignalIR.lookback` maps directly to `self.SMA(symbol, lookback)`. `position_sizing_type` maps to `SetHoldings`. Date ranges map to `SetStartDate/SetEndDate`. | Partial fit. | Poor fit — condition-based entry/exit doesn't translate to vectorbt's array model. |

### Rationale

- The `python_template` skeleton's five methods (`initialize`, `should_enter`, `should_exit`, `size_position`, `apply_risk_management`) were designed with LEAN's `Initialize` / `OnData` lifecycle in mind. A `LEANGenerator` fills those stubs in with real LEAN API calls.
- LEAN's cloud path means that a strategy which passes local backtesting can be run on QuantConnect's infrastructure without code changes — only the data pipeline changes.
- Backtrader is better suited for Phase 3C (a second engine target) because it requires no Docker, which makes unit testing easier. vectorbt is better for parameter sweeps (Phase 5) rather than single-strategy backtesting.

---

## 2. Local Setup Requirements

### 2.1 System Prerequisites

| Requirement | Notes |
|---|---|
| Docker Desktop | Must be running before any backtest. LEAN engine runs inside a Docker container. Minimum Docker Desktop 4.x. |
| `lean-cli` Python package | Install via `pip install lean` or `pipx install lean`. Wraps Docker image pulls and project management. |
| Python 3.8+ (host) | For Strategy Foundry itself. The LEAN Docker image runs its own Python independently. |
| ~8 GB disk | LEAN Docker image is ~4 GB. Data zips add more. |
| ARM Mac note | LEAN's Docker images have supported Apple Silicon (`linux/arm64`) since engine version 2.5+. Verify with `docker pull quantconnect/lean:latest`. |

### 2.2 One-Time Setup

```bash
# Install lean-cli (once, globally or in venv)
pip install lean

# Authenticate with QuantConnect (optional for local-only runs, required for cloud data sync)
lean login

# Pull the LEAN Docker image
lean engine update

# Verify installation
lean --version
docker image ls quantconnect/lean
```

Strategy Foundry will detect lean-cli at runtime via `shutil.which("lean")` and raise a clear error if it is absent.

### 2.3 Data

LEAN requires market data in its own zip format:

```
data/
  equity/
    usa/
      daily/
        spy.zip        ← OHLCV CSV inside a zip, LEAN-formatted
      factor_files/
        spy.csv        ← split/dividend adjustment factors
      map_files/
        spy.csv        ← ticker history (for symbol changes)
```

For Phase 3B, data is out of scope as executable content — but the integration plan must account for it. Three options:

| Option | Pros | Cons |
|---|---|---|
| **QuantConnect data library** (`lean data download --ticker SPY`) | Free daily equity data, 20+ years. One command. | Requires `lean login`. Files are ~80 MB/ticker for full history. |
| **Manual CSV conversion** | No QuantConnect account needed. | Requires writing a LEAN-format data writer. Non-trivial. |
| **Bundled test data** | Reproducible. No network. | Only covers short date ranges. Not useful for real strategy evaluation. |

**Phase 3B will use the QuantConnect data library.** Data download becomes an explicit prerequisite step surfaced in the CLI output before attempting a backtest. The `lean data download` command will be documented and optionally wrapped.

---

## 3. CLI Command Design

### 3.1 New command: `backtest`

```bash
python -m src.cli backtest <spec_path> [options]
```

| Option | Default | Description |
|---|---|---|
| `--engine` | `lean` | Which BacktestEngine to use. Must be registered and executable. |
| `--period` | `in-sample` | `in-sample`, `out-of-sample`, or `full`. Determines which date range from the IR to run. |
| `--output` | `results/<spec-name>/` | Directory where LEAN project and results are written. |
| `--lean-project-dir` | `generated/lean/<spec-name>/` | Where the generated LEAN project lives. Auto-created if absent. |
| `--no-generate` | false | Skip code generation; use existing `main.py` in `--lean-project-dir`. |
| `--data-dir` | `data/` | Path to LEAN-formatted market data. |

Example invocations:

```bash
# Full default run: generate LEAN code, run in-sample backtest, save results
python -m src.cli backtest examples/specs/spy_momentum_demo.json --engine lean

# Out-of-sample validation run
python -m src.cli backtest examples/specs/spy_momentum_demo.json --engine lean --period out-of-sample

# Re-run without regenerating code (e.g., after manual edits to main.py)
python -m src.cli backtest examples/specs/spy_momentum_demo.json --engine lean --no-generate

# Custom paths
python -m src.cli backtest specs/my_spec.json \
    --engine lean \
    --lean-project-dir generated/lean/my-strategy/ \
    --output results/my-strategy/run-001/ \
    --data-dir /external/lean-data/
```

### 3.2 Updated command: `generate-code --target lean`

The existing `generate-code` command gains a new `--target lean` option backed by `LEANGenerator`:

```bash
python -m src.cli generate-code examples/specs/spy_momentum_demo.json --target lean
# (prints QCAlgorithm Python source to stdout)

python -m src.cli generate-code examples/specs/spy_momentum_demo.json \
    --target lean \
    --output generated/lean/spy-momentum-demo-v1/main.py
# Generated: generated/lean/spy-momentum-demo-v1/main.py  (3842 chars, target=lean)
```

### 3.3 Updated command: `backtest-engines`

Once `LEANEngine` is registered, `backtest-engines` will show:

```
Available backtest engines (2):

  lean                     [executable — requires lean-cli + Docker]
  python_template          [non-executable — connect to a backtesting engine to run]

To integrate an execution engine, see docs/roadmap.md (Phase 3B and beyond).
```

### 3.4 Internal subprocess call

`LEANEngine.run()` will call lean-cli via subprocess:

```bash
lean backtest "<project-name>" \
    --project "<lean-project-dir>" \
    --output "<output-dir>" \
    --config "<lean-project-dir>/config.json"
```

stdout and stderr are captured and stored verbatim in `BacktestExecutionResult.stdout` / `.stderr`. The subprocess exit code determines whether `status` is `COMPLETED` or `FAILED`.

---

## 4. Generated LEAN Project Layout

Each spec gets its own LEAN project directory. `LEANEngine.prepare()` creates this structure before calling `lean backtest`.

```
generated/
  lean/
    spy-momentum-demo-v1/            ← one directory per spec name
      main.py                        ← QCAlgorithm subclass (from LEANGenerator)
      config.json                    ← LEAN project config (auto-generated)
      foundry_metadata.json          ← spec_id, compiled_at, generated_at, ir_hash
      data/  (symlink or copy)       ← points to the shared data/ directory
```

### 4.1 `main.py` (generated by `LEANGenerator`)

A complete, runnable `QCAlgorithm` subclass. Unlike the `python_template` skeleton (which raises `NotImplementedError`), this file contains real LEAN API calls derived from the IR. See Section 5 for the full mapping.

### 4.2 `config.json` (auto-generated by `LEANEngine.prepare()`)

LEAN's project config. Generated fresh from the IR on each `prepare()` call.

```json
{
  "algorithm-language": "Python",
  "parameters": {},
  "description": "Generated by Strategy Foundry from spec: spy-momentum-demo-v1",
  "lean-engine-version": "latest",
  "algorithm-type-name": "SpyMomentumDemoV1Algorithm",
  "algorithm-location": "main.py"
}
```

The `algorithm-type-name` matches the class name in `main.py`, derived from the spec name via the same `_to_class_name()` helper used by `PythonTemplateGenerator` (but with `Algorithm` suffix instead of `Strategy`).

### 4.3 `foundry_metadata.json` (written by `LEANEngine.prepare()`)

Provenance record linking the LEAN project back to its source artifacts. Stored alongside `main.py` so a developer inspecting the project folder can trace it back to the experiment.

```json
{
  "spec_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "spec_name": "spy-momentum-demo-v1",
  "hypothesis_id": "d4e5f6a7-b8c9-1234-abcd-ef0123456789",
  "compiled_at": "2026-06-27T12:00:00+00:00",
  "generated_at": "2026-06-27T12:01:00+00:00",
  "ir_hash": "sha256:<hash of ir.to_dict() serialized>",
  "target": "lean",
  "engine": "lean",
  "period": "in-sample"
}
```

### 4.4 Results directory

`lean backtest` writes results into a timestamped subfolder. `LEANEngine.collect_results()` scans this directory to find the output:

```
results/
  spy-momentum-demo-v1/
    20260627-120100/                 ← ISO timestamp of the run
      backtests/
        2026-06-27_12-01-00/
          spy-momentum-demo-v1-backtest.json       ← full LEAN results JSON
          spy-momentum-demo-v1-order-events.json   ← per-trade records
          spy-momentum-demo-v1-order-events.csv
      foundry_result.json            ← BacktestExecutionResult.to_dict() written by collect_results()
```

---

## 5. StrategyIR → LEAN Algorithm Mapping

`LEANGenerator` translates each IR field into deterministic LEAN Python code. The table below is the complete mapping contract that `LEANGenerator` must implement.

### 5.1 Field mapping table

| IR Field | LEAN API call | Notes |
|---|---|---|
| `in_sample_start` | `self.SetStartDate(year, month, day)` | Phase 3B only runs in-sample. OOS is a separate invocation. |
| `in_sample_end` | `self.SetEndDate(year, month, day)` | |
| `symbols[i]` | `self.AddEquity("SPY", Resolution.Daily)` | One call per symbol. Resolution derived from `frequency`. |
| `benchmark` | `self.SetBenchmark("SPY")` | |
| `signals[i].name` / `.lookback` | `self.{name} = self.SMA("{symbol}", {lookback}, Resolution.Daily)` | Only SMA supported in Phase 3B. RSI, EMA, Bollinger in later phases. |
| `max_position_pct` | `self.SetHoldings("{symbol}", {pct})` | Called inside `OnData` when entry fires. |
| `risk_management.stop_loss_pct` | Stop market order: `self.StopMarketOrder("{symbol}", -qty, stop_price)` | Implemented in `OnData` as a price check. |
| `risk_management.max_drawdown_cutoff` | Portfolio-level drawdown check in `OnData`. Liquidate all if breached. | |
| `entry_conditions` | Embedded as comments in `OnData`. Logic stubs reference signal objects. | Conditions are prose; exact logic requires human review before running. |
| `exit_conditions` | Same pattern as entry. | |
| `position_sizing_type == "full_position"` | `self.SetHoldings("{symbol}", 1.0)` | |
| `position_sizing_type == "equal_weight"` | `self.SetHoldings("{symbol}", 1.0 / len(symbols))` per symbol | |
| `position_sizing_type == "fractional"` | `self.SetHoldings("{symbol}", {max_position_pct})` | |

### 5.2 Generated algorithm structure

```python
# generated/lean/spy-momentum-demo-v1/main.py
#
# strategy_name: spy-momentum-demo-v1
# spec_id:       a1b2c3d4-e5f6-7890-abcd-ef1234567890
# generated_by:  Strategy Foundry LEANGenerator
# NOTE:  Entry/exit condition comments are derived from spec prose.
#        Review logic before running a real backtest.

from AlgorithmImports import *


class SpyMomentumDemoV1Algorithm(QCAlgorithm):

    def Initialize(self):
        # Date range: in-sample
        self.SetStartDate(2015, 1, 5)
        self.SetEndDate(2022, 12, 30)
        self.SetCash(100000)

        # Universe
        self.spy = self.AddEquity("SPY", Resolution.Daily)
        self.SetBenchmark("SPY")

        # Signals
        self.sma_50 = self.SMA("SPY", 50, Resolution.Daily)
        self.sma_200 = self.SMA("SPY", 200, Resolution.Daily)

        # Risk
        self.stop_loss_pct = -0.12
        self.entry_price = None

    def OnData(self, data: Slice):
        if not (self.sma_50.IsReady and self.sma_200.IsReady):
            return

        # Entry condition 1: Go long SPY when the 50-day SMA crosses above the 200-day SMA
        # Entry condition 2: Evaluate at market close; execute at next open
        golden_cross = (
            self.sma_50.Current.Value > self.sma_200.Current.Value
        )

        # Exit condition 1: Exit long when the 50-day SMA crosses below the 200-day SMA
        # Exit condition 2: Evaluate at market close; execute at next open
        death_cross = (
            self.sma_50.Current.Value < self.sma_200.Current.Value
        )

        if not self.Portfolio.Invested and golden_cross:
            self.SetHoldings("SPY", 1.0)
            self.entry_price = self.Securities["SPY"].Price

        elif self.Portfolio.Invested and death_cross:
            self.Liquidate("SPY")
            self.entry_price = None

        # Stop-loss: -12.0%
        if self.Portfolio.Invested and self.entry_price is not None:
            current_price = self.Securities["SPY"].Price
            if (current_price - self.entry_price) / self.entry_price < self.stop_loss_pct:
                self.Liquidate("SPY")
                self.entry_price = None
```

### 5.3 Condition translation approach

Entry and exit conditions are prose strings split from the IR (e.g., `"Go long SPY when the 50-day SMA crosses above the 200-day SMA"`). `LEANGenerator` cannot parse arbitrary prose into runnable logic. The approach for Phase 3B:

1. Embed the prose conditions verbatim as inline comments.
2. Generate a canonical logic stub based on the signal names and `position_sizing_type`.
3. For the SMA crossover pattern specifically, detect signal names matching `sma_*` and generate the golden-cross / death-cross comparison automatically.
4. For unrecognized signal patterns, emit a `# TODO: implement entry logic` comment and a `pass` statement.

This means Phase 3B produces runnable code for SMA-based strategies (the primary demo case) and stubs for other signal types. Future phases extend the pattern matching.

---

## 6. Expected Artifacts and Results

### 6.1 LEAN output files

After `lean backtest` completes, the output directory contains:

| File | Contents |
|---|---|
| `<name>-backtest.json` | Full backtest results. ~300 KB for a 10-year daily backtest. |
| `<name>-order-events.json` | Per-trade records: time, symbol, direction, quantity, fill price, fee. |
| `<name>-order-events.csv` | Same data in CSV format. |

The `*-backtest.json` file has this top-level structure (relevant fields):

```json
{
  "RollingWindow": { ... },
  "TotalPerformance": {
    "PortfolioStatistics": {
      "AverageWinRate": 0.0,
      "AverageLossRate": 0.0,
      "ProfitLossRatio": 0.0,
      "WinRate": 0.576,
      "LossRate": 0.424,
      "Expectancy": 0.182,
      "CompoundingAnnualReturn": 0.088,
      "Drawdown": 0.248,
      "TotalNetProfit": 1.87,
      "SharpeRatio": 0.81,
      "SortinoRatio": 1.12,
      "ProbabilisticSharpeRatio": 0.63,
      "Alpha": 0.029,
      "Beta": 0.71
    },
    "TradeStatistics": {
      "TotalNumberOfTrades": 20,
      "NumberOfWinningTrades": 11,
      "NumberOfLosingTrades": 9,
      "AverageTradeDuration": "00:150:00:00",
      "MaximumClosedTradeDrawdown": -0.124
    }
  },
  "Charts": { "Strategy Equity": { ... } }
}
```

### 6.2 Mapping to BacktestExecutionResult

`LEANEngine.collect_results()` reads `*-backtest.json` and populates `BacktestExecutionResult` as follows:

```
BacktestExecutionResult
  engine_name       = "lean"
  strategy_name     = ir.spec_name
  status            = COMPLETED  (or FAILED if subprocess exit code != 0)
  start_time        = datetime LEANEngine.run() was called
  end_time          = datetime subprocess returned
  stdout            = full captured stdout from lean backtest
  stderr            = full captured stderr
  artifacts = {
    "backtest_json":    "<output-dir>/backtests/<ts>/<name>-backtest.json",
    "order_events_json":"<output-dir>/backtests/<ts>/<name>-order-events.json",
    "order_events_csv": "<output-dir>/backtests/<ts>/<name>-order-events.csv",
    "lean_project":     "<lean-project-dir>/",
  }
  metrics = {
    "compounding_annual_return": TotalPerformance.PortfolioStatistics.CompoundingAnnualReturn,
    "sharpe_ratio":              TotalPerformance.PortfolioStatistics.SharpeRatio,
    "sortino_ratio":             TotalPerformance.PortfolioStatistics.SortinoRatio,
    "drawdown":                  TotalPerformance.PortfolioStatistics.Drawdown,
    "win_rate":                  TotalPerformance.PortfolioStatistics.WinRate,
    "total_net_profit":          TotalPerformance.PortfolioStatistics.TotalNetProfit,
    "alpha":                     TotalPerformance.PortfolioStatistics.Alpha,
    "beta":                      TotalPerformance.PortfolioStatistics.Beta,
    "num_trades":                TotalPerformance.TradeStatistics.TotalNumberOfTrades,
    "probabilistic_sharpe":      TotalPerformance.PortfolioStatistics.ProbabilisticSharpeRatio,
  }
  warnings = []   ← populated from LEAN warning messages in stdout
  errors   = []   ← populated from subprocess stderr or lean error JSON
```

The `foundry_result.json` written to the results directory is `BacktestExecutionResult.to_dict()` — it becomes an experiment artifact that can be attached to an `Experiment` via `ExperimentManager.attach_backtest_result()`.

---

## 7. Risks and Mitigations

### Risk 1: Docker unavailable

**Description:** LEAN requires Docker Desktop to be running. The `lean backtest` command will hang or fail with a cryptic error if Docker is not running.

**Mitigation:**
- `LEANEngine.prepare()` checks for Docker availability before calling lean-cli. Detection method: `subprocess.run(["docker", "info"], capture_output=True, timeout=5)`. Non-zero exit or timeout → raise `EngineNotReadyError("Docker is not running. Start Docker Desktop and retry.")`.
- Add a preflight check to the `backtest` CLI command that surfaces this error before generating code.

### Risk 2: lean-cli not installed

**Description:** `lean-cli` is a separate Python package. If not installed, `shutil.which("lean")` returns `None`.

**Mitigation:**
- `LEANEngine.prepare()` checks with `shutil.which("lean")` first. Absent → raise `EngineNotInstalledError("lean-cli is not installed. Run: pip install lean")`.
- `backtest-engines` output will note the installation status alongside each engine name.
- lean-cli is an optional dependency. It should not be in `requirements.txt`. Add `requirements-lean.txt` with `lean>=1.0` for users who want local backtesting.

### Risk 3: Market data unavailable or wrong format

**Description:** LEAN requires data in its own zip format in `data/equity/usa/daily/`. Raw CSVs from Yahoo Finance or Polygon will not work. `lean data download` requires a QuantConnect login. Missing data produces a LEAN error that is not always clear.

**Mitigation:**
- Before `lean backtest`, check that `data/equity/usa/daily/<ticker>.zip` exists for each symbol in the IR. Missing → raise `DataNotFoundError` with instructions for running `lean data download --ticker <symbol>`.
- Document the exact `lean data download` commands needed for each example spec.
- Provide a small test data fixture (2 years of SPY daily bars in LEAN format) committed to `tests/fixtures/lean-data/` for integration tests, bypassing the data download requirement in CI.

### Risk 4: QuantConnect API key prompts

**Description:** `lean init` and some `lean data` commands prompt interactively for a QuantConnect API key and user ID. This breaks non-interactive use.

**Mitigation:**
- LEAN CLI supports a `--credentials` flag and reads from `~/.lean/credentials.json`. Strategy Foundry will never call `lean init` (we generate `config.json` ourselves) and will document how to create `credentials.json` manually for data download.
- Local backtesting itself does not require a QuantConnect account — only the data download step does. The distinction must be clearly documented.

### Risk 5: Generated code compile/runtime failures

**Description:** The LEAN Docker runtime uses its own Python environment. Third-party imports that would work on the host (`pandas`, `numpy`) may or may not be available inside the container. LEAN's `from AlgorithmImports import *` provides most indicators and types, but anything outside that import will fail at runtime inside Docker.

**Mitigation:**
- `LEANGenerator` must only emit code using symbols from `AlgorithmImports`. Maintain an explicit allowlist of safe LEAN API calls.
- Add a pre-run syntax check: parse the generated `main.py` with `ast.parse()` (already done for `python_template`). Extend with a LEAN-specific linter that flags forbidden imports.
- When `lean backtest` fails, `LEANEngine.collect_results()` parses the error from stderr and surfaces the relevant line in the `errors` list rather than returning the raw LEAN output.

### Risk 6: LEAN results JSON schema changes

**Description:** LEAN's output JSON schema (`TotalPerformance.PortfolioStatistics.*`) has changed between engine versions. Pinning to a specific engine version avoids surprises.

**Mitigation:**
- Pin the LEAN engine version in `config.json`: `"lean-engine-version": "2"` (major version). Avoid `"latest"` in production runs.
- The LEAN results parser (`src/backtesting/lean_results.py`) handles missing keys gracefully: unknown keys produce a warning in `BacktestExecutionResult.warnings`, not an exception.
- Version the parser alongside the engine version so both can be updated together.

### Risk 7: Apple Silicon / ARM compatibility

**Description:** LEAN Docker images were `amd64`-only until late 2024. ARM Macs running Intel Docker images via Rosetta 2 may see slow startup or platform warnings.

**Mitigation:**
- Test against `quantconnect/lean:latest` on both `linux/amd64` and `linux/arm64` before Phase 3B is declared complete.
- Add a preflight architecture check in `LEANEngine.prepare()`. If the host is ARM and the image does not support it, emit a warning (not an error) and note the expected performance impact.

### Risk 8: Execution time

**Description:** A 10-year daily backtest in Docker takes 30–90 seconds wall time, including Docker startup. This makes interactive development slow.

**Mitigation:**
- Phase 3B is single-strategy only — no run queues. Acceptable for now.
- Document the expected runtime in the CLI output: `Running backtest (this may take 60-90 seconds)…`
- For CI testing, use the bundled test data fixture (2 years of data) to keep test runs under 30 seconds.

---

## 8. Implementation Checklist

Tasks are ordered by dependency. Each is a self-contained unit of work.

### Foundation

- [ ] **8.1** Create `requirements-lean.txt` with `lean>=1.0` as an optional dependency file. Add a comment explaining it is not in `requirements.txt` by design.
- [ ] **8.2** Create `src/backtesting/exceptions.py` with three exception types: `EngineNotInstalledError`, `EngineNotReadyError`, `DataNotFoundError`. All inherit from a base `BacktestEngineError(Exception)`. No code in `base.py` or `registry.py` raises these yet — they are defined here for LEANEngine to use.

### LEANGenerator

- [ ] **8.3** Create `src/generators/lean.py` implementing `LEANGenerator(BaseGenerator)` with `target_name = "lean"`.
  - `generate(ir)` emits a complete `QCAlgorithm` subclass from the IR field mapping in Section 5.
  - Class name: `_to_class_name(ir.spec_name)` with `"Algorithm"` suffix (not `"Strategy"`).
  - SMA signals (`sma_*` names) get real `self.SMA(symbol, lookback)` calls. All other signal names get `# TODO` stubs.
  - Entry/exit conditions are embedded verbatim as inline comments above the generated logic.
  - `_collect_warnings(ir)`: warn if any signal name is not `sma_*` (stub logic generated), warn if no stop-loss defined.
- [ ] **8.4** Register `"lean": LEANGenerator` in `src/generators/__init__.py`.
- [ ] **8.5** Add tests in `tests/test_lean_generator.py` covering: class name format, `Initialize()` date/symbol/benchmark/signal output, `OnData()` contains signal variable names, `ast.parse()` passes, stop-loss block present when stop defined, warnings for non-SMA signals.
- [ ] **8.6** Run `ruff check src tests` and `pytest`. All tests must pass before proceeding.

### LEAN Project Builder

- [ ] **8.7** Create `src/backtesting/lean_project.py` with a `build_lean_project(ir, gc, project_dir, period)` function.
  - Writes `main.py` (the `gc.code` string), `config.json`, and `foundry_metadata.json` to `project_dir`.
  - `period` is `"in-sample"`, `"out-of-sample"`, or `"full"` — controls which date range is embedded in `config.json`.
  - Creates `project_dir` if it does not exist (`Path.mkdir(parents=True, exist_ok=True)`).
  - Returns the path to the created project directory.
  - Pure function — no subprocess calls, no Docker.

### LEAN Results Parser

- [ ] **8.8** Create `src/backtesting/lean_results.py` with a `parse_lean_results(output_dir, ir, start_time, end_time, stdout, stderr)` function.
  - Scans `output_dir` for `*-backtest.json` (most recent if multiple).
  - Extracts metrics from `TotalPerformance.PortfolioStatistics` and `TotalPerformance.TradeStatistics` per the mapping in Section 6.2.
  - Missing keys → add to `warnings`, not `errors`.
  - Returns a `BacktestExecutionResult`.

### LEANEngine

- [ ] **8.9** Create `src/backtesting/engines/lean.py` implementing `LEANEngine(BacktestEngine)`.
  - `engine_name = "lean"`, `is_executable = True`.
  - `prepare(ir, gc)`: preflight check (Docker, lean-cli, data files), call `build_lean_project()`, store state.
  - `run()`: call `lean backtest` via `subprocess.run(...)` with `capture_output=True`. Record `start_time` before and `end_time` after. Store subprocess result.
  - `collect_results()`: call `parse_lean_results()` with captured stdout/stderr. Write `foundry_result.json` to the output directory.
  - `cleanup()`: no-op for now (LEAN project files are kept for inspection).
- [ ] **8.10** Create `src/backtesting/engines/__init__.py` (empty, marks it as a package).
- [ ] **8.11** Register `"lean": LEANEngine` in `src/backtesting/registry.py` (inside `_BUILTIN_ENGINES`). Update `backtest-engines` output accordingly.

### CLI

- [ ] **8.12** Add the `backtest` subcommand to `build_parser()` in `src/cli.py` with all options from Section 3.1.
- [ ] **8.13** Implement `cmd_backtest(args)` in `src/cli.py`.
  - Load spec → compile → get generator → generate code → build project → get engine → prepare → run → collect_results → cleanup.
  - Print a summary on success (engine, strategy name, status, key metrics, artifact paths).
  - On failure: print `errors` list and `stderr` excerpt, exit code 1.

### Tests

- [ ] **8.14** Add `tests/test_lean_project.py` covering `build_lean_project()`: creates expected files, `main.py` contains the spec name, `config.json` is valid JSON with correct `algorithm-type-name`, `foundry_metadata.json` contains `spec_id`.
- [ ] **8.15** Add `tests/test_lean_results.py` covering `parse_lean_results()` with a fixture JSON file. Test metric extraction, missing-key warning behavior, and full `BacktestExecutionResult` roundtrip.
- [ ] **8.16** Add mock-based tests for `LEANEngine` in `tests/test_lean_engine.py`. Mock `subprocess.run` to avoid Docker dependency in unit tests. Test preflight failure modes (no Docker, no lean-cli, missing data) separately.
- [ ] **8.17** Add CLI tests for `backtest` command in `tests/test_backtesting_base.py` or a new `tests/test_lean_cli.py`. Use the mock engine (override the registry) to avoid Docker in CI.
- [ ] **8.18** (Optional) Write an integration smoke test in `tests/integration/test_lean_integration.py` marked with `@pytest.mark.integration`. This test actually calls Docker and requires the lean test data fixture. Skip by default (`pytest -m "not integration"`).

### Documentation

- [ ] **8.19** Add `tests/fixtures/lean-data/` with 2 years of SPY daily OHLCV in LEAN zip format for integration tests. Add to `.gitignore` if > 1 MB.
- [ ] **8.20** Update `README.md`: add `backtest` CLI example, update the pipeline diagram to show `LEANEngine`, add LEAN local setup prerequisites to Getting Started.
- [ ] **8.21** Update `docs/roadmap.md`: mark Phase 3A complete, describe Phase 3B deliverables accurately.
- [ ] **8.22** Run full `pytest` suite and `ruff check src tests`. All tests pass. Document final test count.

---

## Appendix: LEAN Algorithm API Quick Reference

Methods used in generated code. All come from `from AlgorithmImports import *`.

| Method | Purpose |
|---|---|
| `self.SetStartDate(y, m, d)` | Start of backtest date range |
| `self.SetEndDate(y, m, d)` | End of backtest date range |
| `self.SetCash(amount)` | Starting portfolio value |
| `self.AddEquity(ticker, resolution)` | Subscribe to a symbol |
| `self.SetBenchmark(ticker)` | Set comparison benchmark |
| `self.SMA(ticker, period, resolution)` | Simple Moving Average indicator |
| `self.EMA(ticker, period, resolution)` | Exponential Moving Average |
| `self.RSI(ticker, period, resolution)` | Relative Strength Index |
| `self.SetHoldings(ticker, pct)` | Set target portfolio weight |
| `self.Liquidate(ticker)` | Close a position |
| `self.StopMarketOrder(ticker, qty, price)` | Stop market order |
| `self.Portfolio.Invested` | True if any position is open |
| `self.Portfolio[ticker].Quantity` | Current position size |
| `self.Securities[ticker].Price` | Current market price |
| `indicator.IsReady` | True once lookback is satisfied |
| `indicator.Current.Value` | Current indicator value |
| `Resolution.Daily` | Daily bar resolution constant |

> **Note:** All LEAN API calls above are from AlgorithmImports and do not require any additional imports in the generated file. Importing third-party packages (pandas, numpy, etc.) inside a LEAN algorithm is unsupported in the local lean-cli Docker environment.
