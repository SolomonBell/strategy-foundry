"""LeanProjectGenerator — generates a LEAN/QuantConnect algorithm from a StrategyIR.

The generator produces:
  - main.py   A QCAlgorithm subclass with initialize() and on_data() populated
               from the IR's signals, date ranges, symbols, and risk controls.
  - config.json  LEAN project config file (language + description only).
  - strategy_ir.json  Full IR snapshot for traceability.

The generated algorithm is syntactically valid Python and contains real LEAN
API calls, but it will only execute inside LEAN's Docker environment (which
provides AlgorithmImports).  Running main.py standalone will fail with
ModuleNotFoundError — this is expected.

API style: uses the modern snake_case Python API introduced in LEAN 2.0
(e.g. initialize / on_data / set_start_date / set_holdings / liquidate).
Indicator factories (self.SMA, self.EMA) and .NET object properties
(indicator.IsReady, indicator.Current.Value, holding.Invested) remain
PascalCase — they are .NET bindings, not LEAN Python aliases.

SMA crossover logic is generated automatically when signal names match the
pattern sma_<number> (e.g. sma_50, sma_200).  Two SMA signals produce a
golden-cross/death-cross entry/exit.  Other signal types emit TODO stubs.

Stop-loss is noted as a placeholder comment only — full risk management
wiring is planned for the LEANEngine Phase 3B integration.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.compiler.ir import SignalIR, StrategyIR
from src.generators.base import BaseGenerator, GeneratedCode


# ---------------------------------------------------------------------------
# Pure helper functions
# ---------------------------------------------------------------------------


def _to_algorithm_name(spec_name: str) -> str:
    """Convert 'spy-momentum-demo-v1' to 'SpyMomentumDemoV1Algorithm'."""
    parts = re.split(r"[-_\s]+", spec_name)
    return "".join(p.capitalize() for p in parts if p) + "Algorithm"


def _detect_sma_signals(signals: list[SignalIR]) -> list[SignalIR]:
    """Return signals whose names match the pattern sma_<integer> (e.g. sma_50)."""
    return [s for s in signals if re.match(r"^sma_\d+$", s.name)]


# Matches return_<integer> and momentum_<integer> signal names (e.g. return_252).
_MOMENTUM_SIGNAL_RE: re.Pattern[str] = re.compile(r"^(return|momentum)_(\d+)$")


def _detect_momentum_signals(signals: list[SignalIR]) -> list[SignalIR]:
    """Return signals whose names match return_<integer> or momentum_<integer>."""
    return [s for s in signals if _MOMENTUM_SIGNAL_RE.match(s.name)]


# Keywords confirming positive-return / above-lookback entry intent.
_MOMENTUM_ENTRY_KEYWORDS: frozenset[str] = frozenset(
    {"positive", "above", "exceeds", "greater"}
)
# Keywords confirming negative/zero-return / at-or-below-lookback exit intent.
_MOMENTUM_EXIT_KEYWORDS: frozenset[str] = frozenset(
    {"negative", "below", "non-positive", "zero", "equal"}
)


def _is_momentum_lookback_lean(
    entry_conditions: list[str], exit_conditions: list[str]
) -> bool:
    """True when entry/exit conditions express positive/negative return-lookback intent.

    Entry must mention 'positive', 'above', 'exceeds', or 'greater'.
    Exit must mention 'negative', 'below', 'non-positive', 'zero', or 'equal'.
    Paired with a return_<n>/momentum_<n> signal, this confirms the spec is
    a price-vs-N-bar-ago-close strategy.
    """
    entry_lower = " ".join(entry_conditions).lower()
    exit_lower = " ".join(exit_conditions).lower()
    return any(kw in entry_lower for kw in _MOMENTUM_ENTRY_KEYWORDS) and any(
        kw in exit_lower for kw in _MOMENTUM_EXIT_KEYWORDS
    )


# Keywords indicating that the entry/exit rules compare *price* to an SMA value
# (regime filter intent), not one SMA to another (crossover intent).
_REGIME_PRICE_KEYWORDS: frozenset[str] = frozenset({"price", "close"})


def _is_price_vs_sma_regime(
    entry_conditions: list[str], exit_conditions: list[str]
) -> bool:
    """True when entry/exit conditions express price-vs-SMA regime filter logic.

    Requires that entry text mentions 'above' together with 'price' or 'close',
    and that exit text mentions 'below' together with 'price' or 'close'.
    This distinguishes "price above SMA" (regime filter) from "fast SMA crosses
    above slow SMA" (crossover), where no price/close keyword appears.
    """
    entry_lower = " ".join(entry_conditions).lower()
    exit_lower = " ".join(exit_conditions).lower()
    entry_above = "above" in entry_lower and any(
        kw in entry_lower for kw in _REGIME_PRICE_KEYWORDS
    )
    exit_below = "below" in exit_lower and any(
        kw in exit_lower for kw in _REGIME_PRICE_KEYWORDS
    )
    return entry_above and exit_below


def _resolution_from_frequency(frequency: str) -> str:
    """Map an IR frequency string to a LEAN Resolution constant (uppercase style)."""
    table: dict[str, str] = {
        "tick": "Resolution.TICK",
        "minute": "Resolution.MINUTE",
        "hourly": "Resolution.HOUR",
        "hour": "Resolution.HOUR",
        "daily": "Resolution.DAILY",
        "weekly": "Resolution.DAILY",   # LEAN has no weekly; caller resamples
        "monthly": "Resolution.DAILY",  # same fallback
    }
    return table.get(frequency.lower(), "Resolution.DAILY")


def _stop_display(stop_pct: float | None) -> str:
    return f"{stop_pct * 100:.1f}%" if stop_pct is not None else "none"


# ---------------------------------------------------------------------------
# Code builder
# ---------------------------------------------------------------------------


def _build_lean_code(ir: StrategyIR, algorithm_name: str) -> str:
    """Assemble the complete QCAlgorithm Python source from a StrategyIR.

    This is a pure function: the same (ir, algorithm_name) pair always
    produces the same output string.  The generation timestamp lives only
    in GeneratedCode.generated_at, not in the code body.

    Uses the modern LEAN snake_case Python API:
      initialize / on_data / set_start_date / set_end_date / set_cash /
      add_equity / set_benchmark / set_holdings / liquidate / self.portfolio
    """
    sma_sigs = _detect_sma_signals(ir.signals)
    momentum_sigs = _detect_momentum_signals(ir.signals)
    other_sigs = [
        s for s in ir.signals if s not in sma_sigs and s not in momentum_sigs
    ]
    resolution = _resolution_from_frequency(ir.frequency)
    stop_disp = _stop_display(ir.risk_management.stop_loss_pct)
    single_sym = len(ir.symbols) == 1
    primary = ir.symbols[0] if ir.symbols else "UNKNOWN"

    L: list[str] = []

    # ------------------------------------------------------------------
    # Module docstring
    # ------------------------------------------------------------------
    L += [
        '"""',
        f"strategy_name: {ir.spec_name}",
        f"spec_id:       {ir.spec_id}",
        f"hypothesis_id: {ir.hypothesis_id}",
        f"compiled_at:   {ir.compiled_at.isoformat()}",
        "",
        "Generated by Strategy Foundry (LeanProjectGenerator).",
        "Attach to a LEAN backtesting environment — do not run standalone.",
        "Do not edit manually; re-generate from the source spec instead.",
        '"""',
        "",
        "from AlgorithmImports import *",
        "",
        "",
    ]

    # ------------------------------------------------------------------
    # Class header + docstring
    # ------------------------------------------------------------------
    L.append(f"class {algorithm_name}(QCAlgorithm):")
    L.append('    """')
    L.append(f"    Generated algorithm skeleton for: {ir.spec_name}")
    L.append("")
    if ir.entry_conditions:
        L.append("    Entry conditions:")
        for i, cond in enumerate(ir.entry_conditions, 1):
            L.append(f"      {i}. {cond}")
        L.append("")
    if ir.exit_conditions:
        L.append("    Exit conditions:")
        for i, cond in enumerate(ir.exit_conditions, 1):
            L.append(f"      {i}. {cond}")
        L.append("")
    L.append(
        f"    Position sizing:  {ir.position_sizing_type}"
        f"  (max {ir.max_position_pct * 100:.0f}%)"
    )
    L.append(f"    Stop-loss:        {stop_disp}")
    L.append(f"    Benchmark:        {ir.benchmark}")
    L.append('    """')
    L.append("")

    # ------------------------------------------------------------------
    # initialize()
    # ------------------------------------------------------------------
    L.append("    def initialize(self) -> None:")
    L.append("        # Date range (in-sample)")
    L.append(
        f"        self.set_start_date("
        f"{ir.in_sample_start.year}, "
        f"{ir.in_sample_start.month}, "
        f"{ir.in_sample_start.day})"
    )
    L.append(
        f"        self.set_end_date("
        f"{ir.in_sample_end.year}, "
        f"{ir.in_sample_end.month}, "
        f"{ir.in_sample_end.day})"
    )
    L.append("        self.set_cash(100000)")
    L.append("")

    # Universe
    L.append("        # Universe")
    for sym in ir.symbols:
        L.append(f'        self.add_equity("{sym}", {resolution})')
    L.append(f'        self.set_benchmark("{ir.benchmark}")')
    L.append("")

    # Indicators
    L.append("        # Indicators")
    if sma_sigs:
        if single_sym:
            for sig in sma_sigs:
                L.append(f"        # {sig.name}: {sig.description}")
                L.append(
                    f"        self.{sig.name} = "
                    f'self.SMA("{primary}", {sig.lookback}, {resolution})'
                )
        else:
            # Per-symbol dicts for multi-symbol specs
            for sig in sma_sigs:
                L.append(f"        # {sig.name}: {sig.description}")
                entries = ", ".join(
                    f'"{sym}": self.SMA("{sym}", {sig.lookback}, {resolution})'
                    for sym in ir.symbols
                )
                L.append(f"        self.{sig.name} = " + "{" + entries + "}")
    elif momentum_sigs:
        L.append("        # Return/momentum lookback windows")
        for sig in momentum_sigs:
            L.append(f"        # {sig.name}: {sig.description}")
            L.append(
                f"        # Window holds {sig.lookback + 1} daily closes "
                f"(current + {sig.lookback} past bars)"
            )
            L.append(
                f"        self.{sig.name}_window = "
                f"RollingWindow[float]({sig.lookback + 1})"
            )
    else:
        L.append("        # No recognized SMA or return/momentum signals found in this spec")
        L.append("        # TODO: Define indicators for your signal types")

    if other_sigs:
        L.append("")
        L.append("        # Unsupported signals (stubs — implement manually)")
        for sig in other_sigs:
            L.append(
                f"        # TODO: {sig.name} (lookback={sig.lookback}): {sig.description}"
            )

    L.append("")

    # ------------------------------------------------------------------
    # on_data()
    # ------------------------------------------------------------------
    L.append("    def on_data(self, data: Slice) -> None:")

    if len(sma_sigs) >= 2:
        sorted_sma = sorted(sma_sigs, key=lambda s: s.lookback)
        fast = sorted_sma[0]
        slow = sorted_sma[-1]

        if single_sym:
            _lean_ondata_single(L, fast, slow, ir)
        else:
            _lean_ondata_multi(L, fast, slow, ir)
    elif len(sma_sigs) == 1:
        sig = sma_sigs[0]
        if single_sym and _is_price_vs_sma_regime(ir.entry_conditions, ir.exit_conditions):
            _lean_ondata_single_regime(L, sig, ir)
        else:
            attr = sig.name if single_sym else f"{sig.name}[symbol]"
            L.append(f"        if not self.{attr}.IsReady:")
            L.append("            return")
            L.append("")
            L.append(
                f"        # Only one SMA signal ({sig.name}) — cannot generate crossover logic"
            )
            L.append(
                f"        # TODO: Implement entry/exit using self.{sig.name}.Current.Value"
            )
    elif (
        momentum_sigs
        and single_sym
        and _is_momentum_lookback_lean(ir.entry_conditions, ir.exit_conditions)
    ):
        _lean_ondata_single_momentum(L, momentum_sigs[0], ir)
    else:
        L.append("        # No SMA or return/momentum signals — cannot generate entry/exit logic")
        L.append("        # TODO: Implement on_data logic for this strategy")
        L.append("        pass")

    # Stop-loss placeholder
    L.append("")
    if ir.risk_management.stop_loss_pct is not None:
        L.append(f"        # Stop-loss: {stop_disp}")
        L.append(
            "        # TODO: Implement stop-loss guard when connecting to LEANEngine"
        )
    else:
        L.append("        # No stop-loss defined in this spec")
    L.append("")

    return "\n".join(L)


def _lean_ondata_single(
    L: list[str],
    fast: SignalIR,
    slow: SignalIR,
    ir: StrategyIR,
) -> None:
    """Append single-symbol SMA crossover on_data body to L (in-place)."""
    primary = ir.symbols[0]
    max_pct = ir.max_position_pct

    L.append(f"        if not (self.{fast.name}.IsReady and self.{slow.name}.IsReady):")
    L.append("            return")
    L.append("")
    L.append(f'        symbol = "{primary}"')
    L.append("        if symbol not in data:")
    L.append("            return")
    L.append("")
    L.append(f"        fast = self.{fast.name}.Current.Value")
    L.append(f"        slow = self.{slow.name}.Current.Value")
    L.append("        is_invested = self.portfolio[symbol].Invested")
    L.append("")
    L.append("        if not is_invested and fast > slow:")
    for cond in ir.entry_conditions:
        L.append(f"            # {cond}")
    L.append(f"            self.set_holdings(symbol, {max_pct})")
    L.append("")
    L.append("        elif is_invested and fast < slow:")
    for cond in ir.exit_conditions:
        L.append(f"            # {cond}")
    L.append("            self.liquidate(symbol)")


def _lean_ondata_single_regime(
    L: list[str],
    sig: SignalIR,
    ir: StrategyIR,
) -> None:
    """Append single-symbol price-vs-SMA regime filter on_data body to L (in-place).

    Generated logic:
      - Wait for SMA indicator to warm up (IsReady)
      - Read close price from the data bar
      - Enter long when not invested and price > SMA value
      - Liquidate when invested and price < SMA value
    """
    primary = ir.symbols[0]
    max_pct = ir.max_position_pct

    L.append(f"        if not self.{sig.name}.IsReady:")
    L.append("            return")
    L.append("")
    L.append(f'        symbol = "{primary}"')
    L.append("        if symbol not in data:")
    L.append("            return")
    L.append("")
    L.append(f"        sma_value = self.{sig.name}.Current.Value")
    L.append("        price = data[symbol].Close")
    L.append("        is_invested = self.portfolio[symbol].Invested")
    L.append("")
    L.append("        if not is_invested and price > sma_value:")
    for cond in ir.entry_conditions:
        L.append(f"            # {cond}")
    L.append(f"            self.set_holdings(symbol, {max_pct})")
    L.append("")
    L.append("        elif is_invested and price < sma_value:")
    for cond in ir.exit_conditions:
        L.append(f"            # {cond}")
    L.append("            self.liquidate(symbol)")


def _lean_ondata_single_momentum(
    L: list[str],
    sig: SignalIR,
    ir: StrategyIR,
) -> None:
    """Append single-symbol return/momentum lookback on_data body to L (in-place).

    Generated logic:
      - Add today's close to the rolling window on every bar
      - Wait until the window has enough history (IsReady)
      - Enter long when current close > close N bars ago  (positive return)
      - Liquidate when current close <= close N bars ago  (non-positive return)

    Window index 0 = today's close; index sig.lookback = close N bars ago.
    Window size = sig.lookback + 1 to hold current + N past closes.
    """
    primary = ir.symbols[0]
    max_pct = ir.max_position_pct
    window_attr = f"{sig.name}_window"

    L.append(f'        symbol = "{primary}"')
    L.append("        if symbol not in data:")
    L.append("            return")
    L.append("")
    L.append(f"        self.{window_attr}.Add(data[symbol].Close)")
    L.append("")
    L.append(f"        if not self.{window_attr}.IsReady:")
    L.append("            return")
    L.append("")
    L.append(f"        current_close = self.{window_attr}[0]")
    L.append(f"        lookback_close = self.{window_attr}[{sig.lookback}]")
    L.append("        is_invested = self.portfolio[symbol].Invested")
    L.append("")
    L.append("        if not is_invested and current_close > lookback_close:")
    for cond in ir.entry_conditions:
        L.append(f"            # {cond}")
    L.append(f"            self.set_holdings(symbol, {max_pct})")
    L.append("")
    L.append("        elif is_invested and current_close <= lookback_close:")
    for cond in ir.exit_conditions:
        L.append(f"            # {cond}")
    L.append("            self.liquidate(symbol)")


def _lean_ondata_multi(
    L: list[str],
    fast: SignalIR,
    slow: SignalIR,
    ir: StrategyIR,
) -> None:
    """Append multi-symbol SMA crossover on_data body to L (in-place)."""
    max_pct = ir.max_position_pct

    L.append(f"        symbols = {ir.symbols!r}")
    L.append("        for symbol in symbols:")
    L.append("            if symbol not in data:")
    L.append("                continue")
    L.append(
        f"            if not (self.{fast.name}[symbol].IsReady"
        f" and self.{slow.name}[symbol].IsReady):"
    )
    L.append("                continue")
    L.append("")
    L.append(f"            fast = self.{fast.name}[symbol].Current.Value")
    L.append(f"            slow = self.{slow.name}[symbol].Current.Value")
    L.append("            is_invested = self.portfolio[symbol].Invested")
    L.append("")
    L.append("            if not is_invested and fast > slow:")
    for cond in ir.entry_conditions:
        L.append(f"                # {cond}")
    L.append(f"                self.set_holdings(symbol, {max_pct})")
    L.append("")
    L.append("            elif is_invested and fast < slow:")
    for cond in ir.exit_conditions:
        L.append(f"                # {cond}")
    L.append("                self.liquidate(symbol)")


# ---------------------------------------------------------------------------
# Config builder
# ---------------------------------------------------------------------------


def _build_config_json(ir: StrategyIR, algorithm_name: str) -> dict[str, Any]:
    """Return a LEAN project config.json dict.

    Matches the three-field format produced by 'lean create-project':
      algorithm-language, parameters, description.
    The lean CLI sets algorithm-type-name and algorithm-location automatically
    at runtime — they must NOT be stored in the project config.json.
    """
    return {
        "algorithm-language": "Python",
        "parameters": {},
        "description": f"Generated by Strategy Foundry from spec: {ir.spec_name}",
    }


# ---------------------------------------------------------------------------
# Generator class
# ---------------------------------------------------------------------------


class LeanProjectGenerator(BaseGenerator):
    """Generates a LEAN QCAlgorithm Python file from a StrategyIR.

    The output is a syntactically valid Python module that can only execute
    inside LEAN's Docker environment (AlgorithmImports is LEAN-internal).

    target_name: "lean"

    SMA crossover logic (golden cross / death cross) is generated automatically
    when signal names match the sma_<number> pattern.  Two SMA signals with
    different lookbacks produce a full crossover strategy.  All other signal
    types emit TODO stubs.

    Stop-loss is noted in a placeholder comment only.  Full risk management
    wiring is the responsibility of the execution engine (Phase 3B).
    """

    @property
    def target_name(self) -> str:
        return "lean"

    def generate(self, ir: StrategyIR) -> GeneratedCode:
        """Generate a LEAN algorithm file from the given StrategyIR."""
        algorithm_name = _to_algorithm_name(ir.spec_name)
        code = _build_lean_code(ir, algorithm_name)
        warnings = self._collect_warnings(ir)
        config = _build_config_json(ir, algorithm_name)

        sma_sigs = _detect_sma_signals(ir.signals)
        momentum_sigs = _detect_momentum_signals(ir.signals)
        is_regime = (
            len(sma_sigs) == 1
            and len(ir.symbols) == 1
            and _is_price_vs_sma_regime(ir.entry_conditions, ir.exit_conditions)
        )
        is_momentum = (
            not sma_sigs
            and bool(momentum_sigs)
            and len(ir.symbols) == 1
            and _is_momentum_lookback_lean(ir.entry_conditions, ir.exit_conditions)
        )

        return GeneratedCode(
            target=self.target_name,
            strategy_name=ir.spec_name,
            source_spec_id=ir.spec_id,
            generated_at=datetime.now(timezone.utc),
            code=code,
            warnings=warnings,
            metadata={
                "algorithm_name": algorithm_name,
                "symbols": ir.symbols,
                "sma_signal_count": len(sma_sigs),
                "momentum_signal_count": len(momentum_sigs),
                "has_crossover_logic": len(sma_sigs) >= 2,
                "has_regime_filter_logic": is_regime,
                "has_momentum_logic": is_momentum,
                "config_json": config,
            },
        )

    @staticmethod
    def _collect_warnings(ir: StrategyIR) -> list[str]:
        sma_sigs = _detect_sma_signals(ir.signals)
        momentum_sigs = _detect_momentum_signals(ir.signals)
        warns: list[str] = []

        if not ir.signals:
            warns.append("No signals defined; on_data will contain only TODO stubs")
        elif not sma_sigs:
            single_sym = len(ir.symbols) == 1
            is_momentum = (
                bool(momentum_sigs)
                and single_sym
                and _is_momentum_lookback_lean(ir.entry_conditions, ir.exit_conditions)
            )
            if not is_momentum:
                warns.append(
                    "No sma_<n> signals found; crossover logic not generated — "
                    "implement on_data manually"
                )
        elif len(sma_sigs) == 1:
            single_sym = len(ir.symbols) == 1
            is_regime = single_sym and _is_price_vs_sma_regime(
                ir.entry_conditions, ir.exit_conditions
            )
            if not is_regime:
                warns.append(
                    f"Only one SMA signal ({sma_sigs[0].name}); "
                    "crossover requires two — implement on_data manually"
                )

        if ir.risk_management.stop_loss_pct is None:
            warns.append("No stop-loss defined; stop-loss comment omitted")

        if len(ir.symbols) > 1:
            warns.append(
                f"Multi-symbol strategy ({len(ir.symbols)} symbols); "
                "per-symbol indicator dicts generated — review on_data logic"
            )

        return warns


# ---------------------------------------------------------------------------
# Project folder writer
# ---------------------------------------------------------------------------


def write_lean_project(
    ir: StrategyIR,
    gc: GeneratedCode,
    base_dir: Path,
) -> Path:
    """Write a complete LEAN project folder under base_dir/<spec_name>/.

    Creates:
      <base_dir>/<spec_name>/main.py          — QCAlgorithm source
      <base_dir>/<spec_name>/config.json      — LEAN project config
      <base_dir>/<spec_name>/strategy_ir.json — IR snapshot

    Args:
        ir:       The StrategyIR the project was generated from.
        gc:       The GeneratedCode produced by LeanProjectGenerator.generate(ir).
        base_dir: Parent directory.  The project subdirectory is created inside it.

    Returns:
        Path to the created project directory.
    """
    project_dir = base_dir / ir.spec_name
    project_dir.mkdir(parents=True, exist_ok=True)

    (project_dir / "main.py").write_text(gc.code, encoding="utf-8")

    algorithm_name = _to_algorithm_name(ir.spec_name)
    config = _build_config_json(ir, algorithm_name)
    (project_dir / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    (project_dir / "strategy_ir.json").write_text(
        json.dumps(ir.to_dict(), indent=2), encoding="utf-8"
    )

    return project_dir
