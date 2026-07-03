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
Indicator factories (self.SMA, self.RSI, self.ATR) and .NET object properties
(indicator.IsReady, indicator.Current.Value, holding.Invested) remain
PascalCase — they are .NET bindings, not LEAN Python aliases.

Supported signal families (all produce real trading logic — no TODO stubs):
  sma_<n>          : SMA crossover (golden/death cross) or price-vs-SMA regime filter.
  return_<n>       : N-bar price return lookback (long when positive).
  momentum_<n>     : N-bar price momentum lookback (long when positive).
  rsi_<n>          : RSI mean-reversion — enter oversold (<30), exit overbought (>70).
  hvol_<n>         : Historical-volatility regime — enter low-vol (<20% ann.),
                     exit high-vol (>30% ann.) using a log-return RollingWindow.
  atr_<n>          : ATR normalised filter — enter when ATR/price < 2%,
                     exit when ATR/price > 4% (default multiplier 2.0).

Mixed oscillator strategies (any combination of rsi_, hvol_, atr_, momentum_
without SMA signals) generate a composite AND-entry / OR-exit on_data body.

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


# Matches rsi_<integer>, hvol_<integer>, atr_<integer> signal names.
_RSI_SIGNAL_RE: re.Pattern[str] = re.compile(r"^rsi_(\d+)$")
_HVOL_SIGNAL_RE: re.Pattern[str] = re.compile(r"^hvol_(\d+)$")
_ATR_SIGNAL_RE: re.Pattern[str] = re.compile(r"^atr_(\d+)$")


def _detect_rsi_signals(signals: list[SignalIR]) -> list[SignalIR]:
    """Return signals whose names match rsi_<integer> (e.g. rsi_14)."""
    return [s for s in signals if _RSI_SIGNAL_RE.match(s.name)]


def _detect_hvol_signals(signals: list[SignalIR]) -> list[SignalIR]:
    """Return signals whose names match hvol_<integer> (e.g. hvol_63)."""
    return [s for s in signals if _HVOL_SIGNAL_RE.match(s.name)]


def _detect_atr_signals(signals: list[SignalIR]) -> list[SignalIR]:
    """Return signals whose names match atr_<integer> (e.g. atr_14)."""
    return [s for s in signals if _ATR_SIGNAL_RE.match(s.name)]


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
# Dynamic sizing helpers
# ---------------------------------------------------------------------------


_DYNAMIC_SIZING_METHODS: frozenset[str] = frozenset(
    {"inverse_volatility", "volatility_target"}
)


def _sizing_is_dynamic(psm: dict | None) -> bool:
    return bool(psm and psm.get("method") in _DYNAMIC_SIZING_METHODS)


def _emit_set_holdings(
    L: list[str], symbol_expr: str, max_pct: float, dynamic_sizing: bool, indent: int
) -> None:
    """Emit set_holdings — static literal or dynamic compute call."""
    pad = " " * indent
    if dynamic_sizing:
        L.append(f"{pad}position_size = self._compute_position_size({symbol_expr}, data)")
        L.append(f"{pad}self.set_holdings({symbol_expr}, position_size)")
    else:
        L.append(f"{pad}self.set_holdings({symbol_expr}, {max_pct})")


def _emit_compute_position_size_method(L: list[str], psm: dict) -> None:
    """Append the _compute_position_size method definition to L."""
    method = psm.get("method", "inverse_volatility")
    lookback = int(psm.get("lookback", 63))
    max_pct = psm.get("max_position_pct") or 1.0
    min_pct = psm.get("min_position_pct") or 0.0
    target_vol = psm.get("target_volatility")

    L.append("")
    L.append("    def _compute_position_size(self, symbol, data) -> float:")
    if method == "inverse_volatility":
        L.append("        # Inverse-volatility position sizing")
    else:
        L.append("        # Volatility-target position sizing")
    L.append("        if not self._sizing_closes.IsReady:")
    L.append(f"            return {min_pct}")
    L.append(f"        closes = [self._sizing_closes[i] for i in range({lookback + 1})]")
    L.append(f"        rets = [closes[i] / closes[i + 1] - 1 for i in range({lookback})]")
    L.append(f"        mean = sum(rets) / {lookback}")
    L.append(
        f"        var = sum((r - mean) ** 2 for r in rets) / {lookback - 1}"
        if lookback > 1
        else "        var = 0.0"
    )
    L.append("        realized_vol = var ** 0.5 * 252 ** 0.5")
    L.append("        if realized_vol <= 0:")
    L.append(f"            return {min_pct}")
    if method == "volatility_target":
        L.append(f"        raw = {target_vol} / realized_vol")
    else:
        L.append("        raw = 1.0 / realized_vol")
    L.append(f"        return max(min(raw, {max_pct}), {min_pct})")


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
    rsi_sigs = _detect_rsi_signals(ir.signals)
    hvol_sigs = _detect_hvol_signals(ir.signals)
    atr_sigs = _detect_atr_signals(ir.signals)
    known_ids = {id(s) for s in sma_sigs + momentum_sigs + rsi_sigs + hvol_sigs + atr_sigs}
    other_sigs = [s for s in ir.signals if id(s) not in known_ids]
    # True when any oscillator-family signal is present.
    has_oscillator = bool(rsi_sigs or hvol_sigs or atr_sigs)
    resolution = _resolution_from_frequency(ir.frequency)
    stop_disp = _stop_display(ir.risk_management.stop_loss_pct)
    single_sym = len(ir.symbols) == 1
    primary = ir.symbols[0] if ir.symbols else "UNKNOWN"

    psm: dict | None = ir.position_sizing_model
    dynamic_sizing = _sizing_is_dynamic(psm)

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
    elif has_oscillator:
        if single_sym:
            # RSI, HVOL, ATR (optionally combined with momentum) — oscillator composite path.
            L.append("        # RSI indicators (mean-reversion)")
            for sig in rsi_sigs:
                L.append(f"        # {sig.name}: {sig.description}")
                L.append(
                    f"        self.{sig.name} = "
                    f'self.RSI("{primary}", {sig.lookback}, '
                    f"MovingAverageType.WILDERS, {resolution})"
                )
            if hvol_sigs:
                L.append("        # Historical-volatility rolling-window buffers")
            for sig in hvol_sigs:
                L.append(f"        # {sig.name}: {sig.description}")
                L.append(
                    f"        self._{sig.name}_closes = "
                    f"RollingWindow[float]({sig.lookback + 1})"
                )
                cond = sig.condition or {}
                sma_lb = cond.get("sma_lookback")
                if sma_lb is not None:
                    L.append(
                        f"        self._{sig.name}_sma_values = "
                        f"RollingWindow[float]({sma_lb + 1})"
                    )
            if atr_sigs:
                L.append("        # ATR indicators (normalised volatility filter)")
            for sig in atr_sigs:
                L.append(f"        # {sig.name}: {sig.description}")
                L.append(
                    f"        self.{sig.name} = "
                    f'self.ATR("{primary}", {sig.lookback}, '
                    f"MovingAverageType.WILDERS, {resolution})"
                )
            if momentum_sigs:
                L.append("        # Return/momentum lookback windows (mixed with oscillators)")
            for sig in momentum_sigs:
                L.append(f"        # {sig.name}: {sig.description}")
                L.append(
                    f"        self.{sig.name}_window = "
                    f"RollingWindow[float]({sig.lookback + 1})"
                )
        else:
            # Multi-symbol oscillator: per-symbol indicator dicts.
            if rsi_sigs:
                L.append("        # RSI indicators per symbol")
            for sig in rsi_sigs:
                L.append(f"        # {sig.name}: {sig.description}")
                entries = ", ".join(
                    f'"{sym}": self.RSI("{sym}", {sig.lookback}, MovingAverageType.WILDERS, {resolution})'
                    for sym in ir.symbols
                )
                L.append(f"        self.{sig.name} = " + "{" + entries + "}")
            if hvol_sigs:
                L.append("        # Historical-volatility rolling-window buffers per symbol")
            for sig in hvol_sigs:
                L.append(f"        # {sig.name}: {sig.description}")
                entries = ", ".join(
                    f'"{sym}": RollingWindow[float]({sig.lookback + 1})'
                    for sym in ir.symbols
                )
                L.append(f"        self._{sig.name}_closes = " + "{" + entries + "}")
            if atr_sigs:
                L.append("        # ATR indicators per symbol")
            for sig in atr_sigs:
                L.append(f"        # {sig.name}: {sig.description}")
                entries = ", ".join(
                    f'"{sym}": self.ATR("{sym}", {sig.lookback}, MovingAverageType.WILDERS, {resolution})'
                    for sym in ir.symbols
                )
                L.append(f"        self.{sig.name} = " + "{" + entries + "}")
            if momentum_sigs:
                L.append("        # Return/momentum lookback windows per symbol")
            for sig in momentum_sigs:
                L.append(f"        # {sig.name}: {sig.description}")
                entries = ", ".join(
                    f'"{sym}": RollingWindow[float]({sig.lookback + 1})'
                    for sym in ir.symbols
                )
                L.append(f"        self.{sig.name}_window = " + "{" + entries + "}")
    elif momentum_sigs:
        if single_sym:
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
            L.append("        # Return/momentum lookback windows per symbol")
            for sig in momentum_sigs:
                L.append(f"        # {sig.name}: {sig.description}")
                entries = ", ".join(
                    f'"{sym}": RollingWindow[float]({sig.lookback + 1})'
                    for sym in ir.symbols
                )
                L.append(f"        self.{sig.name}_window = " + "{" + entries + "}")
    else:
        L.append("        # No recognized signals found in this spec")
        L.append("        # TODO: Define indicators for your signal types")

    if other_sigs:
        L.append("")
        L.append("        # Unsupported signals (stubs — implement manually)")
        for sig in other_sigs:
            L.append(
                f"        # TODO: {sig.name} (lookback={sig.lookback}): {sig.description}"
            )

    if dynamic_sizing and psm is not None:
        lb = int(psm.get("lookback", 63))
        L.append("")
        L.append("        # Dynamic position sizing: rolling close window")
        L.append(f"        self._sizing_closes = RollingWindow[float]({lb + 1})")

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
            _lean_ondata_single(L, fast, slow, ir, dynamic_sizing)
        else:
            _lean_ondata_multi(L, fast, slow, ir, dynamic_sizing)
    elif len(sma_sigs) == 1:
        sig = sma_sigs[0]
        if single_sym and _is_price_vs_sma_regime(ir.entry_conditions, ir.exit_conditions):
            _lean_ondata_single_regime(L, sig, ir, dynamic_sizing)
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
    elif has_oscillator and single_sym:
        _lean_ondata_oscillator(L, rsi_sigs, hvol_sigs, atr_sigs, momentum_sigs, ir, dynamic_sizing)
    elif has_oscillator and not single_sym:
        _lean_ondata_multi_oscillator(L, rsi_sigs, hvol_sigs, atr_sigs, momentum_sigs, ir, dynamic_sizing)
    elif (
        momentum_sigs
        and single_sym
        and _is_momentum_lookback_lean(ir.entry_conditions, ir.exit_conditions)
    ):
        _lean_ondata_single_momentum(L, momentum_sigs[0], ir, dynamic_sizing)
    elif momentum_sigs and not single_sym:
        _lean_ondata_multi_momentum(L, momentum_sigs, ir, dynamic_sizing)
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

    if dynamic_sizing and psm is not None:
        _emit_compute_position_size_method(L, psm)

    return "\n".join(L)


def _lean_ondata_single(
    L: list[str],
    fast: SignalIR,
    slow: SignalIR,
    ir: StrategyIR,
    dynamic_sizing: bool = False,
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
    if dynamic_sizing:
        L.append("        self._sizing_closes.Add(data[symbol].Close)")
        L.append("")
    L.append(f"        fast = self.{fast.name}.Current.Value")
    L.append(f"        slow = self.{slow.name}.Current.Value")
    L.append("        is_invested = self.portfolio[symbol].Invested")
    L.append("")
    L.append("        if not is_invested and fast > slow:")
    for cond in ir.entry_conditions:
        L.append(f"            # {cond}")
    _emit_set_holdings(L, "symbol", max_pct, dynamic_sizing, 12)
    L.append("")
    L.append("        elif is_invested and fast < slow:")
    for cond in ir.exit_conditions:
        L.append(f"            # {cond}")
    L.append("            self.liquidate(symbol)")


def _lean_ondata_single_regime(
    L: list[str],
    sig: SignalIR,
    ir: StrategyIR,
    dynamic_sizing: bool = False,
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
    if dynamic_sizing:
        L.append("        self._sizing_closes.Add(data[symbol].Close)")
        L.append("")
    L.append(f"        sma_value = self.{sig.name}.Current.Value")
    L.append("        price = data[symbol].Close")
    L.append("        is_invested = self.portfolio[symbol].Invested")
    L.append("")
    L.append("        if not is_invested and price > sma_value:")
    for cond in ir.entry_conditions:
        L.append(f"            # {cond}")
    _emit_set_holdings(L, "symbol", max_pct, dynamic_sizing, 12)
    L.append("")
    L.append("        elif is_invested and price < sma_value:")
    for cond in ir.exit_conditions:
        L.append(f"            # {cond}")
    L.append("            self.liquidate(symbol)")


def _lean_ondata_oscillator(
    L: list[str],
    rsi_sigs: list[SignalIR],
    hvol_sigs: list[SignalIR],
    atr_sigs: list[SignalIR],
    momentum_sigs: list[SignalIR],
    ir: StrategyIR,
    dynamic_sizing: bool = False,
) -> None:
    """Append oscillator composite on_data body to L (in-place).

    Handles any combination of rsi_<n>, hvol_<n>, atr_<n>, and momentum_<n>
    signals (no SMA signals).  Entry requires ALL signal conditions to be true
    (AND logic).  Exit triggers when ANY signal says exit (OR logic).

    Indicators auto-registered with LEAN (RSI, ATR) update automatically.
    RollingWindow buffers (HVOL closes, momentum closes) are updated manually
    on every bar before the IsReady guard, matching LEAN's pattern for
    user-managed windows.

    RSI:   enter when RSI < 30 (oversold); exit when RSI > 70 (overbought).
    HVOL:  annualised log-return std via RollingWindow; enter < 20%, exit > 30%.
    ATR:   normalised ATR = ATR/price; enter < 2%, exit > 4% (multiplier 2.0).
    MOM:   enter when close > close_N_bars_ago; exit when close <= lookback close.
    """
    primary = ir.symbols[0]
    max_pct = ir.max_position_pct

    L.append(f'        symbol = "{primary}"')
    L.append("        if symbol not in data:")
    L.append("            return")
    L.append("")

    # RollingWindow buffers need manual updates on every bar (before IsReady guard).
    needs_window_update = bool(hvol_sigs or momentum_sigs or dynamic_sizing)
    if needs_window_update:
        L.append("        # Update rolling windows on every bar (before readiness guard)")
        if dynamic_sizing:
            L.append("        self._sizing_closes.Add(data[symbol].Close)")
        for sig in hvol_sigs:
            L.append(f"        self._{sig.name}_closes.Add(data[symbol].Close)")
        for sig in momentum_sigs:
            L.append(f"        self.{sig.name}_window.Add(data[symbol].Close)")
        L.append("")

    # Readiness check — all indicators and windows must be warm.
    ready_parts: list[str] = []
    for sig in rsi_sigs:
        ready_parts.append(f"self.{sig.name}.IsReady")
    for sig in hvol_sigs:
        ready_parts.append(f"self._{sig.name}_closes.IsReady")
    for sig in atr_sigs:
        ready_parts.append(f"self.{sig.name}.IsReady")
    for sig in momentum_sigs:
        ready_parts.append(f"self.{sig.name}_window.IsReady")

    if ready_parts:
        if len(ready_parts) == 1:
            L.append(f"        if not {ready_parts[0]}:")
        else:
            joined = " and ".join(ready_parts)
            L.append(f"        if not ({joined}):")
        L.append("            return")
        L.append("")

    # Per-signal condition computation.
    entry_conds: list[str] = []
    exit_conds: list[str] = []

    for sig in rsi_sigs:
        cond = sig.condition or {}
        oversold = float(cond.get("threshold", 30)) if cond.get("operator") == "<" else 30
        overbought = 70
        L.append(f"        # RSI signal: {sig.name}")
        L.append(f"        {sig.name}_val = self.{sig.name}.Current.Value")
        L.append(f"        {sig.name}_entry = {sig.name}_val < {oversold}  # oversold — mean-reversion entry")
        L.append(f"        {sig.name}_exit  = {sig.name}_val > {overbought}  # overbought — mean-reversion exit")
        entry_conds.append(f"{sig.name}_entry")
        exit_conds.append(f"{sig.name}_exit")
        L.append("")

    for sig in hvol_sigs:
        n = sig.lookback
        cond = sig.condition or {}
        L.append(f"        # Historical volatility signal: {sig.name} ({n}-bar annualised std)")
        L.append(f"        {sig.name}_closes = [self._{sig.name}_closes[i] for i in range({n + 1})]")
        L.append(f"        {sig.name}_rets = [{sig.name}_closes[i] / {sig.name}_closes[i + 1] - 1 for i in range({n})]")
        L.append(f"        {sig.name}_mean = sum({sig.name}_rets) / {n}")
        L.append(f"        {sig.name}_var = sum((r - {sig.name}_mean) ** 2 for r in {sig.name}_rets) / {n - 1}")
        L.append(f"        {sig.name}_val = {sig.name}_var ** 0.5 * 252 ** 0.5  # annualised")
        sma_lb = cond.get("sma_lookback")
        if sma_lb is not None:
            L.append(f"        self._{sig.name}_sma_values.Add({sig.name}_val)")
            L.append(f"        if not self._{sig.name}_sma_values.IsReady:")
            L.append("            return")
            L.append(f"        {sig.name}_sma = sum(self._{sig.name}_sma_values[i] for i in range({sma_lb})) / {sma_lb}")
            L.append(f"        {sig.name}_entry = {sig.name}_val < {sig.name}_sma  # below SMA — low-vol regime")
            L.append(f"        {sig.name}_exit  = {sig.name}_val > {sig.name}_sma  # above SMA — high-vol regime")
        elif cond.get("threshold") is not None and cond.get("operator") == "<":
            entry_thr = float(cond["threshold"])
            exit_thr = round(entry_thr * 1.5, 4)
            L.append(f"        {sig.name}_entry = {sig.name}_val < {entry_thr}  # custom low-vol threshold")
            L.append(f"        {sig.name}_exit  = {sig.name}_val > {exit_thr}  # custom high-vol threshold")
        else:
            L.append(f"        {sig.name}_entry = {sig.name}_val < 0.20  # low-vol regime (< 20% annualised)")
            L.append(f"        {sig.name}_exit  = {sig.name}_val > 0.30  # high-vol regime (> 30% annualised)")
        entry_conds.append(f"{sig.name}_entry")
        exit_conds.append(f"{sig.name}_exit")
        L.append("")

    for sig in atr_sigs:
        cond = sig.condition or {}
        multiplier = 2.0
        entry_pct = float(cond.get("threshold", 0.02)) if cond.get("operator") == "<" else 0.02
        exit_pct = round(multiplier * entry_pct, 6)
        L.append(f"        # ATR signal: {sig.name} (normalised volatility filter)")
        L.append(f"        {sig.name}_val = self.{sig.name}.Current.Value")
        L.append(f"        {sig.name}_price = data[symbol].Close")
        L.append(f"        {sig.name}_pct = {sig.name}_val / {sig.name}_price if {sig.name}_price > 0 else 0.0")
        L.append(f"        {sig.name}_entry = {sig.name}_pct < {entry_pct}  # ATR < {entry_pct*100:.3g}% of price — low-vol")
        L.append(f"        {sig.name}_exit  = {sig.name}_pct > {exit_pct}  # ATR > {exit_pct*100:.3g}% of price — high-vol")
        entry_conds.append(f"{sig.name}_entry")
        exit_conds.append(f"{sig.name}_exit")
        L.append("")

    for sig in momentum_sigs:
        n = sig.lookback
        L.append(f"        # Momentum signal: {sig.name} ({n}-bar return lookback)")
        L.append(f"        {sig.name}_current = self.{sig.name}_window[0]")
        L.append(f"        {sig.name}_lookback = self.{sig.name}_window[{n}]")
        L.append(f"        {sig.name}_entry = {sig.name}_current > {sig.name}_lookback  # positive return")
        L.append(f"        {sig.name}_exit  = {sig.name}_current <= {sig.name}_lookback  # non-positive return")
        entry_conds.append(f"{sig.name}_entry")
        exit_conds.append(f"{sig.name}_exit")
        L.append("")

    L.append("        is_invested = self.portfolio[symbol].Invested")
    L.append("")

    entry_expr = " and ".join(entry_conds) if entry_conds else "True"
    exit_expr = " or ".join(exit_conds) if exit_conds else "False"

    L.append(f"        if not is_invested and ({entry_expr}):")
    for cond in ir.entry_conditions:
        L.append(f"            # {cond}")
    _emit_set_holdings(L, "symbol", max_pct, dynamic_sizing, 12)
    L.append("")
    L.append(f"        elif is_invested and ({exit_expr}):")
    for cond in ir.exit_conditions:
        L.append(f"            # {cond}")
    L.append("            self.liquidate(symbol)")


def _lean_ondata_single_momentum(
    L: list[str],
    sig: SignalIR,
    ir: StrategyIR,
    dynamic_sizing: bool = False,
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
    if dynamic_sizing:
        L.append("        self._sizing_closes.Add(data[symbol].Close)")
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
    _emit_set_holdings(L, "symbol", max_pct, dynamic_sizing, 12)
    L.append("")
    L.append("        elif is_invested and current_close <= lookback_close:")
    for cond in ir.exit_conditions:
        L.append(f"            # {cond}")
    L.append("            self.liquidate(symbol)")


def _lean_ondata_multi_oscillator(
    L: list[str],
    rsi_sigs: list[SignalIR],
    hvol_sigs: list[SignalIR],
    atr_sigs: list[SignalIR],
    momentum_sigs: list[SignalIR],
    ir: StrategyIR,
    dynamic_sizing: bool = False,
) -> None:
    """Append multi-symbol oscillator on_data body to L (in-place).

    Scores each symbol using its per-symbol indicator dict and selects the
    highest-scoring qualifying symbol.  Liquidates all non-held symbols.

    Entry logic (per symbol): AND of all signal conditions.
    Score: composite of signal values (lower RSI/vol = higher score for
    mean-reversion signals; higher momentum return = higher score).
    """
    symbols = ir.symbols
    max_pct = ir.max_position_pct

    L.append(f"        _symbols = {symbols!r}")
    L.append("")

    # Update rolling windows before readiness check (manual-update pattern).
    if hvol_sigs or momentum_sigs:
        L.append("        # Update rolling windows for all symbols")
        for sig in hvol_sigs:
            L.append("        for _sym in _symbols:")
            L.append("            if _sym in data:")
            L.append(f"                self._{sig.name}_closes[_sym].Add(data[_sym].Close)")
        for sig in momentum_sigs:
            L.append("        for _sym in _symbols:")
            L.append("            if _sym in data:")
            L.append(f"                self.{sig.name}_window[_sym].Add(data[_sym].Close)")
        L.append("")

    L.append("        # Score each qualifying symbol")
    L.append("        _scores = {}")
    L.append("        for _symbol in _symbols:")
    L.append("            if _symbol not in data:")
    L.append("                continue")
    L.append("")

    # Build readiness check.
    ready_parts: list[str] = []
    for sig in rsi_sigs:
        ready_parts.append(f"self.{sig.name}[_symbol].IsReady")
    for sig in hvol_sigs:
        ready_parts.append(f"self._{sig.name}_closes[_symbol].IsReady")
    for sig in atr_sigs:
        ready_parts.append(f"self.{sig.name}[_symbol].IsReady")
    for sig in momentum_sigs:
        ready_parts.append(f"self.{sig.name}_window[_symbol].IsReady")

    if ready_parts:
        joined = " and ".join(ready_parts)
        L.append(f"            if not ({joined}):")
        L.append("                continue")
        L.append("")

    # Per-signal computation and scoring.
    entry_conds: list[str] = []
    score_parts: list[str] = []

    for sig in rsi_sigs:
        cond = sig.condition or {}
        oversold = float(cond.get("threshold", 30)) if cond.get("operator") == "<" else 30.0
        L.append(f"            # RSI signal: {sig.name}")
        L.append(f"            _{sig.name}_val = self.{sig.name}[_symbol].Current.Value")
        L.append(f"            _{sig.name}_entry = _{sig.name}_val < {oversold}")
        entry_conds.append(f"_{sig.name}_entry")
        score_parts.append(f"(100.0 - _{sig.name}_val)")  # higher score for lower RSI

    for sig in hvol_sigs:
        n = sig.lookback
        cond = sig.condition or {}
        L.append(f"            # Historical volatility signal: {sig.name}")
        L.append(f"            _{sig.name}_cls = [self._{sig.name}_closes[_symbol][_i] for _i in range({n + 1})]")
        L.append(f"            _{sig.name}_rets = [_{sig.name}_cls[_i] / _{sig.name}_cls[_i + 1] - 1 for _i in range({n})]")
        L.append(f"            _{sig.name}_mean = sum(_{sig.name}_rets) / {n}")
        L.append(f"            _{sig.name}_var = sum((_r - _{sig.name}_mean) ** 2 for _r in _{sig.name}_rets) / {n - 1}")
        L.append(f"            _{sig.name}_val = _{sig.name}_var ** 0.5 * 252 ** 0.5")
        if cond.get("threshold") is not None and cond.get("operator") == "<":
            entry_thr = float(cond["threshold"])
        else:
            entry_thr = 0.20
        L.append(f"            _{sig.name}_entry = _{sig.name}_val < {entry_thr}")
        entry_conds.append(f"_{sig.name}_entry")
        score_parts.append(f"(1.0 - _{sig.name}_val)")  # lower vol = higher score

    for sig in atr_sigs:
        cond = sig.condition or {}
        entry_pct = float(cond.get("threshold", 0.02)) if cond.get("operator") == "<" else 0.02
        L.append(f"            # ATR signal: {sig.name}")
        L.append(f"            _{sig.name}_val = self.{sig.name}[_symbol].Current.Value")
        L.append(f"            _{sig.name}_price = data[_symbol].Close")
        L.append(f"            _{sig.name}_pct = _{sig.name}_val / _{sig.name}_price if _{sig.name}_price > 0 else 1.0")
        L.append(f"            _{sig.name}_entry = _{sig.name}_pct < {entry_pct}")
        entry_conds.append(f"_{sig.name}_entry")
        score_parts.append(f"(1.0 - _{sig.name}_pct)")  # lower ATR ratio = higher score

    for sig in momentum_sigs:
        n = sig.lookback
        L.append(f"            # Momentum signal: {sig.name}")
        L.append(f"            _{sig.name}_cur = self.{sig.name}_window[_symbol][0]")
        L.append(f"            _{sig.name}_past = self.{sig.name}_window[_symbol][{n}]")
        L.append(f"            _{sig.name}_ret = (_{sig.name}_cur - _{sig.name}_past) / _{sig.name}_past if _{sig.name}_past != 0 else 0.0")
        L.append(f"            _{sig.name}_entry = _{sig.name}_cur > _{sig.name}_past")
        entry_conds.append(f"_{sig.name}_entry")
        score_parts.append(f"_{sig.name}_ret")  # higher return = higher score

    entry_expr = " and ".join(entry_conds) if entry_conds else "True"
    score_expr = " + ".join(score_parts) if score_parts else "0.0"

    L.append(f"            if {entry_expr}:")
    L.append(f"                _scores[_symbol] = {score_expr}")
    L.append("")

    L.append("        # Hold best qualifying symbol; liquidate all others")
    L.append("        if _scores:")
    L.append("            _best = max(_scores, key=_scores.get)")
    L.append("            for _sym in _symbols:")
    L.append("                if _sym == _best:")
    L.append(f"                    self.set_holdings(_sym, {max_pct})")
    L.append("                else:")
    L.append("                    self.liquidate(_sym)")
    L.append("        else:")
    L.append("            for _sym in _symbols:")
    L.append("                self.liquidate(_sym)")


def _lean_ondata_multi_momentum(
    L: list[str],
    momentum_sigs: list[SignalIR],
    ir: StrategyIR,
    dynamic_sizing: bool = False,
) -> None:
    """Append multi-symbol pure-momentum on_data body to L (in-place).

    Uses the first momentum signal for cross-sectional ranking: hold the
    highest-return symbol when its return is positive; otherwise hold cash.
    """
    symbols = ir.symbols
    max_pct = ir.max_position_pct
    sig = momentum_sigs[0]

    L.append(f"        _symbols = {symbols!r}")
    L.append("")
    L.append(f"        # Update {sig.name} window for all symbols")
    L.append("        for _sym in _symbols:")
    L.append("            if _sym in data:")
    L.append(f"                self.{sig.name}_window[_sym].Add(data[_sym].Close)")
    L.append("")
    L.append("        _scores = {}")
    L.append("        for _symbol in _symbols:")
    L.append("            if _symbol not in data:")
    L.append("                continue")
    L.append(f"            if not self.{sig.name}_window[_symbol].IsReady:")
    L.append("                continue")
    L.append(f"            _cur = self.{sig.name}_window[_symbol][0]")
    L.append(f"            _past = self.{sig.name}_window[_symbol][{sig.lookback}]")
    L.append("            if _cur > _past and _past != 0:")
    L.append("                _scores[_symbol] = (_cur - _past) / _past")
    L.append("")
    L.append("        if _scores:")
    L.append("            _best = max(_scores, key=_scores.get)")
    L.append("            for _sym in _symbols:")
    L.append("                if _sym == _best:")
    L.append(f"                    self.set_holdings(_sym, {max_pct})")
    L.append("                else:")
    L.append("                    self.liquidate(_sym)")
    L.append("        else:")
    L.append("            for _sym in _symbols:")
    L.append("                self.liquidate(_sym)")


def _lean_ondata_multi(
    L: list[str],
    fast: SignalIR,
    slow: SignalIR,
    ir: StrategyIR,
    dynamic_sizing: bool = False,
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
    if dynamic_sizing:
        L.append("            self._sizing_closes.Add(data[symbol].Close)")
        L.append("")
    L.append(f"            fast = self.{fast.name}[symbol].Current.Value")
    L.append(f"            slow = self.{slow.name}[symbol].Current.Value")
    L.append("            is_invested = self.portfolio[symbol].Invested")
    L.append("")
    L.append("            if not is_invested and fast > slow:")
    for cond in ir.entry_conditions:
        L.append(f"                # {cond}")
    _emit_set_holdings(L, "symbol", max_pct, dynamic_sizing, 16)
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

    Supported signal families (produce real trading logic — no TODO stubs):
      sma_<n>     : SMA crossover (two signals) or price-vs-SMA regime filter (one).
      return_<n>  : N-bar price return lookback (long when positive return).
      momentum_<n>: N-bar momentum lookback (long when positive return).
      rsi_<n>     : RSI mean-reversion (enter oversold <30, exit overbought >70).
      hvol_<n>    : Historical-volatility regime filter (enter <20% ann., exit >30%).
      atr_<n>     : ATR normalised filter (enter ATR/price <2%, exit >4%).

    Stop-loss is noted in a placeholder comment only.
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
        rsi_sigs = _detect_rsi_signals(ir.signals)
        hvol_sigs = _detect_hvol_signals(ir.signals)
        atr_sigs = _detect_atr_signals(ir.signals)
        has_oscillator = bool(rsi_sigs or hvol_sigs or atr_sigs)

        is_regime = (
            len(sma_sigs) == 1
            and len(ir.symbols) == 1
            and _is_price_vs_sma_regime(ir.entry_conditions, ir.exit_conditions)
        )
        single_sym = len(ir.symbols) == 1
        is_momentum = (
            not sma_sigs
            and not has_oscillator
            and bool(momentum_sigs)
            and (
                (single_sym and _is_momentum_lookback_lean(ir.entry_conditions, ir.exit_conditions))
                or not single_sym
            )
        )
        is_oscillator = has_oscillator and not sma_sigs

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
                "rsi_signal_count": len(rsi_sigs),
                "hvol_signal_count": len(hvol_sigs),
                "atr_signal_count": len(atr_sigs),
                "has_crossover_logic": len(sma_sigs) >= 2,
                "has_regime_filter_logic": is_regime,
                "has_momentum_logic": is_momentum,
                "has_oscillator_logic": is_oscillator,
                "config_json": config,
            },
        )

    @staticmethod
    def _collect_warnings(ir: StrategyIR) -> list[str]:
        sma_sigs = _detect_sma_signals(ir.signals)
        momentum_sigs = _detect_momentum_signals(ir.signals)
        rsi_sigs = _detect_rsi_signals(ir.signals)
        hvol_sigs = _detect_hvol_signals(ir.signals)
        atr_sigs = _detect_atr_signals(ir.signals)
        has_oscillator = bool(rsi_sigs or hvol_sigs or atr_sigs)
        warns: list[str] = []

        if not ir.signals:
            warns.append("No signals defined; on_data will contain only TODO stubs")
        elif not sma_sigs:
            single_sym = len(ir.symbols) == 1
            is_oscillator_path = has_oscillator  # single or multi-symbol
            is_pure_momentum = bool(momentum_sigs) and not has_oscillator and (
                (single_sym and _is_momentum_lookback_lean(ir.entry_conditions, ir.exit_conditions))
                or not single_sym
            )
            if not is_pure_momentum and not is_oscillator_path:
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
