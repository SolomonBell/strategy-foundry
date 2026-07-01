"""ExecutionCapabilities — single source of truth for what Strategy Foundry can execute.

Describes the exact subset of StrategySpec features the current deterministic
compiler and LEAN project generator can translate into real trading logic.
Intended to be injected into LLM prompts so that generated StrategySpecs are
executable without a post-hoc correction loop.

Derivation:
    Reflects the constraints encoded in StrategyExecutabilityValidator, which
    in turn was derived by reading src/generators/lean.py and
    src/compiler/compiler.py.  Any change to the generator that expands or
    narrows the supported feature set should be mirrored here.

Usage::

    caps = ExecutionCapabilities.default_v1()
    prompt_section = caps.to_prompt_text()
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ExecutionCapabilities:
    """Structured description of what the current LEAN generator can execute.

    Attributes:
        supported_universe_size:       Maximum number of symbols in a supported
                                       single strategy (1 = single-symbol only).
        supported_indicators:          Human-readable list of supported indicator
                                       families (e.g. "SMA").
        supported_signal_name_patterns: Naming patterns that trigger real code
                                        generation (e.g. "sma_<lookback>").
        supported_strategy_types:      High-level strategy archetypes that produce
                                       executable on_data logic.
        supported_position_sizing:     Position sizing approaches the generator
                                       implements (numerically, not via prose).
        supported_rebalance_frequencies: Rebalance-frequency values whose declared
                                        intent matches what the generated code
                                        actually does.
        unsupported_features:          Features that produce TODO stubs or are
                                       silently ignored by the current generator.
        notes:                         Additional implementation caveats.
    """

    supported_universe_size: int
    supported_indicators: list[str]
    supported_signal_name_patterns: list[str]
    supported_strategy_types: list[str]
    supported_position_sizing: list[str]
    supported_rebalance_frequencies: list[str]
    unsupported_features: list[str]
    notes: list[str]

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def default_v1(cls) -> ExecutionCapabilities:
        """Return the capabilities contract for the current LEAN generator (v1).

        Every field is derived from inspecting lean.py and compiler.py.
        Call this method each time you need a capabilities object — it
        returns a fresh instance with independent list objects.
        """
        return cls(
            supported_universe_size=1,
            supported_indicators=[
                "SMA (Simple Moving Average) — sma_<n> signals",
                "RSI (RelativeStrengthIndex, Wilder smoothing) — rsi_<n> signals",
                "ATR (AverageTrueRange, Wilder smoothing) — atr_<n> signals",
                "RollingWindow (for return/momentum lookback and HVOL) — "
                "return_<n>, momentum_<n>, hvol_<n> signals",
            ],
            supported_signal_name_patterns=[
                "sma_<lookback>      (e.g. sma_50, sma_200)  — Simple Moving Average",
                "return_<lookback>   (e.g. return_252)        — N-bar price return lookback",
                "momentum_<lookback> (e.g. momentum_252)      — N-bar price momentum lookback",
                "rsi_<lookback>      (e.g. rsi_14)            — Relative Strength Index",
                "hvol_<lookback>     (e.g. hvol_63)           — Historical Volatility (log-return std)",
                "atr_<lookback>      (e.g. atr_14)            — Average True Range",
            ],
            supported_strategy_types=[
                "SMA crossover — long-only golden-cross / death-cross "
                "(requires two sma_<n> signals)",
                "Price-vs-SMA regime filter — long-only, enter when price > SMA, "
                "exit when price < SMA (requires one sma_<n> signal)",
                "Return/momentum lookback — long-only, enter when current close > "
                "close N bars ago, exit when current close ≤ close N bars ago "
                "(requires one return_<n> or momentum_<n> signal with integer lookback)",
                "RSI mean-reversion — enter when RSI < 30 (oversold), exit when RSI > 70 "
                "(overbought) (requires one or more rsi_<n> signals)",
                "Historical-volatility regime filter — enter when annualised vol < 20%, "
                "exit when > 30% (requires one or more hvol_<n> signals)",
                "ATR normalised filter — enter when ATR/price < 2%, exit when > 4% "
                "(requires one or more atr_<n> signals, default multiplier 2.0)",
                "Oscillator composite — any combination of rsi_<n>, hvol_<n>, atr_<n>, "
                "momentum_<n> signals (no SMA); AND entry (all signals agree), OR exit "
                "(any signal triggers exit)",
            ],
            supported_position_sizing=[
                "Fixed fraction: set max_position_pct to a constant value in (0, 1]",
                "Full position: max_position_pct = 1.0 (100% in position or flat)",
                "Equal weight: max_position_pct ≈ 1 / len(universe)",
            ],
            supported_rebalance_frequencies=[
                "event-driven",
                "daily",
            ],
            unsupported_features=[
                "Cross-sectional ranking (relative momentum across symbols)",
                "Non-integer-suffix signals "
                "(e.g. momentum_12m, rsi_fast — must use integer lookback, "
                "e.g. momentum_252, rsi_14)",
                "Boolean composite signals (price_above_sma200, etc.)",
                "Volatility-adjusted position sizing (ATR-sized positions)",
                "MACD, Bollinger Bands, EMA, ADX, Stochastic",
                "Multi-asset portfolio logic (correlation, relative momentum)",
                "SMA signals mixed with rsi/hvol/atr/momentum signals in one spec",
                "Short selling",
                "Options, futures, crypto",
                "Stop-loss enforcement (appears as comment only)",
                "Custom Python or external data sources",
                "Scheduled rebalancing (monthly, weekly, quarterly)",
            ],
            notes=[
                "Signal names MUST use integer lookbacks (e.g. rsi_14, hvol_63, sma_200). "
                "Non-integer suffixes (e.g. rsi_fast, momentum_12m) produce TODO stubs; "
                "no trades will execute.",
                "For SMA crossover: at least two SMA signals with different "
                "lookbacks are required (e.g. sma_50 and sma_200).",
                "For price-vs-SMA regime filter: one SMA signal is sufficient. "
                "entry_rules MUST mention 'price above SMA' (or 'close above SMA') "
                "and exit_rules MUST mention 'price below SMA' (or 'close below SMA').",
                "For pure return/momentum lookback: exactly one return_<n> or "
                "momentum_<n> signal is required. entry_rules MUST contain a "
                "positive-return keyword (positive, above, exceeds, greater). "
                "exit_rules MUST contain a non-positive-return keyword "
                "(negative, below, non-positive, zero, equal).",
                "For oscillator composite strategies: any mix of rsi_<n>, hvol_<n>, "
                "atr_<n>, and momentum_<n> signals (no SMA) is supported. Rule-prose "
                "checks are NOT required — signal names alone determine the strategy.",
                "RSI default thresholds: oversold=30 (entry), overbought=70 (exit).",
                "HVOL default thresholds: enter when annualised vol < 20%, exit when > 30%.",
                "ATR default: enter when ATR/price < 2%, exit when ATR/price > 4% "
                "(normalised; multiplier=2.0).",
                "entry_rules and exit_rules text becomes comments in generated code. "
                "The actual trading logic is driven by signal names — not by free-form prose.",
                "stop_loss_pct is stored in the spec and IR but not enforced at "
                "runtime in generated LEAN code.",
            ],
        )

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """Return a JSON-serializable representation."""
        return {
            "supported_universe_size": self.supported_universe_size,
            "supported_indicators": list(self.supported_indicators),
            "supported_signal_name_patterns": list(self.supported_signal_name_patterns),
            "supported_strategy_types": list(self.supported_strategy_types),
            "supported_position_sizing": list(self.supported_position_sizing),
            "supported_rebalance_frequencies": list(self.supported_rebalance_frequencies),
            "unsupported_features": list(self.unsupported_features),
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, data: dict) -> ExecutionCapabilities:
        """Reconstruct an ExecutionCapabilities from its serialized dict."""
        return cls(
            supported_universe_size=int(data["supported_universe_size"]),
            supported_indicators=list(data.get("supported_indicators", [])),
            supported_signal_name_patterns=list(
                data.get("supported_signal_name_patterns", [])
            ),
            supported_strategy_types=list(data.get("supported_strategy_types", [])),
            supported_position_sizing=list(data.get("supported_position_sizing", [])),
            supported_rebalance_frequencies=list(
                data.get("supported_rebalance_frequencies", [])
            ),
            unsupported_features=list(data.get("unsupported_features", [])),
            notes=list(data.get("notes", [])),
        )

    # ------------------------------------------------------------------
    # Prompt rendering
    # ------------------------------------------------------------------

    def to_prompt_text(self) -> str:
        """Return deterministic text describing execution constraints for LLM prompts.

        The output is a Markdown-formatted section ready to embed in a system
        or user prompt.  The same ExecutionCapabilities instance always produces
        the same string (no timestamps, no randomness).
        """
        lines: list[str] = []

        lines.append("## Execution Capabilities")
        lines.append("")
        lines.append(
            "The current Strategy Foundry LEAN generator supports a NARROW subset of "
            "strategies. You MUST generate StrategySpec objects that conform to these "
            "constraints. Strategies outside this subset will compile but execute zero "
            "trades."
        )
        lines.append("")

        lines.append("### Supported")
        lines.append("")
        lines.append(
            f"- **Universe size**: single-symbol only "
            f"(max {self.supported_universe_size} symbol per strategy)"
        )
        if self.supported_indicators:
            lines.append(
                "- **Indicators**: " + ", ".join(self.supported_indicators)
            )
        if self.supported_signal_name_patterns:
            lines.append("- **Signal naming (CRITICAL)**:")
            for pat in self.supported_signal_name_patterns:
                lines.append(f"  - `{pat}`")
        lines.append(
            "- **Minimum signals**: SMA crossover requires at least two SMA "
            "signals with different lookbacks. Price-vs-SMA regime filter and "
            "return/momentum lookback each require exactly one signal."
        )
        if self.supported_strategy_types:
            lines.append(
                "- **Strategy types**: " + "; ".join(self.supported_strategy_types)
            )
        if self.supported_position_sizing:
            lines.append("- **Position sizing**:")
            for ps in self.supported_position_sizing:
                lines.append(f"  - {ps}")
        if self.supported_rebalance_frequencies:
            lines.append(
                "- **Rebalance frequency**: "
                + ", ".join(f'"{f}"' for f in self.supported_rebalance_frequencies)
            )
        lines.append("")

        lines.append("### Not supported — DO NOT USE")
        lines.append("")
        for feat in self.unsupported_features:
            lines.append(f"- {feat}")
        lines.append("")

        if self.notes:
            lines.append("### Implementation notes")
            lines.append("")
            for note in self.notes:
                lines.append(f"- {note}")
            lines.append("")

        lines.append("### One strategy family per spec — signal family rules REQUIRED")
        lines.append("")
        lines.append(
            "Do NOT mix SMA signals with oscillator (rsi/hvol/atr) or momentum signals. "
            "Oscillator signals (rsi_<n>, hvol_<n>, atr_<n>) MAY be combined with "
            "momentum_<n> signals.  Mixing SMA with any other family causes the "
            "executability pre-flight to reject the spec and the backtest will not run."
        )
        lines.append("")
        lines.append("**Valid examples:**")
        lines.append("")
        lines.append("SMA crossover (two sma_<n> signals):")
        lines.append('  signals: [{"name": "sma_50", ...}, {"name": "sma_200", ...}]')
        lines.append('  entry_rules: "Buy when the 50-day SMA crosses above the 200-day SMA."')
        lines.append('  exit_rules:  "Sell when the 50-day SMA crosses below the 200-day SMA."')
        lines.append("")
        lines.append("Price-vs-SMA regime filter (one sma_<n> signal):")
        lines.append('  signals: [{"name": "sma_200", ...}]')
        lines.append('  entry_rules: "Enter long when price is above the 200-day SMA."')
        lines.append('  exit_rules:  "Exit when price falls below the 200-day SMA."')
        lines.append("")
        lines.append("Return/momentum lookback (one return_<n> or momentum_<n> signal):")
        lines.append('  signals: [{"name": "momentum_252", ...}]')
        lines.append('  entry_rules: "Enter long when the 252-day return is positive."')
        lines.append('  exit_rules:  "Exit when the 252-day return is non-positive."')
        lines.append("")
        lines.append("RSI mean-reversion (one rsi_<n> signal):")
        lines.append('  signals: [{"name": "rsi_14", ...}]')
        lines.append('  entry_rules: "Enter when RSI crosses below 30 (oversold)."')
        lines.append('  exit_rules:  "Exit when RSI rises above 70 (overbought)."')
        lines.append("")
        lines.append("Oscillator composite (rsi + hvol + momentum — no SMA):")
        lines.append('  signals: [{"name": "rsi_14", ...}, {"name": "hvol_63", ...}, {"name": "momentum_252", ...}]')
        lines.append('  entry_rules: "Enter when composite score agrees on long."')
        lines.append('  exit_rules:  "Exit when any signal says exit."')
        lines.append("")
        lines.append("**INVALID — do not generate:**")
        lines.append("")
        lines.append('  signals: [{"name": "momentum_252", ...}, {"name": "sma_200", ...}]')
        lines.append("  — REJECTED: mixed SMA and momentum families.")
        lines.append('  signals: [{"name": "rsi_14", ...}, {"name": "sma_200", ...}]')
        lines.append("  — REJECTED: mixed SMA and oscillator families.")
        lines.append("")

        return "\n".join(lines)
