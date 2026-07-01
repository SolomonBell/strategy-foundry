"""StrategyExecutabilityValidator — static analysis of LEAN code-generation support.

Checks whether a StrategySpec can be translated into *real* executable trading
logic by the current deterministic compiler and LEAN project generator.  No AI,
no backtest, no external calls, no filesystem access.

Supported signal families (produce real LEAN trading logic — no TODO stubs):

    sma_<integer>       → SMA crossover (two+ signals) or price-vs-SMA regime filter (one).
    return_<integer>    → N-bar price return lookback (long when positive).
    momentum_<integer>  → N-bar price momentum lookback (long when positive).
    rsi_<integer>       → RSI mean-reversion (enter <30 oversold, exit >70 overbought).
    hvol_<integer>      → Historical-volatility regime filter (enter <20% ann., exit >30%).
    atr_<integer>       → ATR normalised filter (enter ATR/price <2%, exit >4%).

Mixing SMA signals with any oscillator (rsi/hvol/atr) or momentum signals is not
supported — use a single signal family per spec.

Mixing oscillator signals together (rsi + hvol + atr + momentum, without SMA) is
supported and generates a composite AND-entry / OR-exit strategy.

Derivation:
    Signal patterns mirror lean.py detector regexes.
    rebalance_frequency is stored in the IR but not used in _build_lean_code().
    stop_loss_pct appears only as a comment (TODO) in the generated code.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.core.models import StrategySpec


# ---------------------------------------------------------------------------
# Constants — transcribed directly from lean.py
# ---------------------------------------------------------------------------

# Mirrors _detect_sma_signals()'s internal match expression.
_SMA_SIGNAL_RE = re.compile(r"^sma_\d+$")

# Rebalance frequencies whose actual behaviour matches the generated on_data
# (fires on every data bar):  "event-driven" matches exactly; "daily" matches
# when the data frequency is daily (the default).
_SUPPORTED_REBALANCE_FREQUENCIES: frozenset[str] = frozenset({"event-driven", "daily"})

# Prose patterns in entry/exit rules that imply logic the generator cannot emit.
_UNSUPPORTED_RULE_KEYWORDS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bcross[- ]?sectional\b", re.IGNORECASE), "cross-sectional logic"),
    (re.compile(r"\branking\b", re.IGNORECASE), "ranking logic"),
]

# Matches return_<integer> and momentum_<integer> signal names.
# Mirrors lean.py _MOMENTUM_SIGNAL_RE — maintained independently.
_MOMENTUM_SIGNAL_RE: re.Pattern[str] = re.compile(r"^(return|momentum)_(\d+)$")

# Oscillator signal patterns — mirrors lean.py detector regexes.
_RSI_SIGNAL_RE: re.Pattern[str] = re.compile(r"^rsi_(\d+)$")
_HVOL_SIGNAL_RE: re.Pattern[str] = re.compile(r"^hvol_(\d+)$")
_ATR_SIGNAL_RE: re.Pattern[str] = re.compile(r"^atr_(\d+)$")

# Keywords confirming positive-return entry intent.
_MOMENTUM_ENTRY_KEYWORDS: frozenset[str] = frozenset(
    {"positive", "above", "exceeds", "greater"}
)
# Keywords confirming negative/zero-return exit intent.
_MOMENTUM_EXIT_KEYWORDS: frozenset[str] = frozenset(
    {"negative", "below", "non-positive", "zero", "equal"}
)


def _is_momentum_lookback_spec(entry_rules: str, exit_rules: str) -> bool:
    """True when spec entry/exit rules express momentum direction intent.

    Entry must mention 'positive', 'above', 'exceeds', or 'greater'.
    Exit must mention 'negative', 'below', 'non-positive', 'zero', or 'equal'.
    Paired with a return_<n>/momentum_<n> signal, this confirms the spec is a
    price-vs-N-bar-ago-close (momentum lookback) strategy.
    """
    entry_lower = entry_rules.lower()
    exit_lower = exit_rules.lower()
    return any(kw in entry_lower for kw in _MOMENTUM_ENTRY_KEYWORDS) and any(
        kw in exit_lower for kw in _MOMENTUM_EXIT_KEYWORDS
    )


# Keywords indicating price-vs-SMA intent (not SMA-vs-SMA crossover).
# Mirrors lean.py _REGIME_PRICE_KEYWORDS — maintained independently.
_REGIME_PRICE_KEYWORDS: frozenset[str] = frozenset({"price", "close"})


def _is_price_vs_sma_regime_spec(entry_rules: str, exit_rules: str) -> bool:
    """True when spec entry/exit rules express price-vs-SMA regime filter intent.

    Requires 'above' + ('price' or 'close') in entry_rules, and 'below' +
    ('price' or 'close') in exit_rules.  This distinguishes "price above SMA"
    (regime filter) from "fast SMA crosses above slow SMA" (crossover intent).
    """
    entry_lower = entry_rules.lower()
    exit_lower = exit_rules.lower()
    entry_above = "above" in entry_lower and any(
        kw in entry_lower for kw in _REGIME_PRICE_KEYWORDS
    )
    exit_below = "below" in exit_lower and any(
        kw in exit_lower for kw in _REGIME_PRICE_KEYWORDS
    )
    return entry_above and exit_below


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class ExecutabilityValidationResult:
    """Outcome of a static executability check.

    Attributes:
        executable:           True when the spec can produce real trading logic.
        errors:               Blocking issues (every error → executable = False).
        warnings:             Non-blocking concerns (code runs, but is incomplete).
        supported_features:   Features the generator CAN implement for this spec.
        unsupported_features: Features the spec requires that the generator CANNOT
                              implement (produces TODO stubs or ignores entirely).
    """

    executable: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    supported_features: list[str] = field(default_factory=list)
    unsupported_features: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "executable": self.executable,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "supported_features": list(self.supported_features),
            "unsupported_features": list(self.unsupported_features),
        }

    @classmethod
    def from_dict(cls, data: dict) -> ExecutabilityValidationResult:
        return cls(
            executable=bool(data["executable"]),
            errors=list(data.get("errors", [])),
            warnings=list(data.get("warnings", [])),
            supported_features=list(data.get("supported_features", [])),
            unsupported_features=list(data.get("unsupported_features", [])),
        )


# ---------------------------------------------------------------------------
# Validator
# ---------------------------------------------------------------------------


class StrategyExecutabilityValidator:
    """Validates whether a StrategySpec is supported by the current compiler/generator.

    Checks signal names, signal count, rebalance frequency, stop-loss, and
    rule prose for patterns the generator cannot implement.  Does not run any
    code, touch the filesystem, or call external services.

    Usage::

        result = StrategyExecutabilityValidator().validate(spec)
        if not result.executable:
            for err in result.errors:
                print(f"  ERROR: {err}")
    """

    def validate(self, spec: StrategySpec) -> ExecutabilityValidationResult:
        """Check executability of *spec* against the current LEAN generator.

        Returns:
            ExecutabilityValidationResult with executable=True only when the
            generator can produce real trading logic for this spec.
        """
        errors: list[str] = []
        warnings: list[str] = []
        supported: list[str] = []
        unsupported: list[str] = []

        # ------------------------------------------------------------------
        # 1. Signal analysis
        #    Signals are classified into four families:
        #      • SMA        — name matches ^sma_\d+$
        #      • Momentum   — name matches ^(return|momentum)_\d+$
        #      • Oscillator — name matches ^(rsi|hvol|atr)_\d+$
        #      • Unknown    — anything else → TODO stub, no trades execute
        #
        #    Supported execution paths:
        #      • SMA × 2+               → golden-cross / death-cross crossover
        #      • SMA × 1                → price-vs-SMA regime filter (if rules match)
        #      • Momentum × 1, no SMA  → rolling-window lookback (if rules match)
        #      • Oscillator (any count) → composite AND-entry / OR-exit strategy
        #        (momentum may be mixed with oscillator signals — no SMA allowed)
        #
        #    Mixing SMA with any other family is not supported.
        # ------------------------------------------------------------------
        sma_signals = []
        momentum_signals = []
        oscillator_signals = []  # rsi_<n>, hvol_<n>, atr_<n>

        if not spec.signals:
            errors.append(
                "No signals defined; the generator emits only a TODO stub in "
                "on_data — no trades will execute."
            )
            unsupported.append("No signals defined")
        else:
            for sig in spec.signals:
                if _SMA_SIGNAL_RE.match(sig.name):
                    sma_signals.append(sig)
                    supported.append(
                        f"SMA signal: {sig.name} (lookback {sig.lookback})"
                    )
                elif _MOMENTUM_SIGNAL_RE.match(sig.name):
                    momentum_signals.append(sig)
                elif (
                    _RSI_SIGNAL_RE.match(sig.name)
                    or _HVOL_SIGNAL_RE.match(sig.name)
                    or _ATR_SIGNAL_RE.match(sig.name)
                ):
                    oscillator_signals.append(sig)
                    supported.append(
                        f"Oscillator signal: {sig.name} (lookback {sig.lookback})"
                    )
                else:
                    errors.append(
                        f"Signal '{sig.name}' does not match any supported "
                        f"pattern (sma_<integer>, return_<integer>, momentum_<integer>, "
                        f"rsi_<integer>, hvol_<integer>, or atr_<integer>); the generator "
                        f"emits a TODO stub — no real indicator or trading logic is "
                        f"produced for this signal."
                    )
                    unsupported.append(f"Unsupported signal: {sig.name}")

                if hasattr(sig, "condition") and sig.condition is not None:
                    cond = sig.condition
                    rhs = (
                        f"sma({sig.name}, {cond.sma_lookback})"
                        if cond.sma_lookback is not None
                        else str(cond.threshold)
                    )
                    supported.append(f"Signal condition: {sig.name} {cond.operator} {rhs}")

            has_oscillator = bool(oscillator_signals)

            if sma_signals and (momentum_signals or has_oscillator):
                # SMA mixed with any other family — not supported.
                mixed_names = [s.name for s in momentum_signals + oscillator_signals]
                errors.append(
                    "Mixed SMA and oscillator/momentum signals are not supported; "
                    "use SMA signals (sma_<n>) alone for crossover or regime filter "
                    "strategies, or use oscillator/momentum signals without SMA — "
                    f"conflicting signals: {', '.join(mixed_names)}."
                )
                for sig in momentum_signals + oscillator_signals:
                    unsupported.append(
                        f"Signal mixed with SMA (unsupported): {sig.name}"
                    )

            elif sma_signals:
                # SMA-only path: crossover (≥2) or regime filter (1 SMA).
                if len(sma_signals) == 1:
                    if _is_price_vs_sma_regime_spec(spec.entry_rules, spec.exit_rules):
                        supported.append(
                            f"Price-vs-SMA regime filter "
                            f"(single SMA: {sma_signals[0].name})"
                        )
                    else:
                        errors.append(
                            f"Only one SMA signal ({sma_signals[0].name}); crossover "
                            "logic requires at least two SMA signals with different "
                            "lookbacks. For a price-vs-SMA regime filter, entry_rules "
                            "must mention 'price above SMA' and exit_rules must mention "
                            "'price below SMA'."
                        )
                        unsupported.append(
                            f"SMA crossover logic (only {sma_signals[0].name} found, "
                            "need two)"
                        )
                else:
                    supported.append("SMA crossover (golden-cross / death-cross)")

            elif has_oscillator and not errors:
                # Oscillator composite path — momentum may be mixed in without SMA.
                # No rule-prose check required: signal names alone determine the path.
                for sig in momentum_signals:
                    supported.append(
                        f"Momentum signal (oscillator composite): {sig.name} "
                        f"(lookback {sig.lookback})"
                    )
                supported.append(
                    "Oscillator composite strategy (AND entry / OR exit)"
                )

            elif momentum_signals and not errors:
                # Pure return/momentum-only path; no prior unknown-signal errors.
                if (
                    len(momentum_signals) == 1
                    and _is_momentum_lookback_spec(spec.entry_rules, spec.exit_rules)
                ):
                    sig = momentum_signals[0]
                    m = _MOMENTUM_SIGNAL_RE.match(sig.name)
                    lookback = int(m.group(2))
                    supported.append(
                        f"Return/momentum lookback "
                        f"({sig.name}, {lookback}-bar window)"
                    )
                else:
                    if len(momentum_signals) != 1:
                        errors.append(
                            "Return/momentum lookback supports exactly one "
                            f"momentum signal; {len(momentum_signals)} found."
                        )
                    else:
                        errors.append(
                            f"Signal '{momentum_signals[0].name}' is a valid "
                            "return/momentum signal name, but entry/exit rules "
                            "do not clearly express momentum direction. "
                            "entry_rules must contain a positive-return keyword "
                            "(positive, above, exceeds, greater) and exit_rules "
                            "must contain a non-positive-return keyword "
                            "(negative, below, non-positive, zero, equal)."
                        )
                    for sig in momentum_signals:
                        unsupported.append(f"Return/momentum signal: {sig.name}")

            elif momentum_signals:
                # Momentum signals present but unknown signals already caused errors.
                for sig in momentum_signals:
                    unsupported.append(f"Return/momentum signal: {sig.name}")

        # ------------------------------------------------------------------
        # 2. Rebalance frequency
        #    lean.py does not read rebalance_frequency when building on_data.
        #    The algorithm fires on every data bar (event-driven).  Any other
        #    declared frequency is ignored at the code level.
        # ------------------------------------------------------------------
        raw_freq = (spec.rebalance_frequency or "").strip()
        freq_lower = raw_freq.lower()
        if freq_lower in _SUPPORTED_REBALANCE_FREQUENCIES:
            supported.append(f"Rebalance frequency: {raw_freq}")
        elif raw_freq:
            warnings.append(
                f"Rebalance frequency '{raw_freq}' is not implemented in the "
                "generated LEAN code; the algorithm fires on every data bar "
                "(event-driven) regardless of this setting."
            )
            unsupported.append(f"Rebalance frequency: {raw_freq}")

        # ------------------------------------------------------------------
        # 3. Stop-loss enforcement
        #    lean.py emits stop_loss_pct only as a comment.  No runtime guard
        #    is wired.
        # ------------------------------------------------------------------
        if spec.stop_loss_pct is not None:
            pct_str = f"{abs(spec.stop_loss_pct) * 100:.1f}%"
            warnings.append(
                f"Stop-loss ({pct_str}) is not enforced in the generated code; "
                "it appears as a comment only — implement manually before live use."
            )
            unsupported.append("Stop-loss enforcement")

        # ------------------------------------------------------------------
        # 4. Multi-symbol universe
        #    lean.py does generate per-symbol indicator dicts (executable), but
        #    no cross-asset logic (correlation, relative momentum, etc.) is
        #    possible with the current generator.
        # ------------------------------------------------------------------
        if len(spec.universe) > 1:
            warnings.append(
                f"Multi-symbol universe ({len(spec.universe)} symbols); the "
                "generator creates independent per-symbol SMA indicators with "
                "no cross-asset logic."
            )
            supported.append(
                f"Multi-symbol execution ({len(spec.universe)} symbols, "
                "independent per-symbol SMA)"
            )

        # ------------------------------------------------------------------
        # 5. Volatility-adjusted sizing
        #    lean.py uses max_position_pct as a fixed fraction.  Volatility-
        #    adaptive sizing is not implemented.
        # ------------------------------------------------------------------
        sizing_lower = spec.position_sizing.lower()
        if any(
            kw in sizing_lower
            for kw in ("volatility", "vol-adj", "vol_adj", "vol adjusted", "vol-adjusted")
        ):
            warnings.append(
                "Position sizing text references volatility adjustment, which is "
                "not implemented; a fixed max_position_pct fraction is used instead."
            )
            unsupported.append("Volatility-adjusted position sizing")

        # ------------------------------------------------------------------
        # 6. Unsupported rule-prose patterns
        #    entry_rules and exit_rules become comments in generated code.
        #    Prose referencing cross-sectional or ranking logic signals a
        #    gap between intent and what will actually execute.
        # ------------------------------------------------------------------
        rules_text = f"{spec.entry_rules} {spec.exit_rules}"
        seen_labels: set[str] = set()
        for pattern, label in _UNSUPPORTED_RULE_KEYWORDS:
            if pattern.search(rules_text) and label not in seen_labels:
                seen_labels.add(label)
                warnings.append(
                    f"Entry/exit rules reference '{label}', which is not "
                    "implemented in the generated LEAN code; these rules appear "
                    "as comments only."
                )
                unsupported.append(f"Rule logic: {label}")

        # ------------------------------------------------------------------
        # Verdict
        # ------------------------------------------------------------------
        executable = len(errors) == 0

        return ExecutabilityValidationResult(
            executable=executable,
            errors=errors,
            warnings=warnings,
            supported_features=supported,
            unsupported_features=unsupported,
        )
