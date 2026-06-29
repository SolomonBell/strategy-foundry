"""StrategyExecutabilityValidator — static analysis of LEAN code-generation support.

Checks whether a StrategySpec can be translated into *real* executable trading
logic by the current deterministic compiler and LEAN project generator.  No AI,
no backtest, no external calls, no filesystem access.

The current LEAN generator (src/generators/lean.py) supports one pattern:

    Two or more signals whose names match ``sma_<integer>`` (e.g. sma_50, sma_200)
    → generates a golden-cross / death-cross on_data body with live set_holdings /
      liquidate calls.

All other signal types emit TODO stubs — the generated algorithm compiles but
executes zero trades.  This validator surfaces those gaps before an expensive
LEAN/Docker run is attempted.

Derivation:
    _detect_sma_signals() in lean.py uses re.match(r"^sma_<n>$", s.name).
    _lean_ondata_single / _lean_ondata_multi require len(sma_sigs) >= 2.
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
        #    Signals are classified into three categories:
        #      • SMA   — name matches ^sma_\d+$
        #      • Momentum — name matches ^(return|momentum)_\d+$
        #      • Unknown — anything else → TODO stub, no trades execute
        #
        #    Supported execution paths:
        #      • SMA × 2+  → golden-cross / death-cross crossover
        #      • SMA × 1   → price-vs-SMA regime filter (if rules match)
        #      • Momentum × 1, no SMA → rolling-window lookback (if rules match)
        #
        #    Mixed SMA + momentum in one spec is not supported.
        # ------------------------------------------------------------------
        sma_signals = []
        momentum_signals = []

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
                else:
                    errors.append(
                        f"Signal '{sig.name}' does not match any supported "
                        f"pattern (sma_<integer>, return_<integer>, or "
                        f"momentum_<integer>); the generator emits a TODO "
                        f"stub — no real indicator or trading logic is produced "
                        f"for this signal."
                    )
                    unsupported.append(f"Unsupported signal: {sig.name}")

            if sma_signals and momentum_signals:
                # Mixed types — no combined strategy is supported.
                errors.append(
                    "Mixed SMA and return/momentum signals are not supported; "
                    "use either SMA signals (sma_<n>) for crossover or regime "
                    "filter strategies, or return/momentum signals "
                    "(return_<n> / momentum_<n>) for lookback strategies — not both."
                )
                for sig in momentum_signals:
                    unsupported.append(
                        f"Return/momentum signal (mixed with SMA): {sig.name}"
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

            elif momentum_signals and not errors:
                # Return/momentum-only path; no prior unknown-signal errors.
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
