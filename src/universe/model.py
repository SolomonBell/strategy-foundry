"""UniverseModel — structured representation of an investable universe.

Answers the question: which securities should this strategy trade?

Separates universe selection from portfolio construction (PortfolioModel),
risk constraints (RiskModel), and execution (ExecutionModel).

Supported universe types:
    single_symbol  — exactly one ticker (e.g. "SPY").
    etf_basket     — a curated set of ETFs.
    sector_etf     — sector-focused ETF collection.
    manual_list    — arbitrary hand-picked ticker list.

All symbols are stored and validated as uppercase strings.  Factory classmethods
normalise casing automatically.

Classes:
    UniverseModel              Structured investable universe specification.
    UniverseModelValidator     Validates a UniverseModel instance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_SUPPORTED_UNIVERSE_TYPES: frozenset[str] = frozenset(
    {"single_symbol", "etf_basket", "sector_etf", "manual_list"}
)


# ---------------------------------------------------------------------------
# UniverseModel
# ---------------------------------------------------------------------------


@dataclass
class UniverseModel:
    """Structured investable universe specification.

    Attributes:
        name:             Human-readable identifier (required, non-empty).
        description:      Description of the universe and its rationale.
        universe_type:    One of: "single_symbol", "etf_basket", "sector_etf",
                          "manual_list".
        symbols:          Ordered list of uppercase ticker symbols.
        benchmark:        Benchmark ticker for performance comparison.
                          Defaults to the first symbol when not provided.
        selection_rules:  Optional extra criteria used by the universe builder
                          (e.g. liquidity filters, market-cap thresholds).
        tags:             Free-form labels for filtering and discovery.
    """

    name: str
    description: str
    universe_type: str
    symbols: list[str]
    benchmark: str | None = None
    selection_rules: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        # Default benchmark to first symbol if symbols are present and benchmark unset.
        if self.benchmark is None and self.symbols:
            self.benchmark = self.symbols[0]

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate(self) -> list[str]:
        """Return a list of error strings.  Empty list means valid."""
        errors: list[str] = []

        if self.universe_type not in _SUPPORTED_UNIVERSE_TYPES:
            errors.append(
                f"universe_type must be one of "
                f"{sorted(_SUPPORTED_UNIVERSE_TYPES)}, got {self.universe_type!r}"
            )

        if not self.symbols:
            errors.append("symbols must be non-empty")
        else:
            # Uppercase check
            bad_case = [s for s in self.symbols if s != s.upper()]
            if bad_case:
                errors.append(
                    f"all symbols must be uppercase; got: {bad_case}"
                )

            # Duplicate check
            seen: set[str] = set()
            dupes: list[str] = []
            for s in self.symbols:
                if s in seen:
                    dupes.append(s)
                seen.add(s)
            if dupes:
                errors.append(
                    f"duplicate symbols found: {dupes}"
                )

            # single_symbol type constraint
            if (
                not errors  # only check if symbols are otherwise valid
                and self.universe_type == "single_symbol"
                and len(self.symbols) != 1
            ):
                errors.append(
                    f"single_symbol universe requires exactly one symbol, "
                    f"got {len(self.symbols)}: {self.symbols}"
                )

        return errors

    def validate_warnings(self) -> list[str]:
        """Return non-blocking warnings (e.g. benchmark outside universe)."""
        warnings: list[str] = []
        if (
            self.benchmark is not None
            and self.symbols
            and self.benchmark not in self.symbols
        ):
            warnings.append(
                f"benchmark {self.benchmark!r} is not in symbols {self.symbols}; "
                "consider adding it or choosing a symbol from the universe"
            )
        return warnings

    @property
    def valid(self) -> bool:
        """True when validate() returns no errors."""
        return len(self.validate()) == 0

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "universe_type": self.universe_type,
            "symbols": list(self.symbols),
            "benchmark": self.benchmark,
            "selection_rules": dict(self.selection_rules),
            "tags": list(self.tags),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UniverseModel:
        symbols = list(data["symbols"])
        benchmark = data.get("benchmark")
        return cls(
            name=str(data["name"]),
            description=str(data.get("description", "")),
            universe_type=str(data["universe_type"]),
            symbols=symbols,
            benchmark=benchmark if benchmark is not None else (symbols[0] if symbols else None),
            selection_rules=dict(data.get("selection_rules") or {}),
            tags=list(data.get("tags") or []),
        )

    # ------------------------------------------------------------------
    # Factory classmethods
    # ------------------------------------------------------------------

    @classmethod
    def create_single_symbol(cls, symbol: str) -> UniverseModel:
        """Create a single-symbol universe, normalising the ticker to uppercase.

        Args:
            symbol: Ticker string (case-insensitive, whitespace stripped).

        Returns:
            A valid UniverseModel with universe_type="single_symbol".

        Raises:
            ValueError: If the symbol is empty after stripping.
        """
        normalised = symbol.strip().upper()
        if not normalised:
            raise ValueError("symbol must be a non-empty string")
        return cls(
            name=f"{normalised.lower()}-universe",
            description=f"Single-symbol universe: {normalised}.",
            universe_type="single_symbol",
            symbols=[normalised],
            benchmark=normalised,
        )

    @classmethod
    def create_etf_basket(
        cls,
        symbols: list[str],
        name: str | None = None,
        description: str | None = None,
    ) -> UniverseModel:
        """Create an ETF-basket universe, normalising and deduplicating symbols.

        Args:
            symbols:     Ticker strings (case-insensitive, whitespace stripped).
            name:        Optional model name; auto-generated if omitted.
            description: Optional description; auto-generated if omitted.

        Returns:
            A UniverseModel with universe_type="etf_basket" and deduplicated
            uppercase symbols.
        """
        seen: set[str] = set()
        normalised: list[str] = []
        for s in symbols:
            upper = s.strip().upper()
            if upper and upper not in seen:
                normalised.append(upper)
                seen.add(upper)

        auto_name = name or "etf-basket"
        auto_desc = description or f"ETF basket: {', '.join(normalised)}."
        return cls(
            name=auto_name,
            description=auto_desc,
            universe_type="etf_basket",
            symbols=normalised,
            benchmark=normalised[0] if normalised else None,
        )
