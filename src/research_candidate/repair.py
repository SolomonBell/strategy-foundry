"""ResearchCandidateRepairService — deterministic constraint repair before validation.

Repairs a small set of recoverable issues that the LLM commonly generates
and that the validator rejects as hard errors.  Runs after parsing and
before ResearchCandidateValidator so that repaired candidates pass validation
without weakening the validator.

Repairs performed (in order):
    1. portfolio_model.constraints.min_position_pct <= 0 → 0.01
    2. universe_model: fill empty symbols from catalog by name
    3. universe_model: normalize symbols to uppercase, remove duplicates, default benchmark
    4. portfolio_model.selection_value <= 0 for any selection method:
         TOP_N      → 2 (multi-symbol universe) or 1 (single-symbol)
                      (runs after 2-3 so catalog-filled symbols are available)
                      (left unrepaired when universe size cannot be determined)
         THRESHOLD  → 0.5  (midpoint of valid (0, 1] range)
         TOP_PERCENT → 20.0  (top 20%; valid range is (0, 100])
    5. alpha_model factor weights with any negative values → take abs()
    6. alpha_model: multiple MOMENTUM/RETURN_LOOKBACK factors (no oscillators
       present) → keep highest-weight factor, remove others
    7. alpha_model factor weights whose abs-sum differs from 1.0 by > 0.05 → normalize

Issues NOT repaired (left for the validator to flag as errors):
    - Unsupported factor types
    - Missing required models
    - Missing or invalid universe
    - Invalid date ranges
    - Impossible execution models
    - Factor weights that are exactly 0 (weight=0 is a hard validator error)
    - Multiple momentum signals when oscillator signals are also present
      (oscillator composite path allows them; no repair needed)
    - selection_value <= 0 for TOP_N when universe size cannot be determined
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.alpha.model import AlphaFactorType
from src.portfolio.model import PortfolioSelectionMethod
from src.research_candidate.model import ResearchCandidate
from src.universe.model import UniverseModel


_MIN_POSITION_PCT_DEFAULT: float = 0.01
_WEIGHT_SUM_TOLERANCE: float = 0.05  # mirrors AlphaModelValidator._WEIGHT_SUM_TOLERANCE

# The "pure momentum" signal family.  The executability validator requires
# exactly one signal from this set when no oscillators are present.
_MOMENTUM_FAMILY: frozenset[AlphaFactorType] = frozenset(
    {AlphaFactorType.MOMENTUM, AlphaFactorType.RETURN_LOOKBACK}
)

# Oscillator signals that unlock the composite execution path, which allows
# multiple momentum signals alongside them.
_OSCILLATOR_FAMILY: frozenset[AlphaFactorType] = frozenset(
    {AlphaFactorType.RSI, AlphaFactorType.HISTORICAL_VOLATILITY, AlphaFactorType.ATR}
)


@dataclass
class ResearchCandidateRepairResult:
    """Outcome of a single repair pass.

    Attributes:
        candidate: The (potentially modified) ResearchCandidate.  The same
                   object passed to repair() — fields may have been mutated.
        warnings:  Human-readable descriptions of every repair applied.
                   Empty when no repairs were needed.
    """

    candidate: ResearchCandidate
    warnings: list[str] = field(default_factory=list)

    @property
    def repaired(self) -> bool:
        return bool(self.warnings)


class ResearchCandidateRepairService:
    """Deterministic repair of a ResearchCandidate before structural validation.

    Mutates the candidate in place and records each repair as a warning.
    Calling repair() on an already-valid candidate is a no-op (no mutations,
    no warnings).

    Usage::

        result = ResearchCandidateRepairService().repair(candidate)
        if result.repaired:
            for w in result.warnings:
                print(f"  REPAIRED: {w}")
    """

    def repair(self, candidate: ResearchCandidate) -> ResearchCandidateRepairResult:
        """Apply all deterministic repairs to *candidate*.

        Args:
            candidate: A newly-parsed ResearchCandidate (modified in place).

        Returns:
            ResearchCandidateRepairResult with the (possibly modified) candidate
            and a list of repair warnings.
        """
        warnings: list[str] = []

        self._repair_min_position_pct(candidate, warnings)
        self._repair_catalog_lookup(candidate, warnings)   # fills empty symbols from catalog
        self._repair_universe_model(candidate, warnings)   # normalises case + benchmark
        self._repair_selection_value(candidate, warnings)  # needs symbols from above two
        self._repair_negative_weights(candidate, warnings)
        self._repair_momentum_family(candidate, warnings)
        self._repair_weight_normalization(candidate, warnings)

        return ResearchCandidateRepairResult(candidate=candidate, warnings=warnings)

    # ------------------------------------------------------------------
    # Repair 1: min_position_pct <= 0
    # ------------------------------------------------------------------

    def _repair_min_position_pct(
        self, candidate: ResearchCandidate, warnings: list[str]
    ) -> None:
        c = candidate.portfolio_model.constraints
        if c.min_position_pct <= 0:
            original = c.min_position_pct
            c.min_position_pct = _MIN_POSITION_PCT_DEFAULT
            warnings.append(
                f"repaired portfolio_model.constraints.min_position_pct "
                f"from {original} to {_MIN_POSITION_PCT_DEFAULT}"
            )

    # ------------------------------------------------------------------
    # Repair 2: portfolio_model.selection_value <= 0
    # ------------------------------------------------------------------

    def _repair_selection_value(
        self, candidate: ResearchCandidate, warnings: list[str]
    ) -> None:
        """Repair selection_value <= 0 for all selection methods.

        Per-method repair rules:
            TOP_N:       infer from universe size (≥ 2 → 2, == 1 → 1).
                         Requires at least one non-empty symbol source; leaves
                         the value untouched when universe size is unknown so
                         the validator can raise a hard error with full context.
            THRESHOLD:   repair to 0.5 — midpoint of the valid (0, 1] range
                         and the natural default for a normalised score gate.
            TOP_PERCENT: repair to 20.0 — top 20% is a sensible percentage
                         default; the valid range is (0, 100].

        Precedence for TOP_N universe size:
            1. candidate.universe_model.symbols (normalised from LLM or catalog)
            2. candidate.portfolio_model.universe (stamped from input before repair)
        """
        pm = candidate.portfolio_model
        if pm.selection_value > 0:
            return

        method = pm.selection_method

        if method == PortfolioSelectionMethod.TOP_N:
            um = candidate.universe_model
            if um is not None and um.symbols:
                universe_size = len(um.symbols)
            elif pm.universe:
                universe_size = len(pm.universe)
            else:
                return  # cannot infer safely; leave for validator
            original = pm.selection_value
            repaired = 2 if universe_size >= 2 else 1
            pm.selection_value = float(repaired)
            warnings.append(
                f"repaired portfolio_model.selection_value from {original} to {repaired} "
                f"for top_n selection"
            )

        elif method == PortfolioSelectionMethod.THRESHOLD:
            original = pm.selection_value
            pm.selection_value = 0.5
            warnings.append(
                f"repaired portfolio_model.selection_value from {original} to 0.5 "
                f"for threshold selection"
            )

        elif method == PortfolioSelectionMethod.TOP_PERCENT:
            original = pm.selection_value
            pm.selection_value = 20.0
            warnings.append(
                f"repaired portfolio_model.selection_value from {original} to 20.0 "
                f"for top_percent selection"
            )

    # ------------------------------------------------------------------
    # Repair 4: factor weights — negative → abs
    # ------------------------------------------------------------------

    def _repair_negative_weights(
        self, candidate: ResearchCandidate, warnings: list[str]
    ) -> None:
        factors = candidate.alpha_model.factors
        if not factors:
            return

        # Any negative weight → take absolute values.
        # Condition: all weights nonzero (weight=0 is a hard validator error;
        # leave it untouched so the validator can report it).
        has_negative = any(f.weight < 0 for f in factors)
        all_nonzero = all(f.weight != 0 for f in factors)
        if has_negative and all_nonzero:
            original_weights = [f.weight for f in factors]
            for f in factors:
                f.weight = abs(f.weight)
            warnings.append(
                f"repaired alpha_model: negative factor weights "
                f"{original_weights!r} → converted to absolute values"
            )

    # ------------------------------------------------------------------
    # Repair 5: multiple MOMENTUM/RETURN_LOOKBACK factors → keep one
    # ------------------------------------------------------------------

    def _repair_momentum_family(
        self, candidate: ResearchCandidate, warnings: list[str]
    ) -> None:
        """Remove excess MOMENTUM/RETURN_LOOKBACK factors, keeping the highest-weight one.

        Only fires when oscillator-family signals are absent; the oscillator
        composite path in the executability validator allows multiple momentum
        signals alongside oscillators, so no repair is needed in that case.
        """
        factors = candidate.alpha_model.factors
        momentum_factors = [f for f in factors if f.factor_type in _MOMENTUM_FAMILY]
        oscillator_factors = [f for f in factors if f.factor_type in _OSCILLATOR_FAMILY]

        if len(momentum_factors) <= 1 or oscillator_factors:
            return

        winner = max(momentum_factors, key=lambda f: abs(f.weight))
        winner_id = id(winner)
        removed = [f for f in momentum_factors if id(f) != winner_id]
        removed_names = [f.name for f in removed]

        candidate.alpha_model.factors = [
            f for f in factors
            if f.factor_type not in _MOMENTUM_FAMILY or id(f) == winner_id
        ]

        warnings.append(
            f"removed extra momentum/lookback factor(s) {removed_names!r}; "
            f"kept highest-weight factor '{winner.name}'"
        )

    # ------------------------------------------------------------------
    # Repair 6: factor weights — normalize to sum 1.0
    # ------------------------------------------------------------------

    def _repair_weight_normalization(
        self, candidate: ResearchCandidate, warnings: list[str]
    ) -> None:
        factors = candidate.alpha_model.factors
        if not factors:
            return

        total_abs = sum(abs(f.weight) for f in factors)
        if total_abs > 0 and abs(total_abs - 1.0) > _WEIGHT_SUM_TOLERANCE:
            original_weights = [f.weight for f in factors]
            for f in factors:
                f.weight = abs(f.weight) / total_abs
            warnings.append(
                f"repaired alpha_model: factor weights {original_weights!r} "
                f"(abs sum {total_abs:.4f}) normalized to sum to 1.0"
            )

    # ------------------------------------------------------------------
    # Repair 7: universe_model — fill empty symbols from catalog by name
    # ------------------------------------------------------------------

    def _repair_catalog_lookup(
        self, candidate: ResearchCandidate, warnings: list[str]
    ) -> None:
        """If universe_model.name matches a catalog basket and symbols is empty, fill it.

        Only fires when symbols is an empty list.  Non-empty symbol lists are
        left as-is (even if they differ from the catalog) so the validator can
        report any unknown symbols as hard errors.  Unknown symbols are never
        silently replaced with SPY.
        """
        um: UniverseModel | None = candidate.universe_model
        if um is None or um.symbols:
            return

        from src.universe.catalog import _CATALOG  # noqa: PLC0415

        catalog_um = _CATALOG.get(um.name)
        if catalog_um is None:
            return

        um.symbols = list(catalog_um.symbols)
        if um.benchmark is None:
            um.benchmark = catalog_um.benchmark
        warnings.append(
            f"repaired universe_model: filled empty symbols for catalog basket "
            f"{um.name!r} with {um.symbols!r}"
        )

    # ------------------------------------------------------------------
    # Repair 8: universe_model — normalize symbols and default benchmark
    # ------------------------------------------------------------------

    def _repair_universe_model(
        self, candidate: ResearchCandidate, warnings: list[str]
    ) -> None:
        """Normalise symbols to uppercase, remove duplicates, default benchmark.

        Only fires when candidate.universe_model is set.  Never repairs an
        empty symbol list (that is a hard validator error, not a safe repair).
        """
        um: UniverseModel | None = candidate.universe_model
        if um is None:
            return

        # Normalise to uppercase and deduplicate, preserving order.
        seen: set[str] = set()
        normalised: list[str] = []
        for s in um.symbols:
            upper = s.strip().upper()
            if upper and upper not in seen:
                normalised.append(upper)
                seen.add(upper)

        if normalised != um.symbols:
            original = list(um.symbols)
            um.symbols = normalised
            warnings.append(
                f"repaired universe_model: symbols {original!r} "
                f"→ normalised to {normalised!r}"
            )

        # Default benchmark to first symbol if missing.
        if um.benchmark is None and um.symbols:
            um.benchmark = um.symbols[0]
            warnings.append(
                f"repaired universe_model: missing benchmark defaulted "
                f"to first symbol {um.benchmark!r}"
            )
