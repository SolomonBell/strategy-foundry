"""Phase 20D — ResearchCandidateRepairService deterministic constraint repair.

Tests:
  A. min_position_pct repairs (0 → 0.01, negative → 0.01, valid → unchanged).
  B. Factor weight repairs (negative → abs, not-summing → normalize).
  C. Combined repairs — min_position_pct + weights fixed together.
  D. Valid candidate passes through without modification or warnings.
  E. Unrepaired issues are left for the validator to catch.
  F. Determinism — same input yields same output.
  G. Integration — AIResearchCandidateGenerationService wires repair before validate.
"""

from __future__ import annotations

import uuid

import pytest

from src.alpha.model import AlphaFactor, AlphaFactorType, AlphaModel
from src.llm.ai_research_candidate_service import (
    AIResearchCandidateGenerationService,
)
from src.llm.contracts import StrategyGenerationInput
from src.portfolio.model import PortfolioConstraints, PortfolioModel
from src.research_candidate.model import (
    ResearchCandidate,
    ResearchCandidateValidator,
)
from src.research_candidate.repair import (
    ResearchCandidateRepairResult,
    ResearchCandidateRepairService,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_candidate(
    *,
    min_position_pct: float = 0.02,
    max_position_pct: float = 0.10,
    factor_weights: list[float] | None = None,
) -> ResearchCandidate:
    """Build a minimal valid ResearchCandidate.

    Allows overriding constraints and factor weights for targeted repair tests.
    """
    if factor_weights is None:
        factor_weights = [1.0]

    factors = [
        AlphaFactor(
            name=f"factor_{i}",
            factor_type=AlphaFactorType.HISTORICAL_VOLATILITY,
            lookback=63 * (i + 1),  # unique lookbacks: 63, 126, 189, …
            weight=w,
            direction="positive",
        )
        for i, w in enumerate(factor_weights)
    ]

    alpha_model = AlphaModel(
        name="test-alpha",
        description="Test alpha model.",
        factors=factors,
        score_method="weighted_sum",
        entry_threshold=0.5,
        exit_threshold=0.0,
    )

    constraints = PortfolioConstraints(
        max_positions=1,
        max_position_pct=max_position_pct,
        min_position_pct=min_position_pct,
        allow_cash=True,
        long_only=True,
    )

    # Import here to avoid circular issues at module level
    from src.portfolio.model import PortfolioSelectionMethod, PortfolioWeightingMethod

    portfolio_model = PortfolioModel(
        name="test-portfolio",
        description="Test portfolio model.",
        selection_method=PortfolioSelectionMethod.TOP_N,
        selection_value=1,
        weighting_method=PortfolioWeightingMethod.EQUAL_WEIGHT,
        constraints=constraints,
        rebalance_frequency="monthly",
    )

    from src.risk.model import RiskConstraint, RiskConstraintType, RiskModel

    risk_model = RiskModel(
        name="basic-risk",
        description="20% max drawdown.",
        constraints=[
            RiskConstraint(
                constraint_type=RiskConstraintType.MAX_DRAWDOWN,
                value=0.20,
                enabled=True,
            )
        ],
        allow_margin=False,
        allow_shorting=False,
    )

    from src.execution.model import ExecutionCost, ExecutionCostModel, ExecutionModel, ExecutionStyle

    execution_model = ExecutionModel(
        name="daily-close",
        description="Daily market close.",
        style=ExecutionStyle.MARKET_CLOSE,
        frequency="daily",
        cost=ExecutionCost(model=ExecutionCostModel.FIXED_BPS, value=5.0),
        allow_partial_fills=True,
        minimum_holding_days=1,
    )

    from src.research_candidate.model import ResearchHypothesis

    return ResearchCandidate(
        id=str(uuid.uuid4()),
        name="repair-test-v1",
        description="Repair test candidate.",
        status="draft",
        tags=[],
        notes=[],
        hypothesis=ResearchHypothesis(
            title="Momentum",
            statement="Past winners outperform.",
            rationale="Academic.",
            expected_edge="Momentum premium.",
            risks=[],
        ),
        alpha_model=alpha_model,
        portfolio_model=portfolio_model,
        risk_model=risk_model,
        execution_model=execution_model,
    )


# ---------------------------------------------------------------------------
# Section A: min_position_pct repairs
# ---------------------------------------------------------------------------


class TestMinPositionPctRepair:
    def test_zero_repaired_to_default(self):
        candidate = _make_candidate(min_position_pct=0.0)
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.candidate.portfolio_model.constraints.min_position_pct == pytest.approx(0.01)

    def test_negative_repaired_to_default(self):
        candidate = _make_candidate(min_position_pct=-0.05)
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.candidate.portfolio_model.constraints.min_position_pct == pytest.approx(0.01)

    def test_valid_positive_not_modified(self):
        candidate = _make_candidate(min_position_pct=0.02)
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.candidate.portfolio_model.constraints.min_position_pct == pytest.approx(0.02)

    def test_repair_adds_warning_when_zero(self):
        candidate = _make_candidate(min_position_pct=0.0)
        result = ResearchCandidateRepairService().repair(candidate)
        assert len(result.warnings) >= 1
        assert any("min_position_pct" in w for w in result.warnings)

    def test_repair_adds_warning_when_negative(self):
        candidate = _make_candidate(min_position_pct=-0.05)
        result = ResearchCandidateRepairService().repair(candidate)
        assert any("min_position_pct" in w for w in result.warnings)

    def test_no_warning_when_valid(self):
        candidate = _make_candidate(min_position_pct=0.02)
        result = ResearchCandidateRepairService().repair(candidate)
        assert not any("min_position_pct" in w for w in result.warnings)

    def test_default_repair_value_is_0_01(self):
        for invalid in [0.0, -0.1, -1.0]:
            candidate = _make_candidate(min_position_pct=invalid)
            result = ResearchCandidateRepairService().repair(candidate)
            assert result.candidate.portfolio_model.constraints.min_position_pct == pytest.approx(0.01), (
                f"Expected 0.01 for min_position_pct={invalid}"
            )

    def test_original_value_mentioned_in_warning(self):
        candidate = _make_candidate(min_position_pct=0.0)
        result = ResearchCandidateRepairService().repair(candidate)
        warning_text = " ".join(result.warnings)
        assert "0.0" in warning_text or "0" in warning_text


# ---------------------------------------------------------------------------
# Section B: Factor weight repairs
# ---------------------------------------------------------------------------


class TestNegativeWeightRepair:
    def test_negative_weight_converted_to_abs(self):
        candidate = _make_candidate(factor_weights=[-0.6, 0.4])
        result = ResearchCandidateRepairService().repair(candidate)
        weights = [f.weight for f in result.candidate.alpha_model.factors]
        assert all(w >= 0 for w in weights), f"Negative weights remain: {weights}"

    def test_negative_weight_warning_added(self):
        candidate = _make_candidate(factor_weights=[-0.6, 0.4])
        result = ResearchCandidateRepairService().repair(candidate)
        assert any("weight" in w.lower() for w in result.warnings)

    def test_all_negative_weights_converted(self):
        candidate = _make_candidate(factor_weights=[-0.5, -0.5])
        result = ResearchCandidateRepairService().repair(candidate)
        weights = [f.weight for f in result.candidate.alpha_model.factors]
        assert all(w > 0 for w in weights)

    def test_positive_weights_not_affected_by_abs_repair(self):
        candidate = _make_candidate(factor_weights=[0.5, 0.5])
        result = ResearchCandidateRepairService().repair(candidate)
        weights = [f.weight for f in result.candidate.alpha_model.factors]
        assert weights == pytest.approx([0.5, 0.5])

    def test_factor_ordering_preserved_after_abs(self):
        candidate = _make_candidate(factor_weights=[-0.3, -0.7])
        result = ResearchCandidateRepairService().repair(candidate)
        # After abs + normalize: [0.3, 0.7] → already sums to 1.0
        weights = [f.weight for f in result.candidate.alpha_model.factors]
        assert weights[0] == pytest.approx(0.3)
        assert weights[1] == pytest.approx(0.7)


class TestWeightNormalizationRepair:
    def test_weights_over_one_normalized(self):
        candidate = _make_candidate(factor_weights=[0.5, 0.5, 0.5])
        result = ResearchCandidateRepairService().repair(candidate)
        total = sum(f.weight for f in result.candidate.alpha_model.factors)
        assert total == pytest.approx(1.0)

    def test_weights_under_one_normalized(self):
        candidate = _make_candidate(factor_weights=[0.2, 0.2])
        result = ResearchCandidateRepairService().repair(candidate)
        total = sum(f.weight for f in result.candidate.alpha_model.factors)
        assert total == pytest.approx(1.0)

    def test_weight_normalization_warning_added(self):
        candidate = _make_candidate(factor_weights=[0.5, 0.5, 0.5])
        result = ResearchCandidateRepairService().repair(candidate)
        assert any("weight" in w.lower() for w in result.warnings)

    def test_weights_already_summing_to_one_unchanged(self):
        candidate = _make_candidate(factor_weights=[0.6, 0.4])
        result = ResearchCandidateRepairService().repair(candidate)
        weights = [f.weight for f in result.candidate.alpha_model.factors]
        assert weights == pytest.approx([0.6, 0.4])

    def test_no_weight_warning_when_already_valid(self):
        candidate = _make_candidate(factor_weights=[0.6, 0.4])
        result = ResearchCandidateRepairService().repair(candidate)
        assert not any("normaliz" in w.lower() for w in result.warnings)

    def test_single_factor_weight_1_unchanged(self):
        candidate = _make_candidate(factor_weights=[1.0])
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.candidate.alpha_model.factors[0].weight == pytest.approx(1.0)

    def test_single_factor_non_unit_weight_normalized_to_1(self):
        candidate = _make_candidate(factor_weights=[2.0])
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.candidate.alpha_model.factors[0].weight == pytest.approx(1.0)

    def test_equal_weights_normalized(self):
        candidate = _make_candidate(factor_weights=[2.0, 2.0, 2.0])
        result = ResearchCandidateRepairService().repair(candidate)
        weights = [f.weight for f in result.candidate.alpha_model.factors]
        assert weights == pytest.approx([1 / 3, 1 / 3, 1 / 3])


# ---------------------------------------------------------------------------
# Section C: Combined repairs
# ---------------------------------------------------------------------------


class TestCombinedRepairs:
    def test_min_position_and_negative_weights_both_repaired(self):
        candidate = _make_candidate(
            min_position_pct=0.0,
            factor_weights=[-0.6, 0.4],
        )
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.candidate.portfolio_model.constraints.min_position_pct == pytest.approx(0.01)
        assert all(f.weight >= 0 for f in result.candidate.alpha_model.factors)

    def test_combined_repair_produces_two_or_more_warnings(self):
        candidate = _make_candidate(
            min_position_pct=0.0,
            factor_weights=[0.5, 0.5, 0.5],  # sums to 1.5, not 1.0
        )
        result = ResearchCandidateRepairService().repair(candidate)
        assert len(result.warnings) >= 2

    def test_repaired_candidate_passes_validation(self):
        candidate = _make_candidate(
            min_position_pct=0.0,
            factor_weights=[-0.6, 0.4],
        )
        result = ResearchCandidateRepairService().repair(candidate)
        validation = ResearchCandidateValidator().validate(result.candidate)
        # No blocking validation errors about constraints or weights
        assert not any("min_position_pct" in e for e in validation.errors)
        assert not any("weight" in e.lower() for e in validation.errors)


# ---------------------------------------------------------------------------
# Section D: Valid candidate unchanged
# ---------------------------------------------------------------------------


class TestValidCandidateUnchanged:
    def test_valid_candidate_has_no_warnings(self):
        candidate = _make_candidate(
            min_position_pct=0.02,
            factor_weights=[0.6, 0.4],
        )
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.warnings == []

    def test_valid_candidate_fields_unchanged(self):
        candidate = _make_candidate(
            min_position_pct=0.02,
            factor_weights=[0.6, 0.4],
        )
        original_min = candidate.portfolio_model.constraints.min_position_pct
        original_weights = [f.weight for f in candidate.alpha_model.factors]

        result = ResearchCandidateRepairService().repair(candidate)

        assert result.candidate.portfolio_model.constraints.min_position_pct == pytest.approx(original_min)
        assert [f.weight for f in result.candidate.alpha_model.factors] == pytest.approx(original_weights)

    def test_result_candidate_is_same_object(self):
        candidate = _make_candidate()
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.candidate is candidate


# ---------------------------------------------------------------------------
# Section E: Unrepaired issues left for the validator
# ---------------------------------------------------------------------------


class TestUnrepairedIssuesLeftAlone:
    def test_zero_weight_factor_not_silently_repaired(self):
        """weight=0 is a hard validator error — repair service must not touch it."""
        candidate = _make_candidate(factor_weights=[0.0])
        result = ResearchCandidateRepairService().repair(candidate)
        # The repair service should not try to normalize when total abs weight is 0
        # (can't divide by zero; leave weight=0 for validator to flag).
        assert result.candidate.alpha_model.factors[0].weight == pytest.approx(0.0)

    def test_min_position_pct_greater_than_max_not_repaired(self):
        """min > max is a different constraint error; repair only fixes <= 0."""
        candidate = _make_candidate(
            min_position_pct=0.20,
            max_position_pct=0.10,
        )
        result = ResearchCandidateRepairService().repair(candidate)
        # min_position_pct is > 0, so no repair.
        assert result.candidate.portfolio_model.constraints.min_position_pct == pytest.approx(0.20)
        assert result.warnings == []


# ---------------------------------------------------------------------------
# Section F: Determinism
# ---------------------------------------------------------------------------


class TestRepairDeterminism:
    def test_same_input_same_output(self):
        def run():
            candidate = _make_candidate(
                min_position_pct=0.0,
                factor_weights=[-0.3, 0.7],
            )
            result = ResearchCandidateRepairService().repair(candidate)
            return (
                result.candidate.portfolio_model.constraints.min_position_pct,
                [f.weight for f in result.candidate.alpha_model.factors],
                result.warnings,
            )

        r1 = run()
        r2 = run()
        assert r1[0] == pytest.approx(r2[0])
        assert r1[1] == pytest.approx(r2[1])
        assert r1[2] == r2[2]


# ---------------------------------------------------------------------------
# Section G: Integration — AIResearchCandidateGenerationService
# ---------------------------------------------------------------------------


class _StubTaskService:
    """Minimal LLMTaskService stub that returns a pre-built ResearchCandidate."""

    def __init__(self, candidate: ResearchCandidate) -> None:
        self._candidate = candidate

    def generate_research_candidate(
        self, inp: StrategyGenerationInput, *, warnings: list | None = None
    ) -> ResearchCandidate:
        return self._candidate


class TestGenerationServiceIntegration:
    def _make_inp(self) -> StrategyGenerationInput:
        return StrategyGenerationInput(
            hypothesis="Momentum works.",
            universe=["SPY"],
        )

    def test_service_accepts_repair_service_kwarg(self):
        repair_service = ResearchCandidateRepairService()
        candidate = _make_candidate()
        task_service = _StubTaskService(candidate)
        # Should construct without error
        service = AIResearchCandidateGenerationService(
            task_service=task_service,
            repair_service=repair_service,
        )
        assert service is not None

    def test_service_defaults_to_internal_repair_service(self):
        candidate = _make_candidate()
        task_service = _StubTaskService(candidate)
        # No explicit repair_service — service should still work
        service = AIResearchCandidateGenerationService(task_service=task_service)
        result = service.generate_research_candidate(self._make_inp())
        assert result is not None

    def test_repair_runs_before_validation_for_min_position_pct(self):
        """Candidate with min_position_pct=0.0 should succeed after repair."""
        candidate = _make_candidate(
            min_position_pct=0.0,
            max_position_pct=0.10,
            factor_weights=[1.0],
        )
        task_service = _StubTaskService(candidate)
        service = AIResearchCandidateGenerationService(task_service=task_service)
        result = service.generate_research_candidate(self._make_inp())
        assert result.valid, f"Expected valid after repair; errors: {result.errors}"

    def test_repair_warning_appears_in_result_warnings(self):
        candidate = _make_candidate(
            min_position_pct=0.0,
            factor_weights=[1.0],
        )
        task_service = _StubTaskService(candidate)
        service = AIResearchCandidateGenerationService(task_service=task_service)
        result = service.generate_research_candidate(self._make_inp())
        assert any("min_position_pct" in w for w in result.warnings)

    def test_repair_warnings_combined_with_validator_warnings(self):
        """Repair warnings are prepended; validator warnings (if any) also appear."""
        candidate = _make_candidate(
            min_position_pct=0.0,
            factor_weights=[1.0],
        )
        task_service = _StubTaskService(candidate)
        service = AIResearchCandidateGenerationService(task_service=task_service)
        result = service.generate_research_candidate(self._make_inp())
        # Repair warning must be present; other validator warnings may follow
        assert any("min_position_pct" in w for w in result.warnings)

    def test_injected_repair_service_is_used(self):
        """The injected repair service's repair() method is called."""

        class _SpyRepairService:
            def __init__(self):
                self.call_count = 0
                self._inner = ResearchCandidateRepairService()

            def repair(self, candidate: ResearchCandidate) -> ResearchCandidateRepairResult:
                self.call_count += 1
                return self._inner.repair(candidate)

        spy = _SpyRepairService()
        candidate = _make_candidate()
        task_service = _StubTaskService(candidate)
        service = AIResearchCandidateGenerationService(
            task_service=task_service,
            repair_service=spy,
        )
        service.generate_research_candidate(self._make_inp())
        assert spy.call_count == 1

    def test_parse_failure_does_not_call_repair(self):
        """A failing parse step should return before repair is ever called."""

        class _FailingTaskService:
            def generate_research_candidate(
                self, inp: StrategyGenerationInput, *, warnings: list | None = None
            ) -> ResearchCandidate:
                raise ValueError("LLM output could not be parsed")

        class _SpyRepairService:
            def __init__(self):
                self.call_count = 0

            def repair(self, candidate: ResearchCandidate) -> ResearchCandidateRepairResult:
                self.call_count += 1
                return ResearchCandidateRepairResult(candidate=candidate, warnings=[])

        spy = _SpyRepairService()
        service = AIResearchCandidateGenerationService(
            task_service=_FailingTaskService(),
            repair_service=spy,
        )
        result = service.generate_research_candidate(self._make_inp())
        assert not result.valid
        assert spy.call_count == 0
