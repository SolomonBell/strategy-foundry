"""Phase 25B — Repair-after-lessons regression tests.

Root cause: AIResearchCandidateGenerationService never stamped input.universe
onto candidate.portfolio_model.universe before calling repair().
ResearchPipelineService stamps it, but only after validation — too late.
When the Phase 25A lessons block pushed Claude to generate non-catalog universe
names with portfolio_model.universe=[], _repair_selection_value() had no size
information and left selection_value=0, causing validation failure.

Fixes:
  1. ai_research_candidate_service.py — stamp portfolio_model.universe from
     input.universe before repair when LLM left it empty.
  2. campaign_prompt_angles.py — append a hard-constraint reminder block at the
     end of build_failure_lessons_section() so "try something different" is never
     read as "violate non-negotiable constraints."

Tests:
  A. Input-universe stamping before repair in AIResearchCandidateGenerationService.
  B. End-to-end: selection_value=0 repaired even with empty portfolio_model.universe.
  C. Lesson block contains hard-constraint reminder.
  D. max_position_pct > 0.20 still rejected by campaign constraints after lessons.
  E. Repair runs when lesson-injected prompt is used.
"""

from __future__ import annotations

import copy
import json

import pytest

from src.llm.contracts import StrategyGenerationInput
from src.llm.provider import LLMProvider, LLMRequest, LLMResponse
from src.llm.task_service import LLMTaskService
from src.research_pipeline.campaign_prompt_angles import (
    IterationLesson,
    build_failure_lessons_section,
    build_iteration_prompt_with_lessons,
)


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

_RISK_ON_OFF_SYMBOLS = ["SPY", "QQQ", "TLT", "GLD"]

# A minimal but complete ResearchCandidate JSON the "LLM" returns.
# selection_value deliberately 0 and portfolio_model.universe deliberately empty
# to reproduce the regression scenario.
_RC_SV_ZERO_NO_UNIVERSE: dict = {
    "id": "test-25b-sv-zero",
    "name": "sv-zero-no-universe",
    "description": "Regression test candidate: sv=0, portfolio universe empty.",
    "status": "draft",
    "tags": ["test"],
    "notes": [],
    "hypothesis": {
        "title": "Momentum",
        "statement": "Momentum persists.",
        "rationale": "Evidence.",
        "expected_edge": "Trend premium.",
        "risks": [],
    },
    "alpha_model": {
        "name": "momentum-alpha",
        "description": "Single factor.",
        "factors": [
            {
                "name": "252d-momentum",
                "factor_type": "momentum",
                "lookback": 252,
                "weight": 1.0,
                "direction": "positive",
                "parameters": {},
            }
        ],
        "score_method": "weighted_sum",
        "entry_threshold": 0.5,
        "exit_threshold": 0.0,
    },
    "portfolio_model": {
        "name": "top-n-portfolio",
        "description": "Top-N selection.",
        "selection_method": "top_n",
        "selection_value": 0.0,          # ← regression trigger: bad value
        "weighting_method": "equal_weight",
        "constraints": {
            "max_positions": 4,
            "max_position_pct": 0.20,
            "min_position_pct": 0.01,
            "allow_cash": True,
            "long_only": True,
        },
        "rebalance_frequency": "monthly",
        "universe": [],                   # ← regression trigger: empty
    },
    "risk_model": {
        "name": "basic-risk",
        "description": "No margin.",
        "constraints": [
            {"constraint_type": "max_drawdown", "value": 0.20, "enabled": True}
        ],
        "allow_margin": False,
        "allow_shorting": False,
    },
    "execution_model": {
        "name": "daily-close",
        "description": "Daily close.",
        "style": "market_close",
        "frequency": "daily",
        "cost": {"model": "fixed_bps", "value": 5.0},
        "allow_partial_fills": True,
        "minimum_holding_days": 1,
    },
    "universe_model": {
        "name": "nonexistent_basket_xyz",  # ← NOT in catalog → catalog lookup fails
        "description": "Custom basket.",
        "universe_type": "etf_basket",
        "symbols": [],                     # ← empty
        "benchmark": None,
        "selection_rules": {},
        "tags": [],
    },
}

# Same as above but with max_position_pct=0.25 (violates campaign constraint).
_RC_MAX_POS_VIOLATION: dict = {
    **copy.deepcopy(_RC_SV_ZERO_NO_UNIVERSE),
    "id": "test-25b-max-pos",
    "name": "max-pos-violation",
}
_RC_MAX_POS_VIOLATION["portfolio_model"] = {
    **copy.deepcopy(_RC_SV_ZERO_NO_UNIVERSE["portfolio_model"]),
    "selection_value": 2.0,          # valid sv
    "max_position_pct": 0.25,        # violates campaign constraint
    "universe": _RISK_ON_OFF_SYMBOLS,
}
_RC_MAX_POS_VIOLATION["portfolio_model"]["constraints"] = {
    "max_positions": 4,
    "max_position_pct": 0.25,        # ← violation
    "min_position_pct": 0.01,
    "allow_cash": True,
    "long_only": True,
}
_RC_MAX_POS_VIOLATION["universe_model"] = {
    **copy.deepcopy(_RC_SV_ZERO_NO_UNIVERSE["universe_model"]),
    "symbols": _RISK_ON_OFF_SYMBOLS,
}


class _FixedProvider(LLMProvider):
    def __init__(self, payload: dict) -> None:
        self._content = json.dumps(payload)

    def complete(self, request: LLMRequest) -> LLMResponse:
        return LLMResponse(content=self._content, model="fixed-test")


def _make_ai_service(payload: dict):
    from src.llm.ai_research_candidate_service import AIResearchCandidateGenerationService

    return AIResearchCandidateGenerationService(
        task_service=LLMTaskService(provider=_FixedProvider(payload))
    )


def _make_lesson(
    iteration: int = 1,
    sharpe: float = -0.2,
    failure_reasons: list[str] | None = None,
) -> IterationLesson:
    return IterationLesson(
        iteration=iteration,
        strategy_name=f"strat-v{iteration}",
        overall_assessment="weak",
        sharpe=sharpe,
        cagr_pct=1.0,
        trade_count=10,
        max_drawdown_pct=15.0,
        failure_reasons=failure_reasons or ["Sharpe below threshold"],
        weaknesses=["Low CAGR"],
        suggested_improvements=["Try different signal"],
    )


# ---------------------------------------------------------------------------
# Section A: Input-universe stamping before repair
# ---------------------------------------------------------------------------

class TestInputUniverseStampingBeforeRepair:
    """AIResearchCandidateGenerationService stamps input.universe onto
    portfolio_model.universe before repair when LLM left it empty."""

    def test_empty_portfolio_universe_stamped_from_input(self):
        """Core regression fix: sv=0 + empty portfolio universe + non-catalog name → sv repaired."""
        svc = _make_ai_service(_RC_SV_ZERO_NO_UNIVERSE)
        result = svc.generate_research_candidate(
            StrategyGenerationInput(
                hypothesis="Momentum works.",
                universe=_RISK_ON_OFF_SYMBOLS,
            )
        )
        # Must NOT fail with selection_value error
        sv_errors = [e for e in result.errors if "selection_value" in e]
        assert sv_errors == [], f"Got selection_value errors: {sv_errors}"

    def test_selection_value_repaired_to_2_via_input_universe(self):
        """selection_value is repaired to 2 for a 4-symbol input universe."""
        svc = _make_ai_service(_RC_SV_ZERO_NO_UNIVERSE)
        result = svc.generate_research_candidate(
            StrategyGenerationInput(
                hypothesis="Momentum works.",
                universe=_RISK_ON_OFF_SYMBOLS,  # 4 symbols
            )
        )
        assert result.candidate is not None
        assert result.candidate.portfolio_model.selection_value == pytest.approx(2.0)

    def test_selection_value_repaired_to_1_for_single_symbol_input(self):
        """selection_value is repaired to 1 for a 1-symbol input universe."""
        payload = copy.deepcopy(_RC_SV_ZERO_NO_UNIVERSE)
        svc = _make_ai_service(payload)
        result = svc.generate_research_candidate(
            StrategyGenerationInput(
                hypothesis="Momentum works.",
                universe=["SPY"],   # single symbol
            )
        )
        assert result.candidate is not None
        assert result.candidate.portfolio_model.selection_value == pytest.approx(1.0)

    def test_stamp_warning_emitted_when_portfolio_universe_empty(self):
        """A warning is emitted when portfolio_model.universe is stamped from input."""
        svc = _make_ai_service(_RC_SV_ZERO_NO_UNIVERSE)
        result = svc.generate_research_candidate(
            StrategyGenerationInput(
                hypothesis="Momentum works.",
                universe=_RISK_ON_OFF_SYMBOLS,
            )
        )
        stamp_warnings = [w for w in result.warnings if "pre-repair" in w or "stamped" in w]
        assert len(stamp_warnings) == 1

    def test_no_stamp_when_portfolio_universe_already_populated(self):
        """When LLM populates portfolio_model.universe, no stamp warning is emitted."""
        payload = copy.deepcopy(_RC_SV_ZERO_NO_UNIVERSE)
        payload["portfolio_model"]["universe"] = ["SPY", "QQQ"]
        payload["portfolio_model"]["selection_value"] = 2.0  # valid
        svc = _make_ai_service(payload)
        result = svc.generate_research_candidate(
            StrategyGenerationInput(
                hypothesis="Momentum works.",
                universe=_RISK_ON_OFF_SYMBOLS,
            )
        )
        stamp_warnings = [w for w in result.warnings if "pre-repair" in w or "stamped" in w]
        assert stamp_warnings == []

    def test_no_stamp_when_input_universe_empty(self):
        """When input.universe is empty, no stamping occurs (nothing to stamp from)."""
        payload = copy.deepcopy(_RC_SV_ZERO_NO_UNIVERSE)
        svc = _make_ai_service(payload)
        result = svc.generate_research_candidate(
            StrategyGenerationInput(
                hypothesis="Momentum works.",
                universe=[],     # no input universe
            )
        )
        stamp_warnings = [w for w in result.warnings if "pre-repair" in w or "stamped" in w]
        assert stamp_warnings == []

    def test_pre_existing_phase24j_catalog_path_still_works(self):
        """Catalog-based repair (Phase 24J) still works when universe_model has a known name."""
        payload = copy.deepcopy(_RC_SV_ZERO_NO_UNIVERSE)
        payload["universe_model"]["name"] = "risk_on_off"  # in catalog
        payload["universe_model"]["symbols"] = []          # will be filled by catalog
        payload["portfolio_model"]["universe"] = []        # also empty
        svc = _make_ai_service(payload)
        result = svc.generate_research_candidate(
            StrategyGenerationInput(
                hypothesis="Momentum works.",
                universe=_RISK_ON_OFF_SYMBOLS,
            )
        )
        assert result.candidate is not None
        assert result.candidate.portfolio_model.selection_value == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# Section B: Lessons prompt includes hard-constraint reminder
# ---------------------------------------------------------------------------

class TestLessonsPromptHardConstraints:
    def _section(self, lessons: list[IterationLesson] | None = None) -> str:
        if lessons is None:
            lessons = [_make_lesson(1)]
        return build_failure_lessons_section(lessons)

    def test_section_contains_max_position_pct_constraint(self):
        assert "0.20" in self._section()
        assert "max_position_pct" in self._section()

    def test_section_forbids_values_above_020(self):
        text = self._section()
        # Must explicitly mention that values like 0.25, 0.30 are forbidden
        assert "0.25" in text or "above 0.20" in text or "never" in text.lower()

    def test_section_mentions_selection_value_constraint(self):
        assert "selection_value" in self._section()

    def test_section_mentions_top_n_selection_value_must_be_positive(self):
        text = self._section()
        assert "top_n" in text or "top n" in text.lower()
        assert "selection_value" in text

    def test_section_mentions_momentum_factor_limit(self):
        text = self._section().lower()
        assert "momentum" in text or "return_lookback" in text

    def test_section_mentions_allow_margin_false(self):
        assert "allow_margin" in self._section()

    def test_section_mentions_allow_shorting_false(self):
        assert "allow_shorting" in self._section()

    def test_section_mentions_long_only(self):
        assert "long_only" in self._section()

    def test_critical_reminder_appears_after_lessons(self):
        section = self._section([_make_lesson(1), _make_lesson(2)])
        lessons_idx = section.find("Iteration 1")
        reminder_idx = section.find("CRITICAL REMINDER")
        assert reminder_idx != -1
        assert lessons_idx < reminder_idx

    def test_prompt_with_lessons_includes_constraint_reminder(self):
        lessons = [_make_lesson(1, sharpe=-0.5)]
        prompt = build_iteration_prompt_with_lessons(
            "find a high-Sharpe strategy", 1, [], lessons
        )
        assert "CRITICAL REMINDER" in prompt
        assert "max_position_pct" in prompt
        assert "0.20" in prompt

    def test_empty_lessons_no_reminder(self):
        """When no lessons, the reminder section is also absent."""
        prompt = build_iteration_prompt_with_lessons(
            "find a high-Sharpe strategy", 0, [], []
        )
        assert "CRITICAL REMINDER" not in prompt


# ---------------------------------------------------------------------------
# Section C: max_position_pct > 0.20 still rejected even with lessons
# ---------------------------------------------------------------------------

class TestMaxPositionPctRejection:
    """Campaign constraints must still reject max_position_pct > 0.20 after Phase 25A."""

    def test_max_position_pct_025_caught_by_campaign_constraints(self):
        from src.research_pipeline.campaign_constraints import (
            CampaignConstraints,
            validate_candidate,
        )

        # Build a candidate with max_position_pct=0.25
        svc = _make_ai_service(_RC_MAX_POS_VIOLATION)
        result = svc.generate_research_candidate(
            StrategyGenerationInput(
                hypothesis="Momentum works.",
                universe=_RISK_ON_OFF_SYMBOLS,
            )
        )
        # Service itself should succeed (0.25 is a valid portfolio value structurally)
        # but the campaign constraint catches it
        if result.candidate is not None:
            constraints = CampaignConstraints(max_position_pct=0.20)
            violations = validate_candidate(result.candidate, constraints)
            assert any("max_position_pct" in v for v in violations), (
                f"Expected constraint violation, got: {violations}"
            )

    def test_valid_020_not_caught_by_campaign_constraints(self):
        from src.research_pipeline.campaign_constraints import (
            CampaignConstraints,
            validate_candidate,
        )

        payload = copy.deepcopy(_RC_SV_ZERO_NO_UNIVERSE)
        payload["portfolio_model"]["selection_value"] = 2.0
        payload["portfolio_model"]["universe"] = _RISK_ON_OFF_SYMBOLS
        payload["universe_model"]["symbols"] = _RISK_ON_OFF_SYMBOLS
        # max_position_pct is already 0.20 in the base payload
        svc = _make_ai_service(payload)
        result = svc.generate_research_candidate(
            StrategyGenerationInput(
                hypothesis="Momentum works.",
                universe=_RISK_ON_OFF_SYMBOLS,
            )
        )
        if result.candidate is not None:
            constraints = CampaignConstraints(max_position_pct=0.20)
            violations = validate_candidate(result.candidate, constraints)
            pos_violations = [v for v in violations if "max_position_pct" in v]
            assert pos_violations == [], f"Unexpected violations: {pos_violations}"


# ---------------------------------------------------------------------------
# Section D: Repair runs after lesson-injected iteration
# ---------------------------------------------------------------------------

class TestRepairRunsWithLessons:
    """Prove that the full repair pipeline is unaffected by lessons in the prompt."""

    def test_repair_runs_on_lesson_injected_path(self):
        """lesson-injected input → AIResearchCandidateGenerationService → repair still fires."""
        # The lessons are in the prompt (hypothesis text). The service always runs repair.
        lessons = [_make_lesson(1), _make_lesson(2)]
        lesson_prompt = build_iteration_prompt_with_lessons(
            "find a strategy", 2, [], lessons
        )

        # Use the lesson-injected prompt as the hypothesis input.
        svc = _make_ai_service(_RC_SV_ZERO_NO_UNIVERSE)
        result = svc.generate_research_candidate(
            StrategyGenerationInput(
                hypothesis=lesson_prompt,      # ← lesson text as hypothesis
                universe=_RISK_ON_OFF_SYMBOLS,
            )
        )
        # Repair must have fired → no selection_value error
        sv_errors = [e for e in result.errors if "selection_value" in e]
        assert sv_errors == [], f"Repair did not run: {sv_errors}"

    def test_repair_warning_present_in_lesson_injected_path(self):
        """selection_value repair warning is present even when lessons are in the prompt."""
        lessons = [_make_lesson(1)]
        lesson_prompt = build_iteration_prompt_with_lessons(
            "find a strategy", 1, [], lessons
        )
        svc = _make_ai_service(_RC_SV_ZERO_NO_UNIVERSE)
        result = svc.generate_research_candidate(
            StrategyGenerationInput(
                hypothesis=lesson_prompt,
                universe=_RISK_ON_OFF_SYMBOLS,
            )
        )
        sv_warnings = [w for w in result.warnings if "selection_value" in w]
        assert len(sv_warnings) >= 1, f"Expected selection_value repair warning, got: {result.warnings}"

    def test_repair_is_idempotent_with_valid_candidate(self):
        """A valid candidate is unaffected by lesson-injected prompts."""
        payload = copy.deepcopy(_RC_SV_ZERO_NO_UNIVERSE)
        payload["portfolio_model"]["selection_value"] = 3.0    # already valid
        payload["portfolio_model"]["universe"] = _RISK_ON_OFF_SYMBOLS
        payload["universe_model"]["symbols"] = _RISK_ON_OFF_SYMBOLS

        lessons = [_make_lesson(1)]
        lesson_prompt = build_iteration_prompt_with_lessons("find a strategy", 1, [], lessons)

        svc = _make_ai_service(payload)
        result = svc.generate_research_candidate(
            StrategyGenerationInput(hypothesis=lesson_prompt, universe=_RISK_ON_OFF_SYMBOLS)
        )
        assert result.candidate is not None
        assert result.candidate.portfolio_model.selection_value == pytest.approx(3.0)
        sv_repair = [w for w in result.warnings if "selection_value" in w]
        assert sv_repair == []  # no repair needed

    def test_phase24f_constraint_validation_still_fires_with_lessons(self):
        """Phase 24F campaign constraint validation unchanged by lesson injection."""
        from src.research_pipeline.campaign_constraints import (
            CampaignConstraints,
            validate_candidate,
        )

        payload = copy.deepcopy(_RC_MAX_POS_VIOLATION)
        lessons = [_make_lesson(1)]
        lesson_prompt = build_iteration_prompt_with_lessons("find a strategy", 1, [], lessons)

        svc = _make_ai_service(payload)
        result = svc.generate_research_candidate(
            StrategyGenerationInput(hypothesis=lesson_prompt, universe=_RISK_ON_OFF_SYMBOLS)
        )
        if result.candidate is not None:
            constraints = CampaignConstraints(max_position_pct=0.20)
            violations = validate_candidate(result.candidate, constraints)
            assert any("max_position_pct" in v for v in violations)

    def test_phase24k_hard_constraints_still_in_system_prompt(self):
        """Phase 24K system-prompt hard constraints are not removed by Phase 25B."""
        from src.llm.prompt_builder import LLMPromptBuilder

        builder = LLMPromptBuilder()
        req = builder.build_research_candidate_generation_request(
            StrategyGenerationInput(hypothesis="test", universe=_RISK_ON_OFF_SYMBOLS)
        )
        system = req.messages[0].content
        assert "HARD CONSTRAINTS" in system
        assert "0.20" in system
        assert "return_lookback" in system
