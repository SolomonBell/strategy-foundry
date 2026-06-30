"""Tests for Phase 13E: ResearchPipelineService and ResearchPipelineResult.

All tests use fake hypothesis and candidate services — no network calls,
no real LLM providers.

Coverage:
  - Result dataclass: valid property, to_dict, from_dict, mutable defaults.
  - Service: successful end-to-end orchestration.
  - Service: hypothesis stage failure stops pipeline.
  - Service: candidate stage failure stops pipeline.
  - Service: warnings aggregated from both stages.
  - Service: errors propagated from failing stage.
  - Service: hypothesis text threaded into candidate input.
  - Service: injected services are honoured (call counts).
  - Service: candidate service not called after hypothesis failure.
  - Serialization: to_dict / from_dict round-trip.
  - Determinism: fixed fakes yield consistent results.
  - Package-level imports from src.research_pipeline.
"""

from __future__ import annotations

from datetime import date

from src.core.models import StrategySpec
from src.llm.ai_hypothesis_service import AIHypothesisGenerationResult
from src.llm.ai_research_candidate_service import AIResearchCandidateGenerationResult
from src.llm.contracts import (
    HypothesisPromptInput,
    HypothesisPromptOutput,
    StrategyGenerationInput,
)
from src.research.document import ResearchCorpus
from src.research_candidate.model import ResearchCandidate
from src.research_pipeline.research_pipeline_service import (
    ResearchPipelineResult,
    ResearchPipelineService,
    _corpus_from_input,
)


# ---------------------------------------------------------------------------
# Canned fixtures
# ---------------------------------------------------------------------------

_HYP_OUTPUT = HypothesisPromptOutput(
    hypothesis="Securities with high past returns continue to outperform.",
    rationale="Jegadeesh and Titman (1993).",
    expected_edge="Systematic momentum premium.",
    risks=["Crowding risk"],
)

_HYP_INPUT = HypothesisPromptInput(
    research_context="Test context",
    universe=["SPY"],
)

_BASE_RC: dict = {
    "id": "pipe-test-cand-001",
    "name": "momentum-252-v1",
    "description": "12-month price momentum strategy",
    "status": "draft",
    "tags": [],
    "notes": [],
    "hypothesis": {
        "title": "Price Momentum",
        "statement": "High past-12-month return securities continue to outperform",
        "rationale": "Jegadeesh and Titman (1993)",
        "expected_edge": "Systematic momentum premium",
        "risks": [],
    },
    "alpha_model": {
        "name": "momentum-alpha",
        "description": "Single 12-month momentum factor",
        "factors": [
            {
                "name": "252d-momentum",
                "factor_type": "momentum",
                "lookback": 252,
                "weight": 1.0,
                "direction": "positive",
            }
        ],
        "score_method": "weighted_sum",
        "entry_threshold": 0.5,
        "exit_threshold": 0.0,
    },
    "portfolio_model": {
        "name": "top-20-equal-weight",
        "description": "Top 20 assets by score, equal weight",
        "selection_method": "top_n",
        "selection_value": 20,
        "weighting_method": "equal_weight",
        "constraints": {
            "max_positions": 20,
            "max_position_pct": 0.10,
            "min_position_pct": 0.02,
            "allow_cash": True,
            "long_only": True,
        },
        "rebalance_frequency": "monthly",
    },
    "risk_model": {
        "name": "basic-risk",
        "description": "20% max drawdown",
        "constraints": [
            {"constraint_type": "max_drawdown", "value": 0.20, "enabled": True}
        ],
        "allow_margin": False,
        "allow_shorting": False,
    },
    "execution_model": {
        "name": "daily-close",
        "description": "Daily market close execution",
        "style": "market_close",
        "frequency": "daily",
        "cost": {"model": "fixed_bps", "value": 5.0},
        "allow_partial_fills": True,
        "minimum_holding_days": 1,
    },
}

_CANDIDATE = ResearchCandidate.from_dict(_BASE_RC)

_SPEC = StrategySpec(
    hypothesis_id="pipe-test-hyp-001",
    name="momentum-252-v1",
    description="12-month price momentum strategy",
    universe=["SPY"],
    in_sample_start=date(2010, 1, 1),
    in_sample_end=date(2020, 12, 31),
    out_of_sample_start=date(2021, 1, 1),
    out_of_sample_end=date(2023, 12, 31),
    entry_rules="buy when momentum_252 > 0",
    exit_rules="sell when momentum_252 < 0",
    position_sizing="equal-weight",
    max_position_pct=0.10,
    rebalance_frequency="daily",
)


def _hyp_result(
    *,
    hypothesis: str | None = None,
    warnings: list[str] | None = None,
) -> AIHypothesisGenerationResult:
    hyp_output = (
        HypothesisPromptOutput(
            hypothesis=hypothesis,
            rationale="test rationale",
            expected_edge="test edge",
            risks=[],
        )
        if hypothesis is not None
        else _HYP_OUTPUT
    )
    return AIHypothesisGenerationResult(
        prompt_input=_HYP_INPUT,
        hypothesis_output=hyp_output,
        source_document_ids=[],
        warnings=list(warnings) if warnings is not None else [],
    )


def _cand_result(
    *,
    valid: bool = True,
    candidate: ResearchCandidate | None = None,
    spec: StrategySpec | None = None,
    errors: list[str] | None = None,
    warnings: list[str] | None = None,
) -> AIResearchCandidateGenerationResult:
    if valid:
        return AIResearchCandidateGenerationResult(
            candidate=candidate if candidate is not None else _CANDIDATE,
            strategy_spec=spec if spec is not None else _SPEC,
            errors=[],
            warnings=list(warnings) if warnings is not None else [],
        )
    return AIResearchCandidateGenerationResult(
        candidate=candidate,
        strategy_spec=None,
        errors=list(errors) if errors is not None else ["candidate stage failed"],
        warnings=list(warnings) if warnings is not None else [],
    )


def _input(**overrides) -> StrategyGenerationInput:
    defaults: dict = {
        "hypothesis": "Momentum persists over 252-day lookback windows.",
        "universe": ["SPY"],
        "constraints": {},
    }
    defaults.update(overrides)
    return StrategyGenerationInput(**defaults)


# ---------------------------------------------------------------------------
# Fake services (duck-typed — no network)
# ---------------------------------------------------------------------------


class _FixedHypothesisService:
    """Returns a canned result or raises on demand."""

    def __init__(
        self,
        result: AIHypothesisGenerationResult | None = None,
        *,
        raises: bool = False,
        exception_message: str = "hypothesis generation failed",
    ) -> None:
        self._result = result or _hyp_result()
        self._raises = raises
        self._exception_message = exception_message
        self.call_count = 0
        self.received_corpus: ResearchCorpus | None = None
        self.received_universe: list[str] | None = None

    def generate_hypothesis(
        self,
        corpus: ResearchCorpus,
        *,
        universe: list[str],
        constraints: dict | None = None,
        prior_failures: list[str] | None = None,
    ) -> AIHypothesisGenerationResult:
        self.call_count += 1
        self.received_corpus = corpus
        self.received_universe = universe
        if self._raises:
            raise ValueError(self._exception_message)
        return self._result


class _FixedCandidateService:
    """Returns a canned result and records every call."""

    def __init__(self, result: AIResearchCandidateGenerationResult | None = None) -> None:
        self._result = result or _cand_result()
        self.call_count = 0
        self.received_input: StrategyGenerationInput | None = None

    def generate_research_candidate(
        self, input: StrategyGenerationInput
    ) -> AIResearchCandidateGenerationResult:
        self.call_count += 1
        self.received_input = input
        return self._result


def _make_service(
    hyp_svc: _FixedHypothesisService | None = None,
    cand_svc: _FixedCandidateService | None = None,
) -> ResearchPipelineService:
    return ResearchPipelineService(
        hypothesis_service=hyp_svc or _FixedHypothesisService(),
        research_candidate_service=cand_svc or _FixedCandidateService(),
    )


# ---------------------------------------------------------------------------
# ResearchPipelineResult: mutable default isolation
# ---------------------------------------------------------------------------


def test_result_errors_default_not_shared() -> None:
    r1 = ResearchPipelineResult(hypothesis=None, research_candidate=None, strategy_spec=None)
    r2 = ResearchPipelineResult(hypothesis=None, research_candidate=None, strategy_spec=None)
    r1.errors.append("oops")
    assert r2.errors == []


def test_result_warnings_default_not_shared() -> None:
    r1 = ResearchPipelineResult(hypothesis=None, research_candidate=None, strategy_spec=None)
    r2 = ResearchPipelineResult(hypothesis=None, research_candidate=None, strategy_spec=None)
    r1.warnings.append("note")
    assert r2.warnings == []


# ---------------------------------------------------------------------------
# ResearchPipelineResult: valid property
# ---------------------------------------------------------------------------


def test_result_valid_when_no_errors() -> None:
    r = ResearchPipelineResult(
        hypothesis=_HYP_OUTPUT,
        research_candidate=_CANDIDATE,
        strategy_spec=_SPEC,
    )
    assert r.valid is True


def test_result_invalid_when_errors() -> None:
    r = ResearchPipelineResult(
        hypothesis=None,
        research_candidate=None,
        strategy_spec=None,
        errors=["something went wrong"],
    )
    assert r.valid is False


# ---------------------------------------------------------------------------
# ResearchPipelineResult: to_dict
# ---------------------------------------------------------------------------


def test_result_to_dict_contains_hypothesis() -> None:
    r = ResearchPipelineResult(
        hypothesis=_HYP_OUTPUT,
        research_candidate=None,
        strategy_spec=None,
    )
    d = r.to_dict()
    assert d["hypothesis"] == _HYP_OUTPUT.to_dict()


def test_result_to_dict_hypothesis_none_when_absent() -> None:
    r = ResearchPipelineResult(hypothesis=None, research_candidate=None, strategy_spec=None)
    assert r.to_dict()["hypothesis"] is None


def test_result_to_dict_contains_candidate() -> None:
    r = ResearchPipelineResult(
        hypothesis=None,
        research_candidate=_CANDIDATE,
        strategy_spec=None,
    )
    d = r.to_dict()
    assert d["research_candidate"] == _CANDIDATE.to_dict()


def test_result_to_dict_candidate_none_when_absent() -> None:
    r = ResearchPipelineResult(hypothesis=None, research_candidate=None, strategy_spec=None)
    assert r.to_dict()["research_candidate"] is None


def test_result_to_dict_contains_strategy_spec() -> None:
    r = ResearchPipelineResult(
        hypothesis=None,
        research_candidate=None,
        strategy_spec=_SPEC,
    )
    d = r.to_dict()
    assert d["strategy_spec"] is not None
    assert d["strategy_spec"]["name"] == _SPEC.name


def test_result_to_dict_strategy_spec_none_when_absent() -> None:
    r = ResearchPipelineResult(hypothesis=None, research_candidate=None, strategy_spec=None)
    assert r.to_dict()["strategy_spec"] is None


def test_result_to_dict_contains_errors() -> None:
    r = ResearchPipelineResult(
        hypothesis=None,
        research_candidate=None,
        strategy_spec=None,
        errors=["err1", "err2"],
    )
    assert r.to_dict()["errors"] == ["err1", "err2"]


def test_result_to_dict_contains_warnings() -> None:
    r = ResearchPipelineResult(
        hypothesis=None,
        research_candidate=None,
        strategy_spec=None,
        warnings=["w1"],
    )
    assert r.to_dict()["warnings"] == ["w1"]


# ---------------------------------------------------------------------------
# ResearchPipelineResult: from_dict
# ---------------------------------------------------------------------------


def test_result_from_dict_restores_hypothesis() -> None:
    r = ResearchPipelineResult(
        hypothesis=_HYP_OUTPUT,
        research_candidate=None,
        strategy_spec=None,
    )
    restored = ResearchPipelineResult.from_dict(r.to_dict())
    assert restored.hypothesis is not None
    assert restored.hypothesis.hypothesis == _HYP_OUTPUT.hypothesis
    assert restored.hypothesis.rationale == _HYP_OUTPUT.rationale


def test_result_from_dict_hypothesis_none_when_absent() -> None:
    restored = ResearchPipelineResult.from_dict({
        "hypothesis": None,
        "research_candidate": None,
        "strategy_spec": None,
        "errors": [],
        "warnings": [],
    })
    assert restored.hypothesis is None


def test_result_from_dict_restores_candidate() -> None:
    r = ResearchPipelineResult(
        hypothesis=None,
        research_candidate=_CANDIDATE,
        strategy_spec=None,
    )
    restored = ResearchPipelineResult.from_dict(r.to_dict())
    assert restored.research_candidate is not None
    assert restored.research_candidate.id == _CANDIDATE.id
    assert restored.research_candidate.name == _CANDIDATE.name


def test_result_from_dict_candidate_none_when_absent() -> None:
    restored = ResearchPipelineResult.from_dict({
        "research_candidate": None,
        "hypothesis": None,
        "strategy_spec": None,
        "errors": [],
        "warnings": [],
    })
    assert restored.research_candidate is None


def test_result_from_dict_strategy_spec_is_restored() -> None:
    r = ResearchPipelineResult(
        hypothesis=None,
        research_candidate=None,
        strategy_spec=_SPEC,
    )
    restored = ResearchPipelineResult.from_dict(r.to_dict())
    assert restored.strategy_spec is not None
    assert restored.strategy_spec.id == _SPEC.id


def test_result_from_dict_restores_errors() -> None:
    r = ResearchPipelineResult(
        hypothesis=None,
        research_candidate=None,
        strategy_spec=None,
        errors=["e1", "e2"],
    )
    restored = ResearchPipelineResult.from_dict(r.to_dict())
    assert restored.errors == ["e1", "e2"]


def test_result_from_dict_restores_warnings() -> None:
    r = ResearchPipelineResult(
        hypothesis=None,
        research_candidate=None,
        strategy_spec=None,
        warnings=["w1", "w2"],
    )
    restored = ResearchPipelineResult.from_dict(r.to_dict())
    assert restored.warnings == ["w1", "w2"]


def test_result_full_round_trip() -> None:
    r = ResearchPipelineResult(
        hypothesis=_HYP_OUTPUT,
        research_candidate=_CANDIDATE,
        strategy_spec=_SPEC,
        errors=[],
        warnings=["a warning"],
    )
    restored = ResearchPipelineResult.from_dict(r.to_dict())
    assert restored.hypothesis.hypothesis == _HYP_OUTPUT.hypothesis
    assert restored.research_candidate.name == _CANDIDATE.name
    assert restored.warnings == ["a warning"]
    assert restored.errors == []


# ---------------------------------------------------------------------------
# ResearchPipelineService: successful end-to-end
# ---------------------------------------------------------------------------


def test_success_returns_valid_result() -> None:
    svc = _make_service()
    result = svc.generate_strategy(_input())
    assert result.valid is True


def test_success_hypothesis_set() -> None:
    svc = _make_service()
    result = svc.generate_strategy(_input())
    assert result.hypothesis is not None


def test_success_hypothesis_matches_stage1_output() -> None:
    hyp_svc = _FixedHypothesisService(result=_hyp_result())
    svc = _make_service(hyp_svc=hyp_svc)
    result = svc.generate_strategy(_input())
    assert result.hypothesis.hypothesis == _HYP_OUTPUT.hypothesis


def test_success_candidate_set() -> None:
    svc = _make_service()
    result = svc.generate_strategy(_input())
    assert result.research_candidate is not None


def test_success_candidate_matches_stage2_output() -> None:
    cand_svc = _FixedCandidateService(result=_cand_result())
    svc = _make_service(cand_svc=cand_svc)
    result = svc.generate_strategy(_input())
    assert result.research_candidate.id == _CANDIDATE.id


def test_success_strategy_spec_set() -> None:
    svc = _make_service()
    result = svc.generate_strategy(_input())
    assert result.strategy_spec is not None


def test_success_strategy_spec_matches_stage2_output() -> None:
    cand_svc = _FixedCandidateService(result=_cand_result(spec=_SPEC))
    svc = _make_service(cand_svc=cand_svc)
    result = svc.generate_strategy(_input())
    assert result.strategy_spec.name == _SPEC.name


def test_success_no_errors() -> None:
    svc = _make_service()
    result = svc.generate_strategy(_input())
    assert result.errors == []


# ---------------------------------------------------------------------------
# ResearchPipelineService: hypothesis stage failure
# ---------------------------------------------------------------------------


def test_hypothesis_failure_returns_invalid() -> None:
    hyp_svc = _FixedHypothesisService(raises=True)
    svc = _make_service(hyp_svc=hyp_svc)
    result = svc.generate_strategy(_input())
    assert result.valid is False


def test_hypothesis_failure_hypothesis_is_none() -> None:
    hyp_svc = _FixedHypothesisService(raises=True)
    svc = _make_service(hyp_svc=hyp_svc)
    result = svc.generate_strategy(_input())
    assert result.hypothesis is None


def test_hypothesis_failure_candidate_is_none() -> None:
    hyp_svc = _FixedHypothesisService(raises=True)
    svc = _make_service(hyp_svc=hyp_svc)
    result = svc.generate_strategy(_input())
    assert result.research_candidate is None


def test_hypothesis_failure_spec_is_none() -> None:
    hyp_svc = _FixedHypothesisService(raises=True)
    svc = _make_service(hyp_svc=hyp_svc)
    result = svc.generate_strategy(_input())
    assert result.strategy_spec is None


def test_hypothesis_failure_error_message_contains_exception() -> None:
    hyp_svc = _FixedHypothesisService(raises=True, exception_message="bad JSON returned")
    svc = _make_service(hyp_svc=hyp_svc)
    result = svc.generate_strategy(_input())
    assert len(result.errors) == 1
    assert "bad JSON returned" in result.errors[0]


def test_hypothesis_failure_does_not_raise() -> None:
    hyp_svc = _FixedHypothesisService(raises=True)
    svc = _make_service(hyp_svc=hyp_svc)
    result = svc.generate_strategy(_input())
    assert result is not None


def test_hypothesis_failure_candidate_service_not_called() -> None:
    hyp_svc = _FixedHypothesisService(raises=True)
    cand_svc = _FixedCandidateService()
    svc = _make_service(hyp_svc=hyp_svc, cand_svc=cand_svc)
    svc.generate_strategy(_input())
    assert cand_svc.call_count == 0


# ---------------------------------------------------------------------------
# ResearchPipelineService: candidate stage failure
# ---------------------------------------------------------------------------


def test_candidate_failure_returns_invalid() -> None:
    cand_svc = _FixedCandidateService(result=_cand_result(valid=False))
    svc = _make_service(cand_svc=cand_svc)
    result = svc.generate_strategy(_input())
    assert result.valid is False


def test_candidate_failure_hypothesis_set() -> None:
    cand_svc = _FixedCandidateService(result=_cand_result(valid=False))
    svc = _make_service(cand_svc=cand_svc)
    result = svc.generate_strategy(_input())
    assert result.hypothesis is not None


def test_candidate_failure_spec_is_none() -> None:
    cand_svc = _FixedCandidateService(result=_cand_result(valid=False))
    svc = _make_service(cand_svc=cand_svc)
    result = svc.generate_strategy(_input())
    assert result.strategy_spec is None


def test_candidate_failure_errors_propagated() -> None:
    cand_svc = _FixedCandidateService(
        result=_cand_result(valid=False, errors=["name is required"])
    )
    svc = _make_service(cand_svc=cand_svc)
    result = svc.generate_strategy(_input())
    assert "name is required" in result.errors


def test_candidate_failure_candidate_passed_through() -> None:
    cand_svc = _FixedCandidateService(
        result=_cand_result(valid=False, candidate=_CANDIDATE)
    )
    svc = _make_service(cand_svc=cand_svc)
    result = svc.generate_strategy(_input())
    assert result.research_candidate is not None
    assert result.research_candidate.id == _CANDIDATE.id


def test_candidate_failure_does_not_raise() -> None:
    cand_svc = _FixedCandidateService(result=_cand_result(valid=False))
    svc = _make_service(cand_svc=cand_svc)
    result = svc.generate_strategy(_input())
    assert result is not None


# ---------------------------------------------------------------------------
# ResearchPipelineService: warnings aggregation
# ---------------------------------------------------------------------------


def test_hypothesis_warnings_propagated() -> None:
    hyp_svc = _FixedHypothesisService(result=_hyp_result(warnings=["hyp warn"]))
    svc = _make_service(hyp_svc=hyp_svc)
    result = svc.generate_strategy(_input())
    assert "hyp warn" in result.warnings


def test_candidate_warnings_propagated() -> None:
    cand_svc = _FixedCandidateService(result=_cand_result(warnings=["cand warn"]))
    svc = _make_service(cand_svc=cand_svc)
    result = svc.generate_strategy(_input())
    assert "cand warn" in result.warnings


def test_both_stage_warnings_aggregated() -> None:
    hyp_svc = _FixedHypothesisService(result=_hyp_result(warnings=["hyp warn"]))
    cand_svc = _FixedCandidateService(result=_cand_result(warnings=["cand warn"]))
    svc = _make_service(hyp_svc=hyp_svc, cand_svc=cand_svc)
    result = svc.generate_strategy(_input())
    assert "hyp warn" in result.warnings
    assert "cand warn" in result.warnings


def test_candidate_warnings_propagated_on_failure() -> None:
    cand_svc = _FixedCandidateService(
        result=_cand_result(valid=False, warnings=["cand warn on fail"])
    )
    svc = _make_service(cand_svc=cand_svc)
    result = svc.generate_strategy(_input())
    assert "cand warn on fail" in result.warnings


def test_hypothesis_warnings_empty_when_hypothesis_fails() -> None:
    hyp_svc = _FixedHypothesisService(raises=True)
    svc = _make_service(hyp_svc=hyp_svc)
    result = svc.generate_strategy(_input())
    assert result.warnings == []


# ---------------------------------------------------------------------------
# ResearchPipelineService: service call counts
# ---------------------------------------------------------------------------


def test_hypothesis_service_called_once_on_success() -> None:
    hyp_svc = _FixedHypothesisService()
    svc = _make_service(hyp_svc=hyp_svc)
    svc.generate_strategy(_input())
    assert hyp_svc.call_count == 1


def test_candidate_service_called_once_on_success() -> None:
    cand_svc = _FixedCandidateService()
    svc = _make_service(cand_svc=cand_svc)
    svc.generate_strategy(_input())
    assert cand_svc.call_count == 1


def test_hypothesis_service_called_once_on_candidate_failure() -> None:
    hyp_svc = _FixedHypothesisService()
    cand_svc = _FixedCandidateService(result=_cand_result(valid=False))
    svc = _make_service(hyp_svc=hyp_svc, cand_svc=cand_svc)
    svc.generate_strategy(_input())
    assert hyp_svc.call_count == 1


# ---------------------------------------------------------------------------
# ResearchPipelineService: hypothesis text threaded into candidate input
# ---------------------------------------------------------------------------


def test_hypothesis_output_text_used_for_candidate_input() -> None:
    generated_hypothesis = "Generated: volatility clustering hypothesis."
    hyp_svc = _FixedHypothesisService(result=_hyp_result(hypothesis=generated_hypothesis))
    cand_svc = _FixedCandidateService()
    svc = _make_service(hyp_svc=hyp_svc, cand_svc=cand_svc)
    svc.generate_strategy(_input())
    assert cand_svc.received_input is not None
    assert cand_svc.received_input.hypothesis == generated_hypothesis


def test_universe_passed_through_to_candidate_input() -> None:
    cand_svc = _FixedCandidateService()
    svc = _make_service(cand_svc=cand_svc)
    svc.generate_strategy(_input(universe=["QQQ", "IWM"]))
    assert cand_svc.received_input.universe == ["QQQ", "IWM"]


def test_constraints_passed_through_to_candidate_input() -> None:
    cand_svc = _FixedCandidateService()
    svc = _make_service(cand_svc=cand_svc)
    svc.generate_strategy(_input(constraints={"max_drawdown": 0.15}))
    assert cand_svc.received_input.constraints == {"max_drawdown": 0.15}


def test_universe_passed_to_hypothesis_service() -> None:
    hyp_svc = _FixedHypothesisService()
    svc = _make_service(hyp_svc=hyp_svc)
    svc.generate_strategy(_input(universe=["QQQ"]))
    assert hyp_svc.received_universe == ["QQQ"]


# ---------------------------------------------------------------------------
# ResearchPipelineService: determinism
# ---------------------------------------------------------------------------


def test_two_calls_with_same_input_produce_same_hypothesis() -> None:
    svc = _make_service()
    r1 = svc.generate_strategy(_input())
    r2 = svc.generate_strategy(_input())
    assert r1.hypothesis.hypothesis == r2.hypothesis.hypothesis


def test_two_calls_with_same_input_produce_same_candidate_name() -> None:
    svc = _make_service()
    r1 = svc.generate_strategy(_input())
    r2 = svc.generate_strategy(_input())
    assert r1.research_candidate.name == r2.research_candidate.name


# ---------------------------------------------------------------------------
# _corpus_from_input helper
# ---------------------------------------------------------------------------


def test_corpus_from_input_has_one_document() -> None:
    inp = _input(hypothesis="test context")
    corpus = _corpus_from_input(inp)
    assert len(corpus.documents) == 1


def test_corpus_from_input_document_contains_hypothesis_text() -> None:
    inp = _input(hypothesis="test hypothesis content")
    corpus = _corpus_from_input(inp)
    assert corpus.documents[0].content == "test hypothesis content"


def test_corpus_from_input_document_symbols_match_universe() -> None:
    inp = _input(universe=["SPY", "QQQ"])
    corpus = _corpus_from_input(inp)
    assert corpus.documents[0].symbols == ["SPY", "QQQ"]


# ---------------------------------------------------------------------------
# Package-level imports from src.research_pipeline
# ---------------------------------------------------------------------------


def test_package_exports_result() -> None:
    from src.research_pipeline import ResearchPipelineResult as R
    assert R is ResearchPipelineResult


def test_package_exports_service() -> None:
    from src.research_pipeline import ResearchPipelineService as S
    assert S is ResearchPipelineService
