"""Tests for Phase 13A: Research Candidate Model.

Covers:
  - CandidateStatus enum values and str-subclass contract
  - ResearchHypothesis to_dict / from_dict
  - ResearchCandidate construction, auto-id, mutable default isolation
  - ResearchCandidate to_dict / from_dict round-trip
  - ResearchCandidateValidationResult to_dict / from_dict
  - ResearchCandidateValidator: all top-level errors and warnings
  - ResearchCandidateValidator: sub-validator error and warning aggregation
    with model-layer prefixes
  - research_candidate_to_json: determinism and key sorting
  - Package-level imports
"""

import json

from src.alpha.model import AlphaFactor, AlphaFactorType, AlphaModel
from src.execution.model import (
    ExecutionCost,
    ExecutionCostModel,
    ExecutionFrequency,
    ExecutionModel,
    ExecutionStyle,
)
from src.portfolio.model import (
    PortfolioConstraints,
    PortfolioModel,
    PortfolioSelectionMethod,
    PortfolioWeightingMethod,
)
from src.research_candidate.model import (
    CandidateStatus,
    ResearchCandidate,
    ResearchCandidateValidationResult,
    ResearchCandidateValidator,
    ResearchHypothesis,
    research_candidate_to_json,
)
from src.risk.model import RiskConstraint, RiskConstraintType, RiskModel


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _hypothesis(**kwargs) -> ResearchHypothesis:
    """Return a valid ResearchHypothesis with sensible defaults."""
    defaults: dict = {
        "title": "12-Month Momentum Factor",
        "statement": "Securities with high 12-month past returns continue to outperform",
        "rationale": "Supported by Jegadeesh & Titman (1993) and subsequent replications",
        "expected_edge": "Systematic momentum premium of ~1% per month in US equities",
        "risks": ["Mean reversion after large drawdowns", "Crowding risk"],
    }
    defaults.update(kwargs)
    return ResearchHypothesis(**defaults)


def _alpha_factor(**kwargs) -> AlphaFactor:
    """Return a valid AlphaFactor."""
    defaults: dict = {
        "name": "momentum-12m",
        "factor_type": AlphaFactorType.MOMENTUM,
        "lookback": 252,
        "weight": 1.0,
        "direction": "positive",
    }
    defaults.update(kwargs)
    return AlphaFactor(**defaults)


def _alpha_model(**kwargs) -> AlphaModel:
    """Return a valid AlphaModel."""
    defaults: dict = {
        "name": "momentum-alpha",
        "description": "Simple 12-month momentum",
        "factors": [_alpha_factor()],
        "score_method": "weighted_sum",
        "entry_threshold": 0.5,
        "exit_threshold": 0.0,
    }
    defaults.update(kwargs)
    return AlphaModel(**defaults)


def _constraints(**kwargs) -> PortfolioConstraints:
    """Return valid PortfolioConstraints."""
    defaults: dict = {
        "max_positions": 20,
        "max_position_pct": 0.10,
        "min_position_pct": 0.02,
        "allow_cash": True,
        "long_only": True,
    }
    defaults.update(kwargs)
    return PortfolioConstraints(**defaults)


def _portfolio_model(**kwargs) -> PortfolioModel:
    """Return a valid PortfolioModel."""
    defaults: dict = {
        "name": "top-20-equal-weight",
        "description": "Top 20 assets, equal weight",
        "selection_method": PortfolioSelectionMethod.TOP_N,
        "selection_value": 20.0,
        "weighting_method": PortfolioWeightingMethod.EQUAL_WEIGHT,
        "constraints": _constraints(),
        "rebalance_frequency": "monthly",
    }
    defaults.update(kwargs)
    return PortfolioModel(**defaults)


def _risk_model(**kwargs) -> RiskModel:
    """Return a valid RiskModel."""
    defaults: dict = {
        "name": "conservative-risk",
        "description": "20% max drawdown, no shorting",
        "constraints": [
            RiskConstraint(
                constraint_type=RiskConstraintType.MAX_DRAWDOWN,
                value=0.20,
            )
        ],
        "allow_margin": False,
        "allow_shorting": False,
    }
    defaults.update(kwargs)
    return RiskModel(**defaults)


def _execution_model(**kwargs) -> ExecutionModel:
    """Return a valid ExecutionModel (no execution warnings by default)."""
    defaults: dict = {
        "name": "market-close-daily",
        "description": "Daily close execution with 5 bps slippage",
        "style": ExecutionStyle.MARKET_CLOSE,
        "frequency": ExecutionFrequency.DAILY,
        "cost": ExecutionCost(model=ExecutionCostModel.FIXED_BPS, value=5.0),
        "allow_partial_fills": True,
        "minimum_holding_days": 1,
    }
    defaults.update(kwargs)
    return ExecutionModel(**defaults)


def _candidate(**kwargs) -> ResearchCandidate:
    """Return a valid ResearchCandidate with a stable test id."""
    defaults: dict = {
        "id": "test-candidate-001",
        "name": "momentum-candidate-v1",
        "description": "Price momentum with top-20 equal-weight portfolio",
        "hypothesis": _hypothesis(),
        "alpha_model": _alpha_model(),
        "portfolio_model": _portfolio_model(),
        "risk_model": _risk_model(),
        "execution_model": _execution_model(),
        "status": CandidateStatus.DRAFT,
        "tags": ["momentum", "equity"],
        "notes": ["Initial prototype"],
    }
    defaults.update(kwargs)
    return ResearchCandidate(**defaults)


# ---------------------------------------------------------------------------
# CandidateStatus — enum values
# ---------------------------------------------------------------------------


def test_status_draft_value():
    assert CandidateStatus.DRAFT.value == "draft"


def test_status_validated_value():
    assert CandidateStatus.VALIDATED.value == "validated"


def test_status_backtested_value():
    assert CandidateStatus.BACKTESTED.value == "backtested"


def test_status_rejected_value():
    assert CandidateStatus.REJECTED.value == "rejected"


def test_status_promoted_value():
    assert CandidateStatus.PROMOTED.value == "promoted"


def test_status_is_str_subclass():
    assert isinstance(CandidateStatus.DRAFT, str)


def test_status_from_string():
    assert CandidateStatus("validated") is CandidateStatus.VALIDATED


# ---------------------------------------------------------------------------
# ResearchHypothesis — construction and serialization
# ---------------------------------------------------------------------------


def test_hypothesis_to_dict_has_title():
    h = _hypothesis(title="Momentum Edge")
    assert h.to_dict()["title"] == "Momentum Edge"


def test_hypothesis_to_dict_has_statement():
    h = _hypothesis(statement="Prices trend")
    assert h.to_dict()["statement"] == "Prices trend"


def test_hypothesis_to_dict_has_rationale():
    h = _hypothesis(rationale="Academic literature")
    assert h.to_dict()["rationale"] == "Academic literature"


def test_hypothesis_to_dict_has_expected_edge():
    h = _hypothesis(expected_edge="1% monthly alpha")
    assert h.to_dict()["expected_edge"] == "1% monthly alpha"


def test_hypothesis_to_dict_risks_contains_items():
    h = _hypothesis(risks=["crowding"])
    assert h.to_dict()["risks"] == ["crowding"]


def test_hypothesis_to_dict_risks_is_copy():
    h = _hypothesis(risks=["crowding"])
    d = h.to_dict()
    d["risks"].append("mutation")
    assert h.risks == ["crowding"]


def test_hypothesis_from_dict_round_trip():
    original = _hypothesis()
    restored = ResearchHypothesis.from_dict(original.to_dict())
    assert restored.title == original.title
    assert restored.statement == original.statement
    assert restored.rationale == original.rationale
    assert restored.expected_edge == original.expected_edge
    assert restored.risks == original.risks


def test_hypothesis_from_dict_risks_defaults_to_empty():
    data = {
        "title": "T",
        "statement": "S",
        "rationale": "R",
        "expected_edge": "E",
    }
    h = ResearchHypothesis.from_dict(data)
    assert h.risks == []


def test_hypothesis_risks_default_not_shared_across_instances():
    h1 = ResearchHypothesis(
        title="T1", statement="S", rationale="R", expected_edge="E"
    )
    h2 = ResearchHypothesis(
        title="T2", statement="S", rationale="R", expected_edge="E"
    )
    h1.risks.append("x")
    assert h2.risks == []


# ---------------------------------------------------------------------------
# ResearchCandidate — construction defaults
# ---------------------------------------------------------------------------


def test_candidate_status_defaults_to_draft():
    c = ResearchCandidate(
        name="n",
        description="d",
        hypothesis=_hypothesis(),
        alpha_model=_alpha_model(),
        portfolio_model=_portfolio_model(),
        risk_model=_risk_model(),
        execution_model=_execution_model(),
    )
    assert c.status is CandidateStatus.DRAFT


def test_candidate_id_auto_generated():
    c = ResearchCandidate(
        name="n",
        description="d",
        hypothesis=_hypothesis(),
        alpha_model=_alpha_model(),
        portfolio_model=_portfolio_model(),
        risk_model=_risk_model(),
        execution_model=_execution_model(),
    )
    assert isinstance(c.id, str) and len(c.id) > 0


def test_candidate_two_instances_have_different_auto_ids():
    def _make():
        return ResearchCandidate(
            name="n",
            description="d",
            hypothesis=_hypothesis(),
            alpha_model=_alpha_model(),
            portfolio_model=_portfolio_model(),
            risk_model=_risk_model(),
            execution_model=_execution_model(),
        )

    assert _make().id != _make().id


def test_candidate_tags_default_not_shared_across_instances():
    def _make():
        return ResearchCandidate(
            name="n",
            description="d",
            hypothesis=_hypothesis(),
            alpha_model=_alpha_model(),
            portfolio_model=_portfolio_model(),
            risk_model=_risk_model(),
            execution_model=_execution_model(),
        )

    c1, c2 = _make(), _make()
    c1.tags.append("mutated")
    assert c2.tags == []


def test_candidate_notes_default_not_shared_across_instances():
    def _make():
        return ResearchCandidate(
            name="n",
            description="d",
            hypothesis=_hypothesis(),
            alpha_model=_alpha_model(),
            portfolio_model=_portfolio_model(),
            risk_model=_risk_model(),
            execution_model=_execution_model(),
        )

    c1, c2 = _make(), _make()
    c1.notes.append("mutated")
    assert c2.notes == []


# ---------------------------------------------------------------------------
# ResearchCandidate — serialization
# ---------------------------------------------------------------------------


def test_candidate_to_dict_has_id():
    c = _candidate(id="rc-42")
    assert c.to_dict()["id"] == "rc-42"


def test_candidate_to_dict_has_name():
    c = _candidate(name="my-candidate")
    assert c.to_dict()["name"] == "my-candidate"


def test_candidate_to_dict_has_description():
    c = _candidate(description="desc")
    assert c.to_dict()["description"] == "desc"


def test_candidate_to_dict_hypothesis_is_dict():
    c = _candidate()
    assert isinstance(c.to_dict()["hypothesis"], dict)
    assert "title" in c.to_dict()["hypothesis"]


def test_candidate_to_dict_alpha_model_is_dict():
    c = _candidate()
    assert isinstance(c.to_dict()["alpha_model"], dict)


def test_candidate_to_dict_portfolio_model_is_dict():
    c = _candidate()
    assert isinstance(c.to_dict()["portfolio_model"], dict)


def test_candidate_to_dict_risk_model_is_dict():
    c = _candidate()
    assert isinstance(c.to_dict()["risk_model"], dict)


def test_candidate_to_dict_execution_model_is_dict():
    c = _candidate()
    assert isinstance(c.to_dict()["execution_model"], dict)


def test_candidate_to_dict_status_is_string():
    c = _candidate(status=CandidateStatus.VALIDATED)
    assert c.to_dict()["status"] == "validated"


def test_candidate_to_dict_tags_is_copy():
    c = _candidate(tags=["a", "b"])
    d = c.to_dict()
    d["tags"].append("mutation")
    assert c.tags == ["a", "b"]


def test_candidate_to_dict_notes_is_copy():
    c = _candidate(notes=["n1"])
    d = c.to_dict()
    d["notes"].append("mutation")
    assert c.notes == ["n1"]


def test_candidate_from_dict_round_trip():
    original = _candidate()
    restored = ResearchCandidate.from_dict(original.to_dict())
    assert restored.id == original.id
    assert restored.name == original.name
    assert restored.description == original.description
    assert restored.status == original.status
    assert restored.tags == original.tags
    assert restored.notes == original.notes
    assert restored.hypothesis.title == original.hypothesis.title
    assert restored.alpha_model.name == original.alpha_model.name
    assert restored.portfolio_model.name == original.portfolio_model.name
    assert restored.risk_model.name == original.risk_model.name
    assert restored.execution_model.name == original.execution_model.name


def test_candidate_from_dict_status_parsed():
    c = _candidate(status=CandidateStatus.PROMOTED)
    restored = ResearchCandidate.from_dict(c.to_dict())
    assert restored.status is CandidateStatus.PROMOTED


# ---------------------------------------------------------------------------
# ResearchCandidateValidationResult — serialization
# ---------------------------------------------------------------------------


def test_result_to_dict_valid_field():
    r = ResearchCandidateValidationResult(valid=True, errors=[], warnings=["w"])
    assert r.to_dict()["valid"] is True


def test_result_to_dict_errors_field():
    r = ResearchCandidateValidationResult(valid=False, errors=["e1"], warnings=[])
    assert r.to_dict()["errors"] == ["e1"]


def test_result_to_dict_warnings_field():
    r = ResearchCandidateValidationResult(valid=True, errors=[], warnings=["w1"])
    assert r.to_dict()["warnings"] == ["w1"]


def test_result_from_dict_round_trip():
    original = ResearchCandidateValidationResult(
        valid=False, errors=["err"], warnings=["warn"]
    )
    restored = ResearchCandidateValidationResult.from_dict(original.to_dict())
    assert restored.valid == original.valid
    assert restored.errors == original.errors
    assert restored.warnings == original.warnings


def test_result_errors_default_not_shared():
    r1 = ResearchCandidateValidationResult(valid=True)
    r2 = ResearchCandidateValidationResult(valid=True)
    r1.errors.append("e")
    assert r2.errors == []


def test_result_warnings_default_not_shared():
    r1 = ResearchCandidateValidationResult(valid=True)
    r2 = ResearchCandidateValidationResult(valid=True)
    r1.warnings.append("w")
    assert r2.warnings == []


# ---------------------------------------------------------------------------
# ResearchCandidateValidator — valid candidate
# ---------------------------------------------------------------------------


def test_valid_candidate_is_valid():
    result = ResearchCandidateValidator().validate(_candidate())
    assert result.valid is True


def test_valid_candidate_has_no_errors():
    result = ResearchCandidateValidator().validate(_candidate())
    assert result.errors == []


def test_valid_candidate_with_draft_status_has_draft_warning():
    c = _candidate(status=CandidateStatus.DRAFT)
    result = ResearchCandidateValidator().validate(c)
    assert any("DRAFT" in w for w in result.warnings)


# ---------------------------------------------------------------------------
# ResearchCandidateValidator — name errors
# ---------------------------------------------------------------------------


def test_empty_name_is_invalid():
    result = ResearchCandidateValidator().validate(_candidate(name=""))
    assert result.valid is False


def test_empty_name_error_mentions_name():
    result = ResearchCandidateValidator().validate(_candidate(name=""))
    assert any("name" in e for e in result.errors)


def test_whitespace_name_is_invalid():
    result = ResearchCandidateValidator().validate(_candidate(name="   "))
    assert result.valid is False


# ---------------------------------------------------------------------------
# ResearchCandidateValidator — description errors
# ---------------------------------------------------------------------------


def test_empty_description_is_invalid():
    result = ResearchCandidateValidator().validate(_candidate(description=""))
    assert result.valid is False


def test_empty_description_error_mentions_description():
    result = ResearchCandidateValidator().validate(_candidate(description=""))
    assert any("description" in e for e in result.errors)


# ---------------------------------------------------------------------------
# ResearchCandidateValidator — hypothesis content errors
# ---------------------------------------------------------------------------


def test_empty_hypothesis_title_is_invalid():
    c = _candidate(hypothesis=_hypothesis(title=""))
    result = ResearchCandidateValidator().validate(c)
    assert result.valid is False


def test_empty_hypothesis_title_error_mentions_title():
    c = _candidate(hypothesis=_hypothesis(title=""))
    result = ResearchCandidateValidator().validate(c)
    assert any("hypothesis.title" in e for e in result.errors)


def test_whitespace_hypothesis_title_is_invalid():
    c = _candidate(hypothesis=_hypothesis(title="   "))
    result = ResearchCandidateValidator().validate(c)
    assert result.valid is False


def test_empty_hypothesis_statement_is_invalid():
    c = _candidate(hypothesis=_hypothesis(statement=""))
    result = ResearchCandidateValidator().validate(c)
    assert result.valid is False


def test_empty_hypothesis_statement_error_mentions_statement():
    c = _candidate(hypothesis=_hypothesis(statement=""))
    result = ResearchCandidateValidator().validate(c)
    assert any("hypothesis.statement" in e for e in result.errors)


# ---------------------------------------------------------------------------
# ResearchCandidateValidator — sub-validator error aggregation
# ---------------------------------------------------------------------------


def test_invalid_alpha_model_makes_candidate_invalid():
    c = _candidate(alpha_model=_alpha_model(name=""))
    result = ResearchCandidateValidator().validate(c)
    assert result.valid is False


def test_invalid_alpha_model_errors_prefixed_with_alpha_model():
    c = _candidate(alpha_model=_alpha_model(name=""))
    result = ResearchCandidateValidator().validate(c)
    assert any(e.startswith("alpha model:") for e in result.errors)


def test_invalid_portfolio_model_makes_candidate_invalid():
    c = _candidate(portfolio_model=_portfolio_model(name=""))
    result = ResearchCandidateValidator().validate(c)
    assert result.valid is False


def test_invalid_portfolio_model_errors_prefixed_with_portfolio_model():
    c = _candidate(portfolio_model=_portfolio_model(name=""))
    result = ResearchCandidateValidator().validate(c)
    assert any(e.startswith("portfolio model:") for e in result.errors)


def test_invalid_risk_model_makes_candidate_invalid():
    c = _candidate(risk_model=_risk_model(name=""))
    result = ResearchCandidateValidator().validate(c)
    assert result.valid is False


def test_invalid_risk_model_errors_prefixed_with_risk_model():
    c = _candidate(risk_model=_risk_model(name=""))
    result = ResearchCandidateValidator().validate(c)
    assert any(e.startswith("risk model:") for e in result.errors)


def test_invalid_execution_model_makes_candidate_invalid():
    c = _candidate(execution_model=_execution_model(name=""))
    result = ResearchCandidateValidator().validate(c)
    assert result.valid is False


def test_invalid_execution_model_errors_prefixed_with_execution_model():
    c = _candidate(execution_model=_execution_model(name=""))
    result = ResearchCandidateValidator().validate(c)
    assert any(e.startswith("execution model:") for e in result.errors)


# ---------------------------------------------------------------------------
# ResearchCandidateValidator — sub-validator warning propagation
# ---------------------------------------------------------------------------


def test_sub_validator_warning_propagated_to_candidate_result():
    # allow_partial_fills=False triggers an ExecutionModelValidator warning.
    c = _candidate(execution_model=_execution_model(allow_partial_fills=False))
    result = ResearchCandidateValidator().validate(c)
    assert any("execution model:" in w for w in result.warnings)


def test_sub_validator_warning_is_prefixed_with_layer_name():
    c = _candidate(execution_model=_execution_model(allow_partial_fills=False))
    result = ResearchCandidateValidator().validate(c)
    sub_warns = [w for w in result.warnings if w.startswith("execution model:")]
    assert len(sub_warns) >= 1


def test_sub_validator_warning_candidate_still_valid():
    c = _candidate(execution_model=_execution_model(allow_partial_fills=False))
    result = ResearchCandidateValidator().validate(c)
    assert result.valid is True


# ---------------------------------------------------------------------------
# ResearchCandidateValidator — top-level warnings
# ---------------------------------------------------------------------------


def test_no_tags_produces_warning():
    c = _candidate(tags=[])
    result = ResearchCandidateValidator().validate(c)
    assert any("no tags" in w for w in result.warnings)


def test_no_tags_candidate_is_still_valid():
    c = _candidate(tags=[])
    result = ResearchCandidateValidator().validate(c)
    assert result.valid is True


def test_tags_present_suppresses_tags_warning():
    c = _candidate(tags=["momentum"])
    result = ResearchCandidateValidator().validate(c)
    assert not any("no tags" in w for w in result.warnings)


def test_no_notes_produces_warning():
    c = _candidate(notes=[])
    result = ResearchCandidateValidator().validate(c)
    assert any("no notes" in w for w in result.warnings)


def test_no_notes_candidate_is_still_valid():
    c = _candidate(notes=[])
    result = ResearchCandidateValidator().validate(c)
    assert result.valid is True


def test_notes_present_suppresses_notes_warning():
    c = _candidate(notes=["Initial design"])
    result = ResearchCandidateValidator().validate(c)
    assert not any("no notes" in w for w in result.warnings)


def test_draft_status_produces_warning():
    c = _candidate(status=CandidateStatus.DRAFT)
    result = ResearchCandidateValidator().validate(c)
    assert any("DRAFT" in w for w in result.warnings)


def test_draft_status_candidate_is_still_valid():
    c = _candidate(status=CandidateStatus.DRAFT)
    result = ResearchCandidateValidator().validate(c)
    assert result.valid is True


def test_non_draft_status_no_draft_warning():
    c = _candidate(status=CandidateStatus.VALIDATED)
    result = ResearchCandidateValidator().validate(c)
    assert not any("DRAFT" in w for w in result.warnings)


def test_validated_status_no_draft_warning():
    c = _candidate(status=CandidateStatus.PROMOTED)
    result = ResearchCandidateValidator().validate(c)
    assert not any("DRAFT" in w for w in result.warnings)


# ---------------------------------------------------------------------------
# research_candidate_to_json — determinism and structure
# ---------------------------------------------------------------------------


def test_to_json_is_deterministic():
    c = _candidate()
    assert research_candidate_to_json(c) == research_candidate_to_json(c)


def test_to_json_produces_valid_json():
    c = _candidate()
    parsed = json.loads(research_candidate_to_json(c))
    assert isinstance(parsed, dict)


def test_to_json_top_level_keys_are_sorted():
    c = _candidate()
    parsed = json.loads(research_candidate_to_json(c))
    keys = list(parsed.keys())
    assert keys == sorted(keys)


def test_to_json_includes_candidate_name():
    c = _candidate(name="my-candidate")
    parsed = json.loads(research_candidate_to_json(c))
    assert parsed["name"] == "my-candidate"


# ---------------------------------------------------------------------------
# Package-level imports
# ---------------------------------------------------------------------------


def test_all_names_importable_from_package():
    from src.research_candidate import (  # noqa: F401
        CandidateStatus,
        ResearchCandidate,
        ResearchCandidateValidationResult,
        ResearchCandidateValidator,
        ResearchHypothesis,
        research_candidate_to_json,
    )
    assert CandidateStatus.DRAFT.value == "draft"
    assert ResearchCandidateValidator is not None
