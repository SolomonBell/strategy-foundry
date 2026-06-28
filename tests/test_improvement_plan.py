"""Tests for src/improvement/improvement_plan.py."""

from __future__ import annotations

from datetime import datetime

from src.improvement.improvement_plan import (
    GENERATOR,
    VERSION,
    ImprovementChange,
    ImprovementPlan,
)


# ---------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------


def _make_change(**overrides) -> ImprovementChange:
    defaults = dict(
        field_path="stop_loss_pct",
        old_value=-0.12,
        proposed_value=-0.08,
        reason="Drawdown exceeded 30%.",
        expected_impact="Reduce maximum drawdown.",
        confidence=0.7,
    )
    defaults.update(overrides)
    return ImprovementChange(**defaults)


def _make_plan(**overrides) -> ImprovementPlan:
    defaults = dict(
        source_strategy_name="TestStrategy",
        source_score=27.0,
        source_passed=False,
        changes=[_make_change()],
        rationale="Strategy failed due to high drawdown.",
        expected_overall_impact="high",
        confidence_score=0.4,
        warnings=[],
    )
    defaults.update(overrides)
    return ImprovementPlan(**defaults)


# ---------------------------------------------------------------------------
# ImprovementChange construction
# ---------------------------------------------------------------------------


def test_change_field_path_stored():
    c = _make_change(field_path="signals[0].lookback")
    assert c.field_path == "signals[0].lookback"


def test_change_old_value_none():
    c = _make_change(old_value=None)
    assert c.old_value is None


def test_change_old_value_numeric():
    c = _make_change(old_value=-0.12)
    assert c.old_value == -0.12


def test_change_proposed_value_stored():
    c = _make_change(proposed_value=-0.08)
    assert c.proposed_value == -0.08


def test_change_proposed_value_string():
    c = _make_change(proposed_value="Add a regime filter.")
    assert c.proposed_value == "Add a regime filter."


def test_change_reason_stored():
    c = _make_change(reason="Drawdown too high.")
    assert c.reason == "Drawdown too high."


def test_change_expected_impact_stored():
    c = _make_change(expected_impact="Lower drawdown.")
    assert c.expected_impact == "Lower drawdown."


def test_change_confidence_stored():
    c = _make_change(confidence=0.65)
    assert c.confidence == 0.65


# ---------------------------------------------------------------------------
# ImprovementChange to_dict
# ---------------------------------------------------------------------------


def test_change_to_dict_has_all_keys():
    c = _make_change()
    d = c.to_dict()
    expected = {
        "field_path", "old_value", "proposed_value",
        "reason", "expected_impact", "confidence",
    }
    assert set(d.keys()) == expected


def test_change_to_dict_field_path():
    c = _make_change(field_path="stop_loss_pct")
    assert c.to_dict()["field_path"] == "stop_loss_pct"


def test_change_to_dict_old_value_none():
    c = _make_change(old_value=None)
    assert c.to_dict()["old_value"] is None


def test_change_to_dict_confidence():
    c = _make_change(confidence=0.5)
    assert c.to_dict()["confidence"] == 0.5


# ---------------------------------------------------------------------------
# ImprovementChange from_dict round-trip
# ---------------------------------------------------------------------------


def test_change_from_dict_round_trip_field_path():
    c = _make_change(field_path="signals[1].lookback")
    assert ImprovementChange.from_dict(c.to_dict()).field_path == "signals[1].lookback"


def test_change_from_dict_round_trip_old_value_none():
    c = _make_change(old_value=None)
    assert ImprovementChange.from_dict(c.to_dict()).old_value is None


def test_change_from_dict_round_trip_proposed_value_numeric():
    c = _make_change(proposed_value=-0.08)
    assert ImprovementChange.from_dict(c.to_dict()).proposed_value == -0.08


def test_change_from_dict_round_trip_proposed_value_string():
    c = _make_change(proposed_value="advisory text")
    assert ImprovementChange.from_dict(c.to_dict()).proposed_value == "advisory text"


def test_change_from_dict_round_trip_reason():
    c = _make_change(reason="Specific reason.")
    assert ImprovementChange.from_dict(c.to_dict()).reason == "Specific reason."


def test_change_from_dict_round_trip_confidence():
    c = _make_change(confidence=0.7)
    assert ImprovementChange.from_dict(c.to_dict()).confidence == 0.7


def test_change_from_dict_missing_old_value_defaults_none():
    d = _make_change().to_dict()
    del d["old_value"]
    c = ImprovementChange.from_dict(d)
    assert c.old_value is None


# ---------------------------------------------------------------------------
# ImprovementPlan construction
# ---------------------------------------------------------------------------


def test_plan_source_strategy_name_stored():
    p = _make_plan(source_strategy_name="MyStrat")
    assert p.source_strategy_name == "MyStrat"


def test_plan_source_score_stored():
    p = _make_plan(source_score=42.5)
    assert p.source_score == 42.5


def test_plan_source_passed_false():
    p = _make_plan(source_passed=False)
    assert p.source_passed is False


def test_plan_source_passed_true():
    p = _make_plan(source_passed=True)
    assert p.source_passed is True


def test_plan_default_version():
    p = _make_plan()
    assert p.version == VERSION
    assert p.version == 1


def test_plan_default_generator():
    p = _make_plan()
    assert p.generator == GENERATOR
    assert p.generator == "rule_based_v1"


def test_plan_default_source_strategy_id_is_none():
    p = _make_plan()
    assert p.source_strategy_id is None


def test_plan_custom_source_strategy_id():
    p = _make_plan(source_strategy_id="spec-uuid-123")
    assert p.source_strategy_id == "spec-uuid-123"


def test_plan_id_is_uuid_string():
    p = _make_plan()
    assert isinstance(p.id, str)
    assert len(p.id) == 36
    assert p.id.count("-") == 4


def test_plan_two_instances_have_different_ids():
    p1 = _make_plan()
    p2 = _make_plan()
    assert p1.id != p2.id


def test_plan_generated_at_is_datetime():
    p = _make_plan()
    assert isinstance(p.generated_at, datetime)


def test_plan_generated_at_is_tz_aware():
    p = _make_plan()
    assert p.generated_at.tzinfo is not None


def test_plan_changes_stored():
    changes = [_make_change(), _make_change(field_path="universe")]
    p = _make_plan(changes=changes)
    assert len(p.changes) == 2


def test_plan_empty_changes():
    p = _make_plan(changes=[])
    assert p.changes == []


def test_plan_expected_overall_impact_stored():
    p = _make_plan(expected_overall_impact="medium")
    assert p.expected_overall_impact == "medium"


def test_plan_confidence_score_stored():
    p = _make_plan(confidence_score=0.6)
    assert p.confidence_score == 0.6


def test_plan_warnings_stored():
    p = _make_plan(warnings=["Low trade count."])
    assert p.warnings == ["Low trade count."]


def test_plan_rationale_stored():
    p = _make_plan(rationale="Primary issues: high drawdown.")
    assert p.rationale == "Primary issues: high drawdown."


# ---------------------------------------------------------------------------
# ImprovementPlan to_dict
# ---------------------------------------------------------------------------


def test_plan_to_dict_has_all_keys():
    p = _make_plan()
    d = p.to_dict()
    expected = {
        "id", "generated_at", "version", "generator",
        "source_strategy_id", "source_strategy_name", "source_score",
        "source_passed", "changes", "rationale", "expected_overall_impact",
        "confidence_score", "warnings",
    }
    assert set(d.keys()) == expected


def test_plan_to_dict_source_strategy_id_none():
    p = _make_plan()
    assert p.to_dict()["source_strategy_id"] is None


def test_plan_to_dict_generated_at_is_iso_string():
    p = _make_plan()
    generated_at = p.to_dict()["generated_at"]
    assert isinstance(generated_at, str)
    parsed = datetime.fromisoformat(generated_at)
    assert isinstance(parsed, datetime)


def test_plan_to_dict_version_is_int():
    p = _make_plan()
    assert isinstance(p.to_dict()["version"], int)


def test_plan_to_dict_changes_is_list():
    p = _make_plan()
    assert isinstance(p.to_dict()["changes"], list)


def test_plan_to_dict_changes_serialized():
    change = _make_change(field_path="stop_loss_pct")
    p = _make_plan(changes=[change])
    d = p.to_dict()
    assert d["changes"][0]["field_path"] == "stop_loss_pct"


def test_plan_to_dict_warnings_copy_not_reference():
    orig_warnings = ["warn1"]
    p = _make_plan(warnings=orig_warnings)
    d = p.to_dict()
    d["warnings"].append("extra")
    assert p.warnings == ["warn1"]


def test_plan_to_dict_changes_copy_not_reference():
    changes = [_make_change()]
    p = _make_plan(changes=changes)
    d = p.to_dict()
    d["changes"].append({"dummy": True})
    assert len(p.changes) == 1


# ---------------------------------------------------------------------------
# ImprovementPlan from_dict round-trip
# ---------------------------------------------------------------------------


def test_plan_from_dict_round_trip_strategy_name():
    p = _make_plan()
    assert ImprovementPlan.from_dict(p.to_dict()).source_strategy_name == p.source_strategy_name


def test_plan_from_dict_round_trip_source_score():
    p = _make_plan(source_score=55.5)
    assert ImprovementPlan.from_dict(p.to_dict()).source_score == 55.5


def test_plan_from_dict_round_trip_source_passed():
    p = _make_plan(source_passed=True)
    assert ImprovementPlan.from_dict(p.to_dict()).source_passed is True


def test_plan_from_dict_round_trip_changes_count():
    changes = [_make_change(), _make_change(field_path="universe")]
    p = _make_plan(changes=changes)
    restored = ImprovementPlan.from_dict(p.to_dict())
    assert len(restored.changes) == 2


def test_plan_from_dict_round_trip_change_field_path():
    change = _make_change(field_path="signals[0].lookback")
    p = _make_plan(changes=[change])
    restored = ImprovementPlan.from_dict(p.to_dict())
    assert restored.changes[0].field_path == "signals[0].lookback"


def test_plan_from_dict_round_trip_expected_impact():
    p = _make_plan(expected_overall_impact="medium")
    assert ImprovementPlan.from_dict(p.to_dict()).expected_overall_impact == "medium"


def test_plan_from_dict_round_trip_confidence_score():
    p = _make_plan(confidence_score=0.4)
    assert ImprovementPlan.from_dict(p.to_dict()).confidence_score == 0.4


def test_plan_from_dict_round_trip_id():
    p = _make_plan()
    assert ImprovementPlan.from_dict(p.to_dict()).id == p.id


def test_plan_from_dict_round_trip_rationale():
    p = _make_plan(rationale="High drawdown; 1 change proposed.")
    assert ImprovementPlan.from_dict(p.to_dict()).rationale == "High drawdown; 1 change proposed."


def test_plan_from_dict_missing_source_id_defaults_none():
    p = _make_plan()
    d = p.to_dict()
    del d["source_strategy_id"]
    restored = ImprovementPlan.from_dict(d)
    assert restored.source_strategy_id is None


def test_plan_from_dict_missing_version_defaults_to_current():
    p = _make_plan()
    d = p.to_dict()
    del d["version"]
    restored = ImprovementPlan.from_dict(d)
    assert restored.version == VERSION


def test_plan_from_dict_missing_generator_defaults_to_current():
    p = _make_plan()
    d = p.to_dict()
    del d["generator"]
    restored = ImprovementPlan.from_dict(d)
    assert restored.generator == GENERATOR


def test_plan_from_dict_empty_changes():
    p = _make_plan(changes=[])
    restored = ImprovementPlan.from_dict(p.to_dict())
    assert restored.changes == []


def test_plan_from_dict_warnings_preserved():
    p = _make_plan(warnings=["Low trade count.", "No stop-loss."])
    restored = ImprovementPlan.from_dict(p.to_dict())
    assert restored.warnings == ["Low trade count.", "No stop-loss."]
