"""Tests for src/analysis/analysis_report.py — AnalysisReport dataclass."""

from __future__ import annotations

from datetime import datetime

from src.analysis.analysis_report import VERSION, GENERATOR, AnalysisReport


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def _make_report(**overrides) -> AnalysisReport:
    defaults = dict(
        strategy_name="TestStrategy",
        executive_summary="Test summary.",
        overall_assessment="strong",
        strengths=["Good Sharpe", "Low drawdown"],
        weaknesses=[],
        risk_assessment="Risk level: LOW. Drawdown 8.0%. Sharpe 1.5.",
        benchmark_assessment="Outperformed SPY by 16.0%.",
        suggested_improvements=[],
        warnings=[],
        confidence_score=0.9,
        supporting_metrics={"score": 75.0, "passed": True},
    )
    defaults.update(overrides)
    return AnalysisReport(**defaults)


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def test_report_constructs_with_required_fields():
    r = _make_report()
    assert r.strategy_name == "TestStrategy"


def test_report_default_version():
    r = _make_report()
    assert r.version == VERSION
    assert r.version == 1


def test_report_default_generator():
    r = _make_report()
    assert r.generator == GENERATOR
    assert r.generator == "rule_based_v1"


def test_report_default_experiment_id_is_none():
    r = _make_report()
    assert r.experiment_id is None


def test_report_id_is_uuid_string():
    r = _make_report()
    assert isinstance(r.id, str)
    assert len(r.id) == 36
    assert r.id.count("-") == 4


def test_report_generated_at_is_datetime():
    r = _make_report()
    assert isinstance(r.generated_at, datetime)


def test_report_generated_at_is_tz_aware():
    r = _make_report()
    assert r.generated_at.tzinfo is not None


def test_report_two_instances_have_different_ids():
    r1 = _make_report()
    r2 = _make_report()
    assert r1.id != r2.id


def test_report_custom_experiment_id():
    r = _make_report(experiment_id="exp-123")
    assert r.experiment_id == "exp-123"


def test_report_confidence_score_stored():
    r = _make_report(confidence_score=0.6)
    assert r.confidence_score == 0.6


def test_report_supporting_metrics_stored():
    metrics = {"score": 72.0, "passed": True, "sharpe_ratio": 1.2}
    r = _make_report(supporting_metrics=metrics)
    assert r.supporting_metrics["score"] == 72.0
    assert r.supporting_metrics["sharpe_ratio"] == 1.2


# ---------------------------------------------------------------------------
# to_dict
# ---------------------------------------------------------------------------


def test_to_dict_has_all_expected_keys():
    r = _make_report()
    d = r.to_dict()
    expected = {
        "id", "strategy_name", "experiment_id", "generated_at", "version",
        "generator", "executive_summary", "overall_assessment", "strengths",
        "weaknesses", "risk_assessment", "benchmark_assessment",
        "suggested_improvements", "warnings", "confidence_score",
        "supporting_metrics",
    }
    assert set(d.keys()) == expected


def test_to_dict_strategy_name():
    r = _make_report()
    assert r.to_dict()["strategy_name"] == "TestStrategy"


def test_to_dict_version_is_int():
    r = _make_report()
    assert isinstance(r.to_dict()["version"], int)


def test_to_dict_generated_at_is_iso_string():
    r = _make_report()
    generated_at = r.to_dict()["generated_at"]
    assert isinstance(generated_at, str)
    parsed = datetime.fromisoformat(generated_at)
    assert isinstance(parsed, datetime)


def test_to_dict_experiment_id_none():
    r = _make_report()
    assert r.to_dict()["experiment_id"] is None


def test_to_dict_experiment_id_string():
    r = _make_report(experiment_id="exp-abc")
    assert r.to_dict()["experiment_id"] == "exp-abc"


def test_to_dict_strengths_is_list():
    r = _make_report(strengths=["a", "b"])
    assert r.to_dict()["strengths"] == ["a", "b"]


def test_to_dict_strengths_copy_not_reference():
    original = ["a", "b"]
    r = _make_report(strengths=original)
    d = r.to_dict()
    d["strengths"].append("c")
    assert r.strengths == ["a", "b"]  # original not mutated


def test_to_dict_supporting_metrics_copy():
    metrics = {"score": 80.0}
    r = _make_report(supporting_metrics=metrics)
    d = r.to_dict()
    d["supporting_metrics"]["extra"] = "x"
    assert "extra" not in r.supporting_metrics


# ---------------------------------------------------------------------------
# from_dict round-trip
# ---------------------------------------------------------------------------


def test_from_dict_round_trip_strategy_name():
    r = _make_report()
    assert AnalysisReport.from_dict(r.to_dict()).strategy_name == r.strategy_name


def test_from_dict_round_trip_executive_summary():
    r = _make_report()
    assert AnalysisReport.from_dict(r.to_dict()).executive_summary == r.executive_summary


def test_from_dict_round_trip_overall_assessment():
    r = _make_report(overall_assessment="weak")
    assert AnalysisReport.from_dict(r.to_dict()).overall_assessment == "weak"


def test_from_dict_round_trip_strengths():
    r = _make_report(strengths=["s1", "s2"])
    assert AnalysisReport.from_dict(r.to_dict()).strengths == ["s1", "s2"]


def test_from_dict_round_trip_weaknesses():
    r = _make_report(weaknesses=["w1"])
    assert AnalysisReport.from_dict(r.to_dict()).weaknesses == ["w1"]


def test_from_dict_round_trip_suggested_improvements():
    r = _make_report(suggested_improvements=["Do X"])
    assert AnalysisReport.from_dict(r.to_dict()).suggested_improvements == ["Do X"]


def test_from_dict_round_trip_warnings():
    r = _make_report(warnings=["Low trade count"])
    assert AnalysisReport.from_dict(r.to_dict()).warnings == ["Low trade count"]


def test_from_dict_round_trip_confidence_score():
    r = _make_report(confidence_score=0.4)
    assert AnalysisReport.from_dict(r.to_dict()).confidence_score == 0.4


def test_from_dict_round_trip_experiment_id_none():
    r = _make_report()
    assert AnalysisReport.from_dict(r.to_dict()).experiment_id is None


def test_from_dict_round_trip_experiment_id_value():
    r = _make_report(experiment_id="exp-xyz")
    assert AnalysisReport.from_dict(r.to_dict()).experiment_id == "exp-xyz"


def test_from_dict_round_trip_version():
    r = _make_report()
    assert AnalysisReport.from_dict(r.to_dict()).version == VERSION


def test_from_dict_round_trip_generator():
    r = _make_report()
    assert AnalysisReport.from_dict(r.to_dict()).generator == GENERATOR


def test_from_dict_round_trip_id():
    r = _make_report()
    assert AnalysisReport.from_dict(r.to_dict()).id == r.id


def test_from_dict_round_trip_supporting_metrics():
    r = _make_report(supporting_metrics={"score": 72.0, "passed": True})
    restored = AnalysisReport.from_dict(r.to_dict())
    assert restored.supporting_metrics["score"] == 72.0
    assert restored.supporting_metrics["passed"] is True


def test_from_dict_missing_experiment_id_defaults_none():
    r = _make_report()
    d = r.to_dict()
    del d["experiment_id"]
    restored = AnalysisReport.from_dict(d)
    assert restored.experiment_id is None


def test_from_dict_missing_version_defaults_to_current():
    r = _make_report()
    d = r.to_dict()
    del d["version"]
    restored = AnalysisReport.from_dict(d)
    assert restored.version == VERSION


def test_from_dict_missing_generator_defaults_to_current():
    r = _make_report()
    d = r.to_dict()
    del d["generator"]
    restored = AnalysisReport.from_dict(d)
    assert restored.generator == GENERATOR
