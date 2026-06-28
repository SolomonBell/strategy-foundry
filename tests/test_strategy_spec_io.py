"""Tests for src/strategies/spec_io.py."""

import json
from datetime import date
from pathlib import Path

import pytest

from src.core.enums import DataFrequency
from src.core.models import SignalDefinition, StrategySpec
from src.strategies.spec_io import load_strategy_spec, save_strategy_spec


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------


EXAMPLE_SPEC_PATH = Path(__file__).parent.parent / "examples" / "specs" / "spy_momentum_demo.json"


def _make_spec() -> StrategySpec:
    return StrategySpec(
        hypothesis_id="hyp-roundtrip",
        name="io-test-strategy-v1",
        description="Strategy spec for IO round-trip testing.",
        universe=["SPY", "QQQ"],
        in_sample_start=date(2015, 1, 5),
        in_sample_end=date(2021, 12, 31),
        out_of_sample_start=date(2022, 1, 3),
        out_of_sample_end=date(2024, 12, 31),
        entry_rules="Buy on golden cross signal.",
        exit_rules="Sell on death cross signal.",
        position_sizing="Equal-weight; max 50% per asset.",
        max_position_pct=0.5,
        benchmark="SPY",
        stop_loss_pct=-0.10,
        data_frequency=DataFrequency.DAILY,
        rebalance_frequency="event-driven",
        signals=[
            SignalDefinition(name="sma_50", description="50-day SMA", lookback=50),
            SignalDefinition(name="sma_200", description="200-day SMA", lookback=200),
        ],
        notes="Test note for round-trip verification.",
    )


# ---------------------------------------------------------------------------
# save_strategy_spec
# ---------------------------------------------------------------------------


def test_save_creates_file(tmp_path):
    spec = _make_spec()
    path = tmp_path / "spec.json"
    save_strategy_spec(spec, path)
    assert path.exists()


def test_save_returns_resolved_path(tmp_path):
    spec = _make_spec()
    path = tmp_path / "spec.json"
    returned = save_strategy_spec(spec, path)
    assert returned == path.resolve()


def test_save_content_is_valid_json(tmp_path):
    spec = _make_spec()
    path = tmp_path / "spec.json"
    save_strategy_spec(spec, path)
    data = json.loads(path.read_text())
    assert isinstance(data, dict)


def test_save_json_contains_name(tmp_path):
    spec = _make_spec()
    path = tmp_path / "spec.json"
    save_strategy_spec(spec, path)
    data = json.loads(path.read_text())
    assert data["name"] == spec.name


def test_save_creates_parent_dirs(tmp_path):
    spec = _make_spec()
    path = tmp_path / "nested" / "dir" / "spec.json"
    save_strategy_spec(spec, path)
    assert path.exists()


def test_save_accepts_string_path(tmp_path):
    spec = _make_spec()
    path = str(tmp_path / "spec.json")
    save_strategy_spec(spec, path)
    assert Path(path).exists()


def test_save_is_pretty_printed(tmp_path):
    spec = _make_spec()
    path = tmp_path / "spec.json"
    save_strategy_spec(spec, path)
    raw = path.read_text()
    assert "\n" in raw  # multi-line = indented


# ---------------------------------------------------------------------------
# load_strategy_spec
# ---------------------------------------------------------------------------


def test_load_returns_strategy_spec(tmp_path):
    spec = _make_spec()
    path = tmp_path / "spec.json"
    save_strategy_spec(spec, path)
    loaded = load_strategy_spec(path)
    assert isinstance(loaded, StrategySpec)


def test_load_nonexistent_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_strategy_spec(tmp_path / "nonexistent.json")


def test_load_accepts_string_path(tmp_path):
    spec = _make_spec()
    path = tmp_path / "spec.json"
    save_strategy_spec(spec, path)
    loaded = load_strategy_spec(str(path))
    assert isinstance(loaded, StrategySpec)


# ---------------------------------------------------------------------------
# Round-trip: save → load preserves all fields
# ---------------------------------------------------------------------------


def test_roundtrip_preserves_id(tmp_path):
    spec = _make_spec()
    path = tmp_path / "spec.json"
    save_strategy_spec(spec, path)
    loaded = load_strategy_spec(path)
    assert loaded.id == spec.id


def test_roundtrip_preserves_name(tmp_path):
    spec = _make_spec()
    path = tmp_path / "spec.json"
    save_strategy_spec(spec, path)
    loaded = load_strategy_spec(path)
    assert loaded.name == spec.name


def test_roundtrip_preserves_hypothesis_id(tmp_path):
    spec = _make_spec()
    path = tmp_path / "spec.json"
    save_strategy_spec(spec, path)
    loaded = load_strategy_spec(path)
    assert loaded.hypothesis_id == spec.hypothesis_id


def test_roundtrip_preserves_universe(tmp_path):
    spec = _make_spec()
    path = tmp_path / "spec.json"
    save_strategy_spec(spec, path)
    loaded = load_strategy_spec(path)
    assert loaded.universe == spec.universe


def test_roundtrip_preserves_dates(tmp_path):
    spec = _make_spec()
    path = tmp_path / "spec.json"
    save_strategy_spec(spec, path)
    loaded = load_strategy_spec(path)
    assert loaded.in_sample_start == spec.in_sample_start
    assert loaded.in_sample_end == spec.in_sample_end
    assert loaded.out_of_sample_start == spec.out_of_sample_start
    assert loaded.out_of_sample_end == spec.out_of_sample_end


def test_roundtrip_preserves_stop_loss(tmp_path):
    spec = _make_spec()
    path = tmp_path / "spec.json"
    save_strategy_spec(spec, path)
    loaded = load_strategy_spec(path)
    assert loaded.stop_loss_pct == spec.stop_loss_pct


def test_roundtrip_preserves_signals_count(tmp_path):
    spec = _make_spec()
    path = tmp_path / "spec.json"
    save_strategy_spec(spec, path)
    loaded = load_strategy_spec(path)
    assert len(loaded.signals) == len(spec.signals)


def test_roundtrip_preserves_signal_fields(tmp_path):
    spec = _make_spec()
    path = tmp_path / "spec.json"
    save_strategy_spec(spec, path)
    loaded = load_strategy_spec(path)
    for orig, loaded_sig in zip(spec.signals, loaded.signals):
        assert loaded_sig.name == orig.name
        assert loaded_sig.description == orig.description
        assert loaded_sig.lookback == orig.lookback


def test_roundtrip_preserves_data_frequency(tmp_path):
    spec = _make_spec()
    path = tmp_path / "spec.json"
    save_strategy_spec(spec, path)
    loaded = load_strategy_spec(path)
    assert loaded.data_frequency == spec.data_frequency


def test_roundtrip_preserves_notes(tmp_path):
    spec = _make_spec()
    path = tmp_path / "spec.json"
    save_strategy_spec(spec, path)
    loaded = load_strategy_spec(path)
    assert loaded.notes == spec.notes


def test_roundtrip_no_stop_loss(tmp_path):
    spec = StrategySpec(
        hypothesis_id="hyp-x",
        name="no-stop-spec",
        description="Spec without stop-loss.",
        universe=["SPY"],
        in_sample_start=date(2015, 1, 5),
        in_sample_end=date(2021, 12, 31),
        out_of_sample_start=date(2022, 1, 3),
        out_of_sample_end=date(2024, 12, 31),
        entry_rules="Buy signal.",
        exit_rules="Sell signal.",
        position_sizing="100% SPY.",
        max_position_pct=1.0,
        stop_loss_pct=None,
    )
    path = tmp_path / "spec.json"
    save_strategy_spec(spec, path)
    loaded = load_strategy_spec(path)
    assert loaded.stop_loss_pct is None


def test_roundtrip_to_dict_is_equal(tmp_path):
    spec = _make_spec()
    path = tmp_path / "spec.json"
    save_strategy_spec(spec, path)
    loaded = load_strategy_spec(path)
    assert loaded.to_dict() == spec.to_dict()


# ---------------------------------------------------------------------------
# Example file
# ---------------------------------------------------------------------------


def test_example_file_exists():
    assert EXAMPLE_SPEC_PATH.exists(), f"Example file not found: {EXAMPLE_SPEC_PATH}"


def test_example_file_loads():
    spec = load_strategy_spec(EXAMPLE_SPEC_PATH)
    assert isinstance(spec, StrategySpec)


def test_example_file_has_correct_id():
    spec = load_strategy_spec(EXAMPLE_SPEC_PATH)
    assert spec.id == "a1b2c3d4-e5f6-7890-abcd-ef1234567890"


def test_example_file_has_two_signals():
    spec = load_strategy_spec(EXAMPLE_SPEC_PATH)
    assert len(spec.signals) == 2


def test_example_file_roundtrip(tmp_path):
    original = load_strategy_spec(EXAMPLE_SPEC_PATH)
    saved = tmp_path / "copy.json"
    save_strategy_spec(original, saved)
    reloaded = load_strategy_spec(saved)
    assert reloaded.to_dict() == original.to_dict()
