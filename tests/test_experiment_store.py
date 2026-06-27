"""Tests for ExperimentStore — local JSON experiment persistence."""

import json
from pathlib import Path

import pytest

from src.core.models import Experiment
from src.database.experiment_store import ExperimentStore


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def store(tmp_path: Path) -> ExperimentStore:
    return ExperimentStore(base_dir=tmp_path / "experiments")


@pytest.fixture
def experiment() -> Experiment:
    return Experiment(
        name="sma-crossover-v1",
        hypothesis_id="hyp-001",
        spec_id="spec-001",
        human_notes="First smoke-test experiment.",
        tags=["phase-1", "sma"],
    )


def _make_experiment(name: str) -> Experiment:
    return Experiment(name=name, hypothesis_id="hyp-x", spec_id="spec-x")


# ---------------------------------------------------------------------------
# save_experiment
# ---------------------------------------------------------------------------


def test_save_creates_experiment_directory(store: ExperimentStore, experiment: Experiment) -> None:
    store.save_experiment(experiment)
    assert (store.base_dir / experiment.id).is_dir()


def test_save_creates_metadata_json(store: ExperimentStore, experiment: Experiment) -> None:
    metadata_path = store.save_experiment(experiment)
    assert metadata_path.name == "metadata.json"
    assert metadata_path.exists()


def test_save_returns_path_to_metadata(store: ExperimentStore, experiment: Experiment) -> None:
    returned = store.save_experiment(experiment)
    expected = store.base_dir / experiment.id / "metadata.json"
    assert returned == expected


def test_save_does_not_mutate_experiment(store: ExperimentStore, experiment: Experiment) -> None:
    original_id = experiment.id
    original_name = experiment.name
    original_tags = list(experiment.tags)
    store.save_experiment(experiment)
    assert experiment.id == original_id
    assert experiment.name == original_name
    assert experiment.tags == original_tags


def test_save_overwrites_existing_experiment(store: ExperimentStore, experiment: Experiment) -> None:
    store.save_experiment(experiment)
    experiment.human_notes = "Updated notes after re-run."
    store.save_experiment(experiment)

    loaded = store.load_experiment(experiment.id)
    assert loaded["human_notes"] == "Updated notes after re-run."


def test_save_creates_base_dir_if_missing(tmp_path: Path, experiment: Experiment) -> None:
    nonexistent_base = tmp_path / "does" / "not" / "exist"
    store = ExperimentStore(base_dir=nonexistent_base)
    store.save_experiment(experiment)
    assert nonexistent_base.exists()


# ---------------------------------------------------------------------------
# load_experiment
# ---------------------------------------------------------------------------


def test_load_returns_dict_matching_to_dict(store: ExperimentStore, experiment: Experiment) -> None:
    store.save_experiment(experiment)
    loaded = store.load_experiment(experiment.id)
    assert loaded == experiment.to_dict()


def test_load_json_is_valid(store: ExperimentStore, experiment: Experiment) -> None:
    store.save_experiment(experiment)
    raw = (store.base_dir / experiment.id / "metadata.json").read_text()
    parsed = json.loads(raw)
    assert parsed["id"] == experiment.id
    assert parsed["name"] == "sma-crossover-v1"


def test_load_metadata_has_expected_keys(store: ExperimentStore, experiment: Experiment) -> None:
    store.save_experiment(experiment)
    loaded = store.load_experiment(experiment.id)
    for key in ("id", "name", "hypothesis_id", "spec_id", "status", "created_at"):
        assert key in loaded, f"Expected key '{key}' missing from loaded metadata"


def test_load_missing_experiment_raises_file_not_found(store: ExperimentStore) -> None:
    with pytest.raises(FileNotFoundError, match="nonexistent-id"):
        store.load_experiment("nonexistent-id")


def test_load_missing_raises_with_path_hint(store: ExperimentStore) -> None:
    """Error message should include the expected file path to aid debugging."""
    with pytest.raises(FileNotFoundError, match="metadata"):
        store.load_experiment("some-missing-id")


# ---------------------------------------------------------------------------
# list_experiments
# ---------------------------------------------------------------------------


def test_list_experiments_returns_saved_ids(store: ExperimentStore) -> None:
    exp1 = _make_experiment("exp-alpha")
    exp2 = _make_experiment("exp-beta")
    store.save_experiment(exp1)
    store.save_experiment(exp2)

    ids = store.list_experiments()
    assert exp1.id in ids
    assert exp2.id in ids


def test_list_experiments_count_matches_saved(store: ExperimentStore) -> None:
    exps = [_make_experiment(f"exp-{i}") for i in range(3)]
    for exp in exps:
        store.save_experiment(exp)

    assert len(store.list_experiments()) == 3


def test_list_experiments_is_sorted(store: ExperimentStore) -> None:
    exps = [_make_experiment(f"exp-{i}") for i in range(5)]
    for exp in exps:
        store.save_experiment(exp)

    ids = store.list_experiments()
    assert ids == sorted(ids)


def test_list_experiments_empty_when_base_dir_missing(tmp_path: Path) -> None:
    store = ExperimentStore(base_dir=tmp_path / "nonexistent")
    assert store.list_experiments() == []


def test_list_experiments_excludes_dirs_without_metadata(store: ExperimentStore) -> None:
    """Directories without metadata.json are not listed."""
    (store.base_dir / "orphan-dir").mkdir(parents=True)
    exp = _make_experiment("real-exp")
    store.save_experiment(exp)

    ids = store.list_experiments()
    assert ids == [exp.id]


# ---------------------------------------------------------------------------
# experiment_exists
# ---------------------------------------------------------------------------


def test_experiment_exists_false_before_save(store: ExperimentStore, experiment: Experiment) -> None:
    assert store.experiment_exists(experiment.id) is False


def test_experiment_exists_true_after_save(store: ExperimentStore, experiment: Experiment) -> None:
    store.save_experiment(experiment)
    assert store.experiment_exists(experiment.id) is True


def test_experiment_exists_false_for_unknown_id(store: ExperimentStore) -> None:
    assert store.experiment_exists("totally-unknown-id") is False


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def test_empty_id_raises_on_save(store: ExperimentStore) -> None:
    exp = Experiment(name="test", hypothesis_id="h", spec_id="s")
    exp.id = ""  # force invalid state
    with pytest.raises(ValueError, match="experiment_id"):
        store.save_experiment(exp)


def test_whitespace_id_raises_on_save(store: ExperimentStore) -> None:
    exp = Experiment(name="test", hypothesis_id="h", spec_id="s")
    exp.id = "   "
    with pytest.raises(ValueError, match="experiment_id"):
        store.save_experiment(exp)


def test_empty_id_raises_on_load(store: ExperimentStore) -> None:
    with pytest.raises(ValueError, match="experiment_id"):
        store.load_experiment("")


def test_whitespace_id_raises_on_load(store: ExperimentStore) -> None:
    with pytest.raises(ValueError, match="experiment_id"):
        store.load_experiment("  ")


def test_empty_id_raises_on_exists(store: ExperimentStore) -> None:
    with pytest.raises(ValueError, match="experiment_id"):
        store.experiment_exists("")
