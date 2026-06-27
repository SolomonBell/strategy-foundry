"""Local JSON-backed storage for Experiment records.

Each experiment is persisted as:
    <base_dir>/<experiment_id>/metadata.json

The store is intentionally append-friendly: saving an experiment that
already exists overwrites it, which supports in-place status updates as
the pipeline progresses (e.g., running → completed).
"""

import json
from pathlib import Path

from src.core.models import Experiment

_METADATA_FILENAME = "metadata.json"


class ExperimentStore:
    """Persists Experiment records to disk as JSON.

    Args:
        base_dir: Root directory for experiment storage. Created on first
                  save if it does not exist. Defaults to "experiments".
    """

    def __init__(self, base_dir: str | Path = "experiments") -> None:
        self.base_dir = Path(base_dir)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def save_experiment(self, experiment: Experiment) -> Path:
        """Serialize an Experiment to <base_dir>/<id>/metadata.json.

        Args:
            experiment: The Experiment to persist. Not mutated.

        Returns:
            Path to the written metadata.json file.

        Raises:
            ValueError: If experiment.id is empty.
        """
        self._validate_id(experiment.id)

        exp_dir = self._experiment_dir(experiment.id)
        exp_dir.mkdir(parents=True, exist_ok=True)

        metadata_path = exp_dir / _METADATA_FILENAME
        metadata_path.write_text(
            json.dumps(experiment.to_dict(), indent=2),
            encoding="utf-8",
        )
        return metadata_path

    def load_experiment(self, experiment_id: str) -> dict:
        """Load and return the metadata dict for an experiment.

        Args:
            experiment_id: The UUID string of the experiment.

        Returns:
            The deserialized metadata.json as a plain dict.

        Raises:
            ValueError: If experiment_id is empty.
            FileNotFoundError: If no experiment with that id exists on disk.
        """
        self._validate_id(experiment_id)

        metadata_path = self._experiment_dir(experiment_id) / _METADATA_FILENAME
        if not metadata_path.exists():
            raise FileNotFoundError(
                f"Experiment '{experiment_id}' not found. "
                f"Expected metadata at: {metadata_path}"
            )

        return json.loads(metadata_path.read_text(encoding="utf-8"))

    def list_experiments(self) -> list[str]:
        """Return sorted IDs of all experiments that have a metadata.json.

        Returns an empty list if the base directory does not yet exist.
        """
        if not self.base_dir.exists():
            return []

        return sorted(
            entry.name
            for entry in self.base_dir.iterdir()
            if entry.is_dir() and (entry / _METADATA_FILENAME).exists()
        )

    def experiment_exists(self, experiment_id: str) -> bool:
        """Return True if a metadata.json exists for the given id.

        Raises:
            ValueError: If experiment_id is empty.
        """
        self._validate_id(experiment_id)
        return (self._experiment_dir(experiment_id) / _METADATA_FILENAME).exists()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _experiment_dir(self, experiment_id: str) -> Path:
        return self.base_dir / experiment_id

    @staticmethod
    def _validate_id(experiment_id: str) -> None:
        if not experiment_id.strip():
            raise ValueError("experiment_id cannot be empty or whitespace")
