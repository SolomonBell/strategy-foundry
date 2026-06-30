"""Serialization and deserialization of StrategySpec objects.

StrategySpec.to_dict() produces a JSON-serializable dict via the shared
_to_serializable helper in src.core.models.  This module adds file-level
save/load so specs can be exchanged as standalone JSON files independent
of an experiment run.

Round-trip guarantee: save_strategy_spec(spec, path) followed by
load_strategy_spec(path) produces a new StrategySpec whose to_dict()
output equals the original's to_dict() output.
"""

import json
from pathlib import Path

from src.core.models import StrategySpec


def save_strategy_spec(spec: StrategySpec, path: str | Path) -> Path:
    """Write a StrategySpec to a JSON file.

    Creates parent directories if they do not exist.

    Args:
        spec: The StrategySpec to persist.
        path: Destination file path (typically *.json).

    Returns:
        The resolved Path where the file was written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spec.to_dict(), indent=2))
    return path.resolve()


def load_strategy_spec(path: str | Path) -> StrategySpec:
    """Load a StrategySpec from a JSON file.

    Args:
        path: Path to a JSON file previously produced by save_strategy_spec
              or manually authored to match the StrategySpec schema.

    Returns:
        A fully constructed, validated StrategySpec.

    Raises:
        FileNotFoundError: If the file does not exist.
        KeyError: If a required field is missing from the JSON.
        ValueError: If field values fail StrategySpec.__post_init__ validation.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Spec file not found: {path}")
    data = json.loads(path.read_text())
    return _dict_to_strategy_spec(data)


def _dict_to_strategy_spec(data: dict) -> StrategySpec:
    """Reconstruct a typed StrategySpec from its serialized dict.

    Delegates to StrategySpec.from_dict() — kept for backward compatibility
    with existing callers (strategy_candidate_validator, load_strategy_spec).
    """
    return StrategySpec.from_dict(data)
