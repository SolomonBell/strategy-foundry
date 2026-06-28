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
from datetime import date, datetime
from pathlib import Path

from src.core.enums import DataFrequency
from src.core.models import SignalDefinition, StrategySpec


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

    Handles date/datetime parsing and SignalDefinition reconstruction.
    Preserves stored id, created_at, and version so round-trips are stable.
    """
    signals = [
        SignalDefinition(
            name=s["name"],
            description=s["description"],
            lookback=s["lookback"],
        )
        for s in data.get("signals", [])
    ]

    return StrategySpec(
        # Required positional fields
        hypothesis_id=data["hypothesis_id"],
        name=data["name"],
        description=data["description"],
        universe=data["universe"],
        in_sample_start=date.fromisoformat(data["in_sample_start"]),
        in_sample_end=date.fromisoformat(data["in_sample_end"]),
        out_of_sample_start=date.fromisoformat(data["out_of_sample_start"]),
        out_of_sample_end=date.fromisoformat(data["out_of_sample_end"]),
        entry_rules=data["entry_rules"],
        exit_rules=data["exit_rules"],
        position_sizing=data["position_sizing"],
        max_position_pct=data["max_position_pct"],
        # Stored auto-generated fields — override defaults to preserve identity
        id=data["id"],
        created_at=datetime.fromisoformat(data["created_at"]),
        version=data.get("version", 1),
        # Optional config fields
        data_frequency=DataFrequency(data.get("data_frequency", "daily")),
        benchmark=data.get("benchmark", "SPY"),
        signals=signals,
        stop_loss_pct=data.get("stop_loss_pct"),
        max_drawdown_cutoff=data.get("max_drawdown_cutoff"),
        rebalance_frequency=data.get("rebalance_frequency", "monthly"),
        notes=data.get("notes"),
    )
