"""Code generator layer for Strategy Foundry."""

from .base import BaseGenerator, GeneratedCode
from .lean import LeanProjectGenerator
from .python_template import PythonTemplateGenerator

_REGISTRY: dict[str, type[BaseGenerator]] = {
    "lean": LeanProjectGenerator,
    "python_template": PythonTemplateGenerator,
}


def get_generator(target: str) -> BaseGenerator:
    """Return a generator instance for the given target name.

    Raises:
        ValueError: If ``target`` is not a registered generator.
    """
    if target not in _REGISTRY:
        available = sorted(_REGISTRY)
        raise ValueError(
            f"Unknown generator target '{target}'. "
            f"Available targets: {available}"
        )
    return _REGISTRY[target]()


def available_targets() -> list[str]:
    """Return a sorted list of all registered generator target names."""
    return sorted(_REGISTRY)


__all__ = [
    "BaseGenerator",
    "GeneratedCode",
    "LeanProjectGenerator",
    "PythonTemplateGenerator",
    "available_targets",
    "get_generator",
]
