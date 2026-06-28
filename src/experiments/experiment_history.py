"""Experiment history and strategy lineage tracking.

Phase 6C: deterministic, in-memory lineage graph. No LLMs, no backtests,
no mutation logic.

Tracks how strategies evolve across experiment runs:

    StrategySpec (root)
        ↓  ExperimentRunner.run()
    ExperimentNode (records score / pass / warnings)
        ↓  ImprovementCycleOrchestrator
    ExperimentEdge (links parent → child strategy)
        ↓
    StrategySpec (mutated child)

The history is an ordered collection of nodes and edges that can reconstruct
the full ancestry of any strategy in the lineage.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass
class ExperimentNode:
    """Records the outcome of a single experiment for one strategy version.

    Attributes:
        strategy_id:           UUID of the StrategySpec that was tested.
        strategy_version:      Version number of that spec.
        strategy_name:         Human-readable name of the spec.
        experiment_id:         Unique identifier for this node.
        score:                 ScoringEngine score (0–100), or None if unavailable.
        passed:                Whether the strategy passed scoring thresholds.
        applied_changes_count: Number of ImprovementPlan changes that were applied.
        skipped_changes_count: Number of ImprovementPlan changes that were skipped.
        warnings:              Warnings collected across the experiment pipeline.
        created_at:            UTC timestamp when this node was recorded.
    """

    strategy_id: str
    strategy_version: int
    strategy_name: str
    score: float | None
    passed: bool
    applied_changes_count: int
    skipped_changes_count: int
    warnings: list[str]
    experiment_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "strategy_id": self.strategy_id,
            "strategy_version": self.strategy_version,
            "strategy_name": self.strategy_name,
            "score": self.score,
            "passed": self.passed,
            "applied_changes_count": self.applied_changes_count,
            "skipped_changes_count": self.skipped_changes_count,
            "warnings": list(self.warnings),
            "created_at": self.created_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExperimentNode:
        return cls(
            experiment_id=data["experiment_id"],
            strategy_id=data["strategy_id"],
            strategy_version=int(data["strategy_version"]),
            strategy_name=data["strategy_name"],
            score=float(data["score"]) if data.get("score") is not None else None,
            passed=bool(data["passed"]),
            applied_changes_count=int(data["applied_changes_count"]),
            skipped_changes_count=int(data["skipped_changes_count"]),
            warnings=list(data.get("warnings", [])),
            created_at=datetime.fromisoformat(data["created_at"]),
        )


@dataclass
class ExperimentEdge:
    """Records the directed link from a parent strategy to a mutated child.

    Attributes:
        parent_strategy_id: UUID of the source StrategySpec.
        child_strategy_id:  UUID of the mutated StrategySpec produced by the run.
        experiment_id:      The experiment node that produced this edge.
        edge_id:            Unique identifier for this edge.
        created_at:         UTC timestamp when this edge was recorded.
    """

    parent_strategy_id: str
    child_strategy_id: str
    experiment_id: str
    edge_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "parent_strategy_id": self.parent_strategy_id,
            "child_strategy_id": self.child_strategy_id,
            "experiment_id": self.experiment_id,
            "created_at": self.created_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExperimentEdge:
        return cls(
            edge_id=data["edge_id"],
            parent_strategy_id=data["parent_strategy_id"],
            child_strategy_id=data["child_strategy_id"],
            experiment_id=data["experiment_id"],
            created_at=datetime.fromisoformat(data["created_at"]),
        )


class ExperimentHistory:
    """In-memory lineage graph of strategy experiments.

    Tracks how strategies evolve across runs. Each call to
    ``add_experiment_result`` records an ExperimentNode (for the run outcome)
    and an ExperimentEdge (linking the source strategy to its mutated child).

    Nodes and edges are stored in insertion order. All queries return results
    in deterministic order (insertion order for sequences, or sorted by
    ``created_at`` where applicable).

    Usage::

        history = ExperimentHistory()
        history.add_root(spec)
        history.add_experiment_result(run_result)

        lineage = history.lineage(mutated_spec.id)
        latest  = history.latest_strategy()
    """

    def __init__(self) -> None:
        self._nodes: list[ExperimentNode] = []
        self._edges: list[ExperimentEdge] = []
        self._root_strategy_ids: list[str] = []
        # strategy_id → ExperimentNode index (last node recorded for that id)
        self._node_by_strategy: dict[str, int] = {}
        # child_strategy_id → parent_strategy_id
        self._parent_of: dict[str, str] = {}
        # parent_strategy_id → list[child_strategy_id]
        self._children_of: dict[str, list[str]] = {}

    # ------------------------------------------------------------------
    # Mutation helpers
    # ------------------------------------------------------------------

    def add_root(self, spec: Any) -> ExperimentNode:
        """Record an unrun root StrategySpec with a placeholder node.

        Args:
            spec: A StrategySpec to register as the root of a lineage.

        Returns:
            The ExperimentNode created for this root.

        Raises:
            ValueError: If *spec.id* is already registered.
        """
        if spec.id in self._node_by_strategy:
            raise ValueError(f"Strategy '{spec.id}' is already registered.")
        node = ExperimentNode(
            strategy_id=spec.id,
            strategy_version=spec.version,
            strategy_name=spec.name,
            score=None,
            passed=False,
            applied_changes_count=0,
            skipped_changes_count=0,
            warnings=[],
        )
        self._append_node(node)
        self._root_strategy_ids.append(spec.id)
        return node

    def add_experiment_result(self, run_result: Any) -> tuple[ExperimentNode, ExperimentEdge]:
        """Record an ExperimentRunResult and link parent to child strategy.

        Extracts all relevant fields from the run result without duplicating
        scoring, planning, or mutation logic.

        Args:
            run_result: An ExperimentRunResult produced by ExperimentRunner.run().

        Returns:
            A (ExperimentNode, ExperimentEdge) tuple for the recorded outcome.

        Raises:
            ValueError: If the parent strategy is not already registered.
            ValueError: If the child strategy id is already registered.
        """
        parent_id = run_result.spec.id
        child_id = run_result.mutated_spec.id
        cycle = run_result.improvement_cycle_result

        if parent_id not in self._node_by_strategy:
            raise ValueError(
                f"Parent strategy '{parent_id}' is not registered. "
                "Call add_root() before add_experiment_result()."
            )
        if child_id in self._node_by_strategy:
            raise ValueError(f"Child strategy '{child_id}' is already registered.")

        sr = cycle.scoring_result
        mr = cycle.mutation_result

        node = ExperimentNode(
            strategy_id=child_id,
            strategy_version=run_result.mutated_spec.version,
            strategy_name=run_result.mutated_spec.name,
            score=sr.score,
            passed=sr.passed,
            applied_changes_count=len(mr.applied_changes),
            skipped_changes_count=len(mr.skipped_changes),
            warnings=list(run_result.warnings),
        )
        self._append_node(node)

        edge = ExperimentEdge(
            parent_strategy_id=parent_id,
            child_strategy_id=child_id,
            experiment_id=node.experiment_id,
        )
        self._edges.append(edge)
        self._parent_of[child_id] = parent_id
        self._children_of.setdefault(parent_id, []).append(child_id)

        return node, edge

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def lineage(self, strategy_id: str) -> list[ExperimentNode]:
        """Return the chain of nodes from the root ancestor down to *strategy_id*.

        Args:
            strategy_id: UUID of the strategy whose ancestry to retrieve.

        Returns:
            Ordered list of ExperimentNodes: [root, ..., strategy_id].

        Raises:
            KeyError: If *strategy_id* is not registered.
        """
        if strategy_id not in self._node_by_strategy:
            raise KeyError(f"Strategy '{strategy_id}' is not registered.")

        chain: list[str] = []
        current = strategy_id
        while current is not None:
            chain.append(current)
            current = self._parent_of.get(current)
        chain.reverse()

        return [self._nodes[self._node_by_strategy[sid]] for sid in chain]

    def latest_strategy(self) -> ExperimentNode | None:
        """Return the most recently added ExperimentNode, or None if empty."""
        return self._nodes[-1] if self._nodes else None

    def node_for(self, strategy_id: str) -> ExperimentNode:
        """Return the ExperimentNode for *strategy_id*.

        Raises:
            KeyError: If *strategy_id* is not registered.
        """
        if strategy_id not in self._node_by_strategy:
            raise KeyError(f"Strategy '{strategy_id}' is not registered.")
        return self._nodes[self._node_by_strategy[strategy_id]]

    def is_registered(self, strategy_id: str) -> bool:
        """Return True if *strategy_id* has been added to this history."""
        return strategy_id in self._node_by_strategy

    def nodes(self) -> list[ExperimentNode]:
        """Return all nodes in insertion order."""
        return list(self._nodes)

    def edges(self) -> list[ExperimentEdge]:
        """Return all edges in insertion order."""
        return list(self._edges)

    def children_of(self, strategy_id: str) -> list[ExperimentNode]:
        """Return the immediate child nodes of *strategy_id*.

        Raises:
            KeyError: If *strategy_id* is not registered.
        """
        if strategy_id not in self._node_by_strategy:
            raise KeyError(f"Strategy '{strategy_id}' is not registered.")
        child_ids = self._children_of.get(strategy_id, [])
        return [self._nodes[self._node_by_strategy[cid]] for cid in child_ids]

    def is_root(self, strategy_id: str) -> bool:
        """Return True if *strategy_id* was registered as a root."""
        return strategy_id in self._root_strategy_ids

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": [n.to_dict() for n in self._nodes],
            "edges": [e.to_dict() for e in self._edges],
            "root_strategy_ids": list(self._root_strategy_ids),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExperimentHistory:
        history = cls()
        for node_data in data.get("nodes", []):
            node = ExperimentNode.from_dict(node_data)
            history._append_node(node)
        for edge_data in data.get("edges", []):
            edge = ExperimentEdge.from_dict(edge_data)
            history._edges.append(edge)
            history._parent_of[edge.child_strategy_id] = edge.parent_strategy_id
            history._children_of.setdefault(
                edge.parent_strategy_id, []
            ).append(edge.child_strategy_id)
        history._root_strategy_ids = list(data.get("root_strategy_ids", []))
        return history

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _append_node(self, node: ExperimentNode) -> None:
        self._node_by_strategy[node.strategy_id] = len(self._nodes)
        self._nodes.append(node)
