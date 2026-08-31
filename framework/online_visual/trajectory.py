"""Serializable semantic trajectory records for online visual SubTB."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

StateKind = Literal[
    "initial",
    "action_committed",
    "tool_observed",
    "evidence_written",
    "terminal",
]
EdgeKind = Literal["policy", "environment"]


@dataclass
class StateRecord:
    kind: StateKind
    index: int
    image_count: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EdgeRecord:
    kind: EdgeKind
    source_index: int
    target_index: int
    token_span: tuple[int, int] | None = None
    action_type: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class VisualTrajectory:
    """One rollout with explicit semantic boundaries.

    The generated token log-probabilities are kept outside this JSON-friendly
    record. The trainer attaches current-policy tensors when recomputing them.
    """

    sample_id: str
    states: list[StateRecord]
    edges: list[EdgeRecord]
    terminal_reward: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.states or self.states[0].kind != "initial":
            raise ValueError("visual trajectory must start at initial")
        if self.states[-1].kind != "terminal":
            raise ValueError("visual trajectory must end at terminal")
        if len(self.edges) != len(self.states) - 1:
            raise ValueError("one edge is required between each pair of states")
        for index, state in enumerate(self.states):
            if state.index != index:
                raise ValueError("state indices must be contiguous")
        for index, edge in enumerate(self.edges):
            if (edge.source_index, edge.target_index) != (index, index + 1):
                raise ValueError("edges must connect consecutive semantic states")
            if edge.kind == "environment" and edge.token_span is not None:
                raise ValueError("environment edges cannot own policy tokens")
            if edge.kind == "policy" and edge.token_span is None:
                raise ValueError("policy edges require a token span")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)
