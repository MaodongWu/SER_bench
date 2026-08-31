"""Terminal reward composition for online visual rollouts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping


@dataclass(frozen=True)
class RewardComponents:
    answer: float
    evidence: float
    format: float = 0.0
    invalid_bbox: float = 0.0
    tool_cost: float = 0.0
    length_cost: float = 0.0
    # No trustworthy standalone provider currently emits these two positive
    # terms: grounding needs a reference region/IoU signal and crop_utility
    # needs a counterfactual answer comparison.  They stay disabled until
    # such providers are explicitly registered, rather than rewarding a
    # heuristic proxy by accident.
    grounding: float = 0.0
    crop_utility: float = 0.0
    unnecessary_crop: float = 0.0
    bad_bbox: float = 0.0
    missing_context: float = 0.0


@dataclass(frozen=True)
class RewardWeights:
    """Explicit, conservative SER reward shaping coefficients."""

    answer: float = 1.0
    evidence: float = 0.5
    format: float = 0.1
    grounding: float = 0.0
    crop_utility: float = 0.0
    unnecessary_crop: float = 1.0
    bad_bbox: float = 1.0
    missing_context: float = 1.0
    # These three fields are penalties emitted by the environment/trajectory
    # validator. They were historically implicit coefficients of one. Keep
    # them at the end to preserve positional compatibility with old callers.
    invalid_bbox: float = 1.0
    tool_cost: float = 1.0
    length_cost: float = 1.0

    def __post_init__(self) -> None:
        if any(float(value) < 0 for value in self.__dict__.values()):
            raise ValueError("reward component weights must be non-negative")


def merge_reward_components(
    values: Iterable[RewardComponents],
    weights: Iterable[float] | None = None,
) -> RewardComponents:
    """Combine independent reward providers without changing their schema.

    This is deliberately deterministic and CPU-testable.  It enables adding
    an answer judge, evidence verifier, or behavior verifier independently;
    each provider contributes a weighted component vector rather than
    replacing the terminal reward contract.
    """
    items = list(values)
    if not items:
        raise ValueError("at least one reward component vector is required")
    ws = list(weights) if weights is not None else [1.0] * len(items)
    if len(ws) != len(items) or any(float(w) < 0 for w in ws):
        raise ValueError("weights must match values and be non-negative")
    total = sum(float(w) for w in ws)
    if total <= 0:
        raise ValueError("reward weights must have positive sum")
    fields = RewardComponents.__dataclass_fields__
    return RewardComponents(**{
        name: sum(float(w) * float(getattr(item, name)) for item, w in zip(items, ws)) / total
        for name in fields
    })


def structured_reward(
    *,
    answer: float,
    evidence: float,
    format: float = 0.0,
    invalid_bbox: float = 0.0,
    tool_cost: float = 0.0,
    length_cost: float = 0.0,
    grounding: float = 0.0,
    crop_utility: float = 0.0,
    unnecessary_crop: float = 0.0,
    bad_bbox: float = 0.0,
    missing_context: float = 0.0,
    weights: RewardWeights = RewardWeights(),
) -> float:
    """Compose bounded judge/behavior scores without rewarding crop itself.

    Positive utility is supplied by an external evaluator; unnecessary crop,
    bad bbox and missing context are penalties (normally non-positive).
    """
    components = RewardComponents(answer, evidence, format, invalid_bbox, tool_cost, length_cost, grounding, crop_utility, unnecessary_crop, bad_bbox, missing_context)
    return compose_terminal_reward(
        components,
        answer_weight=weights.answer,
        evidence_weight=weights.evidence,
        format_weight=weights.format,
        invalid_bbox_weight=weights.invalid_bbox,
        tool_cost_weight=weights.tool_cost,
        length_cost_weight=weights.length_cost,
        grounding_weight=weights.grounding,
        crop_utility_weight=weights.crop_utility,
        unnecessary_crop_weight=weights.unnecessary_crop,
        bad_bbox_weight=weights.bad_bbox,
        missing_context_weight=weights.missing_context,
    )


def compose_terminal_reward(
    components: RewardComponents,
    *, answer_weight: float = 1.0,
    evidence_weight: float = 0.5,
    format_weight: float = 0.1,
    invalid_bbox_weight: float = 1.0,
    tool_cost_weight: float = 1.0,
    length_cost_weight: float = 1.0,
    grounding_weight: float = 0.0,
    crop_utility_weight: float = 0.0,
    unnecessary_crop_weight: float = 1.0,
    bad_bbox_weight: float = 1.0,
    missing_context_weight: float = 1.0,
) -> float:
    """Compose a bounded, auditable scalar reward.

    External judge calls belong in a separate reward provider. This function
    only combines already adjudicated components and therefore stays usable in
    deterministic unit tests.
    """

    reward = (
        answer_weight * components.answer
        + evidence_weight * components.evidence
        + grounding_weight * components.grounding
        + crop_utility_weight * components.crop_utility
        + format_weight * components.format
        + invalid_bbox_weight * components.invalid_bbox
        + tool_cost_weight * components.tool_cost
        + length_cost_weight * components.length_cost
        + unnecessary_crop_weight * components.unnecessary_crop
        + bad_bbox_weight * components.bad_bbox
        + missing_context_weight * components.missing_context
    )
    return float(reward)
