"""Objectives: how a harness is scored.

The loop implements  argmax_{(harness, trace)} objective(harness)  where the
objective returns a scalar ``score`` plus any number of named metrics. The
metrics vector (not just the scalar) is what the archive uses to compute the
Pareto front, so an objective can expose e.g. ``score`` and ``cost`` and let
the front keep cheap-but-decent harnesses alongside expensive-but-strong ones.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, runtime_checkable

from meta_harness.harness import Harness


@dataclass
class Evaluation:
    """Result of evaluating one harness.

    ``score`` is the scalar being argmax'd. ``metrics`` maps metric name to a
    float; higher is always better (invert costs before reporting them, e.g.
    report ``-tokens_used``). ``score`` is automatically included in the
    metrics vector under the key ``"score"``.
    """

    score: float
    metrics: dict[str, float] = field(default_factory=dict)
    detail: dict[str, Any] = field(default_factory=dict)

    def vector(self) -> dict[str, float]:
        vec = dict(self.metrics)
        vec.setdefault("score", self.score)
        return vec


@runtime_checkable
class Objective(Protocol):
    """Anything that can score a harness."""

    def evaluate(self, harness: Harness) -> Evaluation: ...

    def describe(self) -> str:
        """Natural-language description shown to the proposer agent."""
        ...


class FunctionObjective:
    """Wrap a plain function ``harness -> Evaluation`` as an Objective."""

    def __init__(self, fn: Callable[[Harness], Evaluation], description: str):
        self._fn = fn
        self._description = description

    def evaluate(self, harness: Harness) -> Evaluation:
        return self._fn(harness)

    def describe(self) -> str:
        return self._description


def dominates(a: dict[str, float], b: dict[str, float]) -> bool:
    """True if metric vector ``a`` Pareto-dominates ``b``.

    Compared over the union of keys; a missing metric counts as -inf so a
    harness evaluated on more dimensions is never penalized for reporting them.
    All metrics are maximized.
    """
    keys = set(a) | set(b)
    neg_inf = float("-inf")
    at_least_as_good = all(a.get(k, neg_inf) >= b.get(k, neg_inf) for k in keys)
    strictly_better = any(a.get(k, neg_inf) > b.get(k, neg_inf) for k in keys)
    return at_least_as_good and strictly_better
