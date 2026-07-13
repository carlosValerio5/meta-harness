"""Harness: a versioned description of the agent's scaffolding."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class Harness:
    """One version of the agent's scaffolding.

    The ``spec`` dict is deliberately open-ended: it can hold a system prompt,
    tool definitions, loop parameters, code snippets — whatever the objective
    knows how to evaluate. The surrounding fields give it identity and lineage
    so the archive can reconstruct the improvement tree.
    """

    spec: dict[str, Any]
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    iteration: int = 0
    parent_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Harness":
        return cls(
            spec=data["spec"],
            id=data["id"],
            iteration=data.get("iteration", 0),
            parent_id=data.get("parent_id"),
            metadata=data.get("metadata", {}),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "Harness":
        return cls.from_dict(json.loads(text))

    def child(self, spec: dict[str, Any], **metadata: Any) -> "Harness":
        """Create a successor harness that records this one as its parent."""
        return Harness(
            spec=spec,
            iteration=self.iteration + 1,
            parent_id=self.id,
            metadata=metadata,
        )
