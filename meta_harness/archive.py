"""HarnessArchive: file-system store of harnesses and their evaluations.

Every iteration's harness and evaluation is persisted as one JSON file under
``<root>/harnesses/``, so the archive survives restarts and can be inspected
with ordinary shell tools. The archive computes the Pareto front over the
evaluation metric vectors, which is how the loop and the proposer pick parents.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from meta_harness.harness import Harness
from meta_harness.objective import Evaluation, dominates


@dataclass
class ArchiveEntry:
    harness: Harness
    evaluation: Evaluation

    def to_dict(self) -> dict[str, Any]:
        return {
            "harness": self.harness.to_dict(),
            "evaluation": {
                "score": self.evaluation.score,
                "metrics": self.evaluation.metrics,
                "detail": self.evaluation.detail,
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ArchiveEntry":
        ev = data["evaluation"]
        return cls(
            harness=Harness.from_dict(data["harness"]),
            evaluation=Evaluation(
                score=ev["score"],
                metrics=ev.get("metrics", {}),
                detail=ev.get("detail", {}),
            ),
        )


class HarnessArchive:
    def __init__(self, root: Path | str):
        self.root = Path(root)
        self._dir = self.root / "harnesses"
        self._dir.mkdir(parents=True, exist_ok=True)

    def _path(self, harness_id: str) -> Path:
        return self._dir / f"{harness_id}.json"

    def add(self, harness: Harness, evaluation: Evaluation) -> ArchiveEntry:
        entry = ArchiveEntry(harness, evaluation)
        self._path(harness.id).write_text(
            json.dumps(entry.to_dict(), indent=2, sort_keys=True)
        )
        return entry

    def get(self, harness_id: str) -> ArchiveEntry:
        return ArchiveEntry.from_dict(json.loads(self._path(harness_id).read_text()))

    def __contains__(self, harness_id: str) -> bool:
        return self._path(harness_id).exists()

    def __len__(self) -> int:
        return sum(1 for _ in self._dir.glob("*.json"))

    def entries(self) -> Iterator[ArchiveEntry]:
        for path in sorted(self._dir.glob("*.json")):
            yield ArchiveEntry.from_dict(json.loads(path.read_text()))

    def best(self) -> ArchiveEntry | None:
        """The argmax entry by scalar score."""
        return max(self.entries(), key=lambda e: e.evaluation.score, default=None)

    def pareto_front(self) -> list[ArchiveEntry]:
        """Non-dominated entries over the evaluation metric vectors."""
        all_entries = list(self.entries())
        front = []
        for entry in all_entries:
            vec = entry.evaluation.vector()
            if not any(
                dominates(other.evaluation.vector(), vec)
                for other in all_entries
                if other.harness.id != entry.harness.id
            ):
                front.append(entry)
        return front

    def summary(self, limit: int | None = None) -> str:
        """Compact human/LLM-readable summary of the archive, best-first."""
        entries = sorted(self.entries(), key=lambda e: e.evaluation.score, reverse=True)
        if limit is not None:
            entries = entries[:limit]
        front_ids = {e.harness.id for e in self.pareto_front()}
        lines = []
        for e in entries:
            tag = " [pareto]" if e.harness.id in front_ids else ""
            metrics = ", ".join(f"{k}={v:.4g}" for k, v in sorted(e.evaluation.vector().items()))
            lines.append(
                f"- id={e.harness.id} iter={e.harness.iteration} "
                f"parent={e.harness.parent_id or '-'} {metrics}{tag}"
            )
        return "\n".join(lines) if lines else "(archive is empty)"
