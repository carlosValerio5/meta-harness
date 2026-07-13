"""TraceMemory: append-only record of the proposer's rationale.

Each iteration appends one JSONL record containing the rationale trace behind
the proposed harness and the outcome of evaluating it. Later iterations read
this memory back, so the proposer learns from what it already tried without
the full transcripts having to fit in context.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Iterator


@dataclass
class TraceRecord:
    iteration: int
    harness_id: str
    parent_id: str | None
    rationale: str
    score: float | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    extra: dict[str, Any] = field(default_factory=dict)


class TraceMemory:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: TraceRecord) -> None:
        with self.path.open("a") as f:
            f.write(json.dumps(asdict(record), sort_keys=True) + "\n")

    def records(self) -> Iterator[TraceRecord]:
        if not self.path.exists():
            return
        with self.path.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    yield TraceRecord(**json.loads(line))

    def summary(self, last_n: int | None = None) -> str:
        """Compact rendering of past rationales for the proposer's context."""
        records = list(self.records())
        if last_n is not None:
            records = records[-last_n:]
        if not records:
            return "(no prior iterations)"
        lines = []
        for r in records:
            score = f"{r.score:.4g}" if r.score is not None else "unscored"
            lines.append(
                f"### iteration {r.iteration} — harness {r.harness_id} "
                f"(parent {r.parent_id or '-'}, score {score})\n{r.rationale}"
            )
        return "\n\n".join(lines)
