"""MetaHarnessLoop: the iteration loop.

Each iteration: pick a parent from the Pareto front → the proposer suggests a
new harness with its rationale → the objective evaluates it → archive the
(harness, evaluation) pair and append the rationale trace. The loop stops on
the iteration budget, on reaching a target score, or on stagnation (no
improvement of the best score for ``patience`` consecutive iterations).

The result is the argmax over everything tried:
    best = argmax_{(harness, trace)} objective(harness)
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable

from meta_harness.archive import ArchiveEntry, HarnessArchive
from meta_harness.harness import Harness
from meta_harness.memory import TraceMemory, TraceRecord
from meta_harness.objective import Objective
from meta_harness.proposer import ProposerAgent


@dataclass
class LoopResult:
    best: ArchiveEntry
    pareto_front: list[ArchiveEntry]
    iterations_run: int
    stopped_because: str
    history: list[ArchiveEntry] = field(default_factory=list)


class MetaHarnessLoop:
    def __init__(
        self,
        proposer: ProposerAgent,
        objective: Objective,
        archive: HarnessArchive,
        memory: TraceMemory,
        max_iterations: int = 10,
        target_score: float | None = None,
        patience: int | None = None,
        parent_selector: Callable[[list[ArchiveEntry]], ArchiveEntry] | None = None,
        seed: int | None = None,
    ):
        self.proposer = proposer
        self.objective = objective
        self.archive = archive
        self.memory = memory
        self.max_iterations = max_iterations
        self.target_score = target_score
        self.patience = patience
        self._rng = random.Random(seed)
        self._parent_selector = parent_selector or self._default_parent_selector

    def _default_parent_selector(self, front: list[ArchiveEntry]) -> ArchiveEntry:
        """Pick a parent from the Pareto front, uniformly at random.

        Sampling the whole front (rather than always taking the argmax) keeps
        exploration alive: a harness that trades score for e.g. lower cost is
        still a legitimate starting point for the next mutation.
        """
        return self._rng.choice(front)

    def run(self, initial_harness: Harness | None = None) -> LoopResult:
        history: list[ArchiveEntry] = []

        if initial_harness is not None and initial_harness.id not in self.archive:
            evaluation = self.objective.evaluate(initial_harness)
            entry = self.archive.add(initial_harness, evaluation)
            history.append(entry)
            self.memory.append(
                TraceRecord(
                    iteration=initial_harness.iteration,
                    harness_id=initial_harness.id,
                    parent_id=initial_harness.parent_id,
                    rationale="(seed harness provided by the user)",
                    score=evaluation.score,
                    metrics=evaluation.vector(),
                )
            )

        best = self.archive.best()
        best_score = best.evaluation.score if best else float("-inf")
        stale = 0
        stopped_because = "max_iterations"
        iterations_run = 0

        if self.target_score is not None and best_score >= self.target_score:
            return LoopResult(
                best=best,
                pareto_front=self.archive.pareto_front(),
                iterations_run=0,
                stopped_because="target_score",
                history=history,
            )

        for _ in range(self.max_iterations):
            iterations_run += 1

            front = self.archive.pareto_front()
            parent = self._parent_selector(front).harness if front else None

            proposal = self.proposer.propose(
                objective_description=self.objective.describe(),
                archive=self.archive,
                memory=self.memory,
                parent=parent,
            )
            harness = (
                parent.child(proposal.spec)
                if parent is not None
                else Harness(spec=proposal.spec)
            )

            evaluation = self.objective.evaluate(harness)
            entry = self.archive.add(harness, evaluation)
            history.append(entry)
            self.memory.append(
                TraceRecord(
                    iteration=harness.iteration,
                    harness_id=harness.id,
                    parent_id=harness.parent_id,
                    rationale=proposal.rationale,
                    score=evaluation.score,
                    metrics=evaluation.vector(),
                )
            )

            if evaluation.score > best_score:
                best_score = evaluation.score
                stale = 0
            else:
                stale += 1

            if self.target_score is not None and best_score >= self.target_score:
                stopped_because = "target_score"
                break
            if self.patience is not None and stale >= self.patience:
                stopped_because = "stagnation"
                break

        best = self.archive.best()
        assert best is not None, "loop ran but archive is empty"
        return LoopResult(
            best=best,
            pareto_front=self.archive.pareto_front(),
            iterations_run=iterations_run,
            stopped_because=stopped_because,
            history=history,
        )
