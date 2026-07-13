"""CodebaseLoop: the self-improvement loop plugged into a real project.

Each harness version is a git commit of the target repository. Per iteration:

1. pick a parent version from the Pareto front,
2. check it out into an isolated worktree on a ``meta-harness/...`` branch,
3. let the CodeProposerAgent edit the checkout (with run_check verification),
4. commit the edits (the new harness version),
5. evaluate the objective against the worktree,
6. archive the (version, evaluation) pair and append the rationale trace.

Branches keep every version's commit reachable, so any harness in the archive
can be checked out, diffed, or merged later. The target repository's own HEAD
is never touched — adopting the winner is a deliberate human step:

    git merge <best harness commit>     # or cherry-pick / branch off it
"""

from __future__ import annotations

import uuid
from pathlib import Path

from meta_harness.archive import ArchiveEntry, HarnessArchive
from meta_harness.code_objective import WorkspaceObjective
from meta_harness.code_proposer import CodeProposerAgent
from meta_harness.codebase import GitRepo
from meta_harness.harness import Harness
from meta_harness.loop import LoopResult
from meta_harness.memory import TraceMemory, TraceRecord
from meta_harness.objective import Evaluation

import random
from typing import Callable


class CodebaseLoop:
    def __init__(
        self,
        repo_path: Path | str,
        proposer: CodeProposerAgent,
        objective: WorkspaceObjective,
        run_dir: Path | str,
        max_iterations: int = 10,
        target_score: float | None = None,
        patience: int | None = None,
        parent_selector: Callable[[list[ArchiveEntry]], ArchiveEntry] | None = None,
        branch_prefix: str = "meta-harness",
        seed: int | None = None,
    ):
        self.repo = GitRepo(repo_path)
        self.proposer = proposer
        self.objective = objective
        self.run_dir = Path(run_dir)
        self.archive = HarnessArchive(self.run_dir)
        self.memory = TraceMemory(self.run_dir / "memory.jsonl")
        self.max_iterations = max_iterations
        self.target_score = target_score
        self.patience = patience
        self.branch_prefix = branch_prefix
        self._rng = random.Random(seed)
        self._parent_selector = parent_selector or (lambda front: self._rng.choice(front))
        self._workspaces = self.run_dir / "workspaces"

    # -- helpers -------------------------------------------------------------

    def _evaluate_commit(self, commit: str) -> Evaluation:
        """Evaluate a commit in a throwaway detached worktree."""
        dest = self._workspaces / f"eval-{uuid.uuid4().hex[:8]}"
        self.repo.add_worktree(dest, commit)
        try:
            return self.objective.evaluate(dest)
        finally:
            self.repo.remove_worktree(dest)

    def _seed_archive(self) -> ArchiveEntry:
        """Evaluate the repository's current HEAD as iteration 0."""
        commit = self.repo.head()
        harness = Harness(spec={"commit": commit, "summary": "current project HEAD"})
        evaluation = self._evaluate_commit(commit)
        entry = self.archive.add(harness, evaluation)
        self.memory.append(
            TraceRecord(
                iteration=0,
                harness_id=harness.id,
                parent_id=None,
                rationale="(seed: the project as found at HEAD)",
                score=evaluation.score,
                metrics=evaluation.vector(),
                extra={"commit": commit},
            )
        )
        return entry

    # -- main loop -----------------------------------------------------------

    def run(self) -> LoopResult:
        history: list[ArchiveEntry] = []

        if len(self.archive) == 0:
            history.append(self._seed_archive())

        best = self.archive.best()
        assert best is not None
        best_score = best.evaluation.score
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

            parent = self._parent_selector(self.archive.pareto_front())
            parent_commit = parent.harness.spec["commit"]

            uid = uuid.uuid4().hex[:8]
            branch = f"{self.branch_prefix}/{uid}"
            workspace = self.repo.add_worktree(
                self._workspaces / uid, parent_commit, branch=branch
            )

            check = (
                (lambda ws=workspace: self.objective.format_check(ws))
                if hasattr(self.objective, "format_check")
                else None
            )
            commit: str | None = None
            try:
                proposal = self.proposer.propose(
                    workspace=workspace,
                    objective_description=self.objective.describe(),
                    archive=self.archive,
                    memory=self.memory,
                    parent=parent,
                    check=check,
                )
                commit = self.repo.commit_all(
                    workspace,
                    proposal.summary,
                    exclude=getattr(self.objective, "injected_paths", frozenset()),
                )

                if commit is None:
                    # The proposer submitted without changing anything.
                    self.memory.append(
                        TraceRecord(
                            iteration=parent.harness.iteration + 1,
                            harness_id=f"noop-{uid}",
                            parent_id=parent.harness.id,
                            rationale=proposal.rationale
                            + "\n\n(no changes were made; iteration skipped)",
                            score=None,
                        )
                    )
                    stale += 1
                else:
                    evaluation = self.objective.evaluate(workspace)
                    harness = parent.harness.child(
                        {"commit": commit, "summary": proposal.summary, "branch": branch}
                    )
                    entry = self.archive.add(harness, evaluation)
                    history.append(entry)
                    self.memory.append(
                        TraceRecord(
                            iteration=harness.iteration,
                            harness_id=harness.id,
                            parent_id=parent.harness.id,
                            rationale=proposal.rationale,
                            score=evaluation.score,
                            metrics=evaluation.vector(),
                            extra={"commit": commit, "branch": branch},
                        )
                    )
                    if evaluation.score > best_score:
                        best_score = evaluation.score
                        stale = 0
                    else:
                        stale += 1
            finally:
                self.repo.remove_worktree(workspace)
                if commit is None:
                    # No new version (no-op submit or a failure mid-proposal):
                    # the branch just points at the parent commit — drop it.
                    self.repo.delete_branch(branch)

            if self.target_score is not None and best_score >= self.target_score:
                stopped_because = "target_score"
                break
            if self.patience is not None and stale >= self.patience:
                stopped_because = "stagnation"
                break

        best = self.archive.best()
        assert best is not None
        return LoopResult(
            best=best,
            pareto_front=self.archive.pareto_front(),
            iterations_run=iterations_run,
            stopped_because=stopped_because,
            history=history,
        )
