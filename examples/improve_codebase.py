"""Example: plug meta-harness into an existing codebase and let it improve it.

Point it at any git repository. If you don't pass an evaluation command, the
orchestrator agent scans the codebase first and infers the objective — e.g.
for an OCR pipeline it will target extraction accuracy against the sample
data, writing its own evaluation script if the repo has none. The inferred
objective is saved to <run_dir>/objective.json and reused on resume.

Each loop iteration checks a Pareto-front version out into an isolated
worktree, lets the proposer agent edit the code (verifying itself with the
evaluation command), commits the result on a meta-harness/* branch, and
evaluates it. The target repo's HEAD is never touched — merge the winning
branch when you're happy with it.

For richer signals than pass/fail, the evaluation command can print a JSON
line like  {"score": 0.83, "metrics": {"runtime": -12.4}}  as its last stdout
line; those metrics define the Pareto front.

Requires ANTHROPIC_API_KEY (or `ant auth login`).

Run:
    python examples/improve_codebase.py /path/to/repo --iterations 5
    python examples/improve_codebase.py /path/to/repo --command "pytest -q"
"""

from __future__ import annotations

import argparse
from pathlib import Path

from meta_harness import (
    CodebaseLoop,
    CodeProposerAgent,
    CommandObjective,
    InferredObjective,
    OrchestratorAgent,
)


def resolve_objective(args: argparse.Namespace, run_dir: Path) -> CommandObjective:
    """Explicit command > saved inference > fresh orchestrator inference."""
    if args.command:
        description = args.objective or (
            f"Improve this codebase. It is evaluated by running `{args.command}` in the "
            "checkout: exit code 0 scores 1.0 unless the command prints a JSON "
            '{"score": ..., "metrics": {...}} line, in which case that is the score.'
        )
        return CommandObjective(args.command, description, timeout=args.timeout)

    saved = run_dir / "objective.json"
    if saved.exists():
        inferred = InferredObjective.load(saved)
        print(f"reusing inferred objective from {saved}:\n  {inferred.description}\n")
        return inferred.to_objective(timeout=args.timeout)

    print("no command given — the orchestrator agent is scanning the codebase "
          "to infer the objective (and validating it against HEAD)...")
    inferred = OrchestratorAgent().infer_validated_objective(args.repo)
    run_dir.mkdir(parents=True, exist_ok=True)
    inferred.save(saved)
    print(f"\ninferred objective: {inferred.description}")
    print(f"evaluation command: {inferred.command}")
    if inferred.eval_files:
        print(f"injected eval files: {', '.join(inferred.eval_files)}")
    print(f"rationale:\n{inferred.rationale}\n")
    print(f"(saved to {saved}; delete it to re-infer)\n")
    return inferred.to_objective(timeout=args.timeout)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="Path to the target git repository")
    parser.add_argument(
        "--command",
        default=None,
        help="Shell command that evaluates the project (omit to let the orchestrator infer it)",
    )
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--patience", type=int, default=3, help="Stop after N iterations without improvement")
    parser.add_argument("--target-score", type=float, default=None)
    parser.add_argument("--timeout", type=float, default=600.0, help="Evaluation timeout in seconds")
    parser.add_argument("--run-dir", type=Path, default=None, help="Where to store the archive/memory (default: <repo>/.meta-harness)")
    parser.add_argument("--objective", default=None, help="Natural-language description of what the command measures")
    args = parser.parse_args()

    run_dir = args.run_dir or (args.repo / ".meta-harness")
    objective = resolve_objective(args, run_dir)

    loop = CodebaseLoop(
        repo_path=args.repo,
        proposer=CodeProposerAgent(),
        objective=objective,
        run_dir=run_dir,
        max_iterations=args.iterations,
        patience=args.patience,
        target_score=args.target_score,
    )
    result = loop.run()

    print(f"\nstopped: {result.stopped_because} after {result.iterations_run} iterations")
    best = result.best
    print(
        f"best version: harness {best.harness.id} "
        f"score={best.evaluation.score} commit={best.harness.spec['commit'][:12]}"
    )
    if "branch" in best.harness.spec:
        print(f"adopt it with:  git -C {args.repo} merge {best.harness.spec['branch']}")
    print(f"inspect the run: meta-harness {run_dir} summary | traces")


if __name__ == "__main__":
    main()
