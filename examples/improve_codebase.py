"""Example: plug meta-harness into an existing codebase and let it improve it.

Point it at any git repository and give it the command that measures the
project (test suite, benchmark, lint pipeline). Each iteration checks a
Pareto-front version out into an isolated worktree, lets the proposer agent
edit the code (verifying itself with the same command), commits the result on
a meta-harness/* branch, and evaluates it. The target repo's HEAD is never
touched — merge the winning commit when you're happy with it.

For richer signals than pass/fail, have the command print a JSON line like
    {"score": 0.83, "metrics": {"tokens": -1520.0}}
as its last stdout line; those metrics define the Pareto front.

Requires ANTHROPIC_API_KEY (or `ant auth login`).

Run:
    python examples/improve_codebase.py /path/to/repo "pytest -q" --iterations 5
"""

from __future__ import annotations

import argparse
from pathlib import Path

from meta_harness import CodebaseLoop, CodeProposerAgent, CommandObjective


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="Path to the target git repository")
    parser.add_argument("command", help="Shell command that evaluates the project (run in the checkout)")
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--patience", type=int, default=3, help="Stop after N iterations without improvement")
    parser.add_argument("--target-score", type=float, default=None)
    parser.add_argument("--run-dir", type=Path, default=None, help="Where to store the archive/memory (default: <repo>/.meta-harness)")
    parser.add_argument("--objective", default=None, help="Natural-language description of what the command measures")
    args = parser.parse_args()

    run_dir = args.run_dir or (args.repo / ".meta-harness")
    description = args.objective or (
        f"Improve this codebase. It is evaluated by running `{args.command}` in the "
        "checkout: exit code 0 scores 1.0 unless the command prints a JSON "
        '{"score": ..., "metrics": {...}} line, in which case that is the score.'
    )

    loop = CodebaseLoop(
        repo_path=args.repo,
        proposer=CodeProposerAgent(),
        objective=CommandObjective(args.command, description),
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
