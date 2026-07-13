"""Example: use meta-harness to evolve an agent scaffolding spec.

The harness spec here is a system prompt plus loop parameters for some
downstream agent. The objective is a stand-in — replace ``evaluate`` with a
real benchmark run of your agent under the candidate scaffolding (and report
real metrics, e.g. task pass-rate and -tokens_used).

Requires ANTHROPIC_API_KEY (or `ant auth login`) since the proposer calls the
Claude API.

Run:  python examples/prompt_optimization.py runs/demo
"""

from __future__ import annotations

import sys
from pathlib import Path

from meta_harness import (
    ContextStore,
    Evaluation,
    FunctionObjective,
    Harness,
    HarnessArchive,
    MetaHarnessLoop,
    ProposerAgent,
    TraceMemory,
)


def evaluate(harness: Harness) -> Evaluation:
    """Toy stand-in for a real benchmark of the scaffolded agent."""
    prompt = harness.spec.get("system_prompt", "")
    max_steps = int(harness.spec.get("max_steps", 1))
    # Reward prompts that mention verification and planning, penalize bloat.
    score = (
        2.0 * ("verify" in prompt.lower())
        + 2.0 * ("plan" in prompt.lower())
        + min(max_steps, 10) / 10.0
    )
    return Evaluation(score=score, metrics={"brevity": -len(prompt) / 1000.0})


def main() -> None:
    run_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/demo")

    context = ContextStore(run_dir / "context")
    context.write(
        "task.md",
        "The downstream agent solves multi-step data-analysis tickets.\n"
        "Known failure modes: skips verification, over-long prompts degrade it.\n",
    )

    objective = FunctionObjective(
        evaluate,
        description=(
            "Maximize the downstream agent's benchmark score. The spec must contain "
            "'system_prompt' (str) and 'max_steps' (int). Secondary metric 'brevity' "
            "rewards shorter prompts."
        ),
    )

    loop = MetaHarnessLoop(
        proposer=ProposerAgent(context_store=context),
        objective=objective,
        archive=HarnessArchive(run_dir),
        memory=TraceMemory(run_dir / "memory.jsonl"),
        max_iterations=5,
        patience=3,
    )
    seed = Harness(spec={"system_prompt": "You are a helpful agent.", "max_steps": 3})
    result = loop.run(initial_harness=seed)

    print(f"stopped: {result.stopped_because} after {result.iterations_run} iterations")
    print(f"best harness (score {result.best.evaluation.score}):")
    print(result.best.harness.to_json())
    print("\nInspect the run with:  meta-harness", run_dir, "summary")


if __name__ == "__main__":
    main()
