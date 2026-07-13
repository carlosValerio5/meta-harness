# meta-harness

A self-improving agent framework: the agent has access to its own scaffolding
(the **harness**) *and* to the trace of the rationale that produced each
version of it. An LLM-backed **proposer agent** iteratively mutates the
harness, guided by an objective and by the Pareto front of everything tried so
far.

## Architecture

```
                 ┌────────────────────────────────────────────┐
                 │              MetaHarnessLoop               │
                 │  select parent from Pareto front           │
                 │    → propose next harness (+ rationale)    │
                 │    → evaluate objective                    │
                 │    → archive + record trace → repeat       │
                 └───────┬───────────────┬───────────┬────────┘
                         │               │           │
                 ProposerAgent    HarnessArchive  TraceMemory
                 (Claude, tools)  (harnesses/ on  (memory.jsonl,
                         │         disk, Pareto    rationale per
                         │         front)          iteration)
                   ContextStore
                   (file-system context >> context window;
                    queried selectively via list/read/grep tools)
```

- **Harness** (`meta_harness/harness.py`) — one version of the agent's
  scaffolding: an open-ended `spec` dict (system prompt, tool config, loop
  parameters, code — whatever your objective evaluates) with identity and
  lineage (`id`, `iteration`, `parent_id`).
- **Objective** (`meta_harness/objective.py`) — scores a harness. Returns a
  scalar `score` (the quantity being argmax'd) plus named metrics; the metric
  *vector* is what defines Pareto dominance, so trade-offs like score-vs-cost
  survive in the front.
- **HarnessArchive** (`meta_harness/archive.py`) — every `(harness,
  evaluation)` pair as a JSON file under `harnesses/`. Exposes `best()` (the
  argmax) and `pareto_front()` (non-dominated set), which the loop samples
  parents from.
- **TraceMemory** (`meta_harness/memory.py`) — append-only JSONL of the
  proposer's rationale per iteration. Fed back to the proposer so it doesn't
  re-try what past traces already ruled out.
- **ContextStore** (`meta_harness/context_store.py`) — file-system context far
  larger than the model's context window. The proposer never sees it whole; it
  queries slices through `list_context` / `read_context` / `grep_context`
  tools (reads are capped and resumable by offset).
- **ProposerAgent** (`meta_harness/proposer.py`) — Claude-backed agent
  (default `claude-opus-4-8`, adaptive thinking). Sees the objective, the
  archive summary with the Pareto front marked, prior rationale traces, and
  the parent harness; explores the context store; finishes by calling a
  strict-schema `submit_harness` tool with the full new spec + rationale.
- **MetaHarnessLoop** (`meta_harness/loop.py`) — the iteration loop. Stops on
  iteration budget, target score, or stagnation (`patience`). The result is
  the argmax over all `(harness, trace)` pairs, plus the final Pareto front.

## Objective

Formally the loop computes

```
best = argmax_{(h, τ) ∈ Archive × Traces} objective(h)
```

while maintaining the Pareto front over the full metric vector so
non-dominated trade-off harnesses remain available as parents for future
mutations.

## Install

```bash
pip install -e ".[dev]"
```

## Usage

Define an objective for *your* downstream agent, seed a harness, and run:

```python
from meta_harness import (
    ContextStore, Evaluation, FunctionObjective, Harness,
    HarnessArchive, MetaHarnessLoop, ProposerAgent, TraceMemory,
)

objective = FunctionObjective(
    lambda h: Evaluation(score=run_benchmark(h.spec), metrics={"cost": -tokens_used}),
    description="Maximize benchmark pass-rate; secondary metric is token cost.",
)

loop = MetaHarnessLoop(
    proposer=ProposerAgent(context_store=ContextStore("runs/demo/context")),
    objective=objective,
    archive=HarnessArchive("runs/demo"),
    memory=TraceMemory("runs/demo/memory.jsonl"),
    max_iterations=10,
    patience=3,
)
result = loop.run(initial_harness=Harness(spec={"system_prompt": "...", "max_steps": 3}))
print(result.best.harness.to_json())
```

A runnable end-to-end example (with a toy objective) is in
`examples/prompt_optimization.py`. The proposer needs Claude API credentials
(`ANTHROPIC_API_KEY` or an `ant auth login` profile).

Run state is plain files, inspectable any time:

```bash
meta-harness runs/demo summary   # all harnesses, Pareto front marked
meta-harness runs/demo best      # the argmax harness
meta-harness runs/demo front     # the Pareto front
meta-harness runs/demo traces    # rationale traces per iteration
```

## Tests

```bash
pytest
```

The proposer's agentic loop is tested against a scripted fake client — no
network or API key needed.

## Based on

The meta-harness idea: a self-improving agent that not only edits its own
scaffolding but also retains the rationale traces behind each edit, selecting
parents from the Pareto front of prior harnesses rather than greedily from the
single best.
