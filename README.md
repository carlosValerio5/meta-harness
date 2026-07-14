# meta-harness

A self-improving agent framework that plugs into an existing codebase and
improves it. **The harness is the project itself**: each version of the
codebase is one harness, identified by a git commit. An LLM-backed **proposer
agent** — which sees both the scaffolding *and* the rationale traces behind
every prior version — iteratively edits the code, guided by an objective and
by the Pareto front of everything tried so far.

## Quick start (plug into a codebase)

```bash
pip install -e ".[dev]"
export ANTHROPIC_API_KEY=...   # or `ant auth login`

# Zero-config: the orchestrator agent scans the repo and infers the objective
python examples/improve_codebase.py /path/to/repo --iterations 5

# Or state the objective yourself
python examples/improve_codebase.py /path/to/repo --command "pytest -q"
```

## Objective inference (the orchestrator agent)

You don't have to define the objective by hand. `OrchestratorAgent` scans the
codebase read-only (list/read/grep tools), works out what the project *does*,
and submits a measurable objective — for an OCR pipeline that's extraction
accuracy against the sample documents; for a parser, round-trip fidelity on
fixtures; for a library, its test suite plus performance on hot paths.

It prefers measurement assets already in the repo (test suites, benchmarks,
golden files). When the repo has ground truth but no scorer, it writes its own
evaluation script. That script is **injected** into each worktree at
evaluation time and excluded from harness commits — the proposer agent can
read it but can never commit an edit to it, and the loop rewrites it before
every evaluation, so the scorer can't be gamed.

```python
from meta_harness import OrchestratorAgent

inferred = OrchestratorAgent().infer_validated_objective("path/to/repo")
print(inferred.description)   # "Maximize OCR extraction accuracy on the sample set..."
print(inferred.command)       # e.g. "python eval_meta_harness.py"
objective = inferred.to_objective()          # -> CommandObjective
inferred.save("run_dir/objective.json")      # reused on resume
```

Inference ends with a **validation iteration**: the inferred command is
executed against a clean checkout of the repo's HEAD before the loop starts.
A run that looks broken — a timeout, or a non-zero exit that produced no score
line — triggers a repair round: the orchestrator gets the previous objective
plus the full validation report (exit code, stdout/stderr) and must either
submit a corrected objective (fixed command or evaluation script) or, when
the failure is the *project's* own behavior at HEAD (e.g. its tests genuinely
fail, which just means the loop starts from a low score), explicitly confirm
the objective via a `confirm_objective` tool. If it is still broken after the
repair budget (`max_repair_rounds`, default 2), an `ObjectiveValidationError`
is raised rather than letting the loop optimize against a meaningless signal.
Runs that produce a JSON score line are trusted whatever the score — a 0.0 is
a valid starting point, not a broken evaluation.

The example wires this in automatically: omit `--command` and the orchestrator
infers + validates first, saving the result to `<run_dir>/objective.json`.

## The iteration loop

Each iteration:

1. a parent version is sampled from the **Pareto front** of the archive,
2. it is checked out into an isolated **git worktree** on a `meta-harness/*` branch,
3. the **proposer agent** explores the checkout, makes one focused improvement,
   and verifies itself with the evaluation command (`run_check`),
4. the edits are **committed** — that commit is the new harness version,
5. the **objective** evaluates the worktree,
6. the (version, evaluation) pair is archived and the rationale is appended to
   the **trace memory**, which future iterations read.

The target repo's `HEAD` is never moved. Every version stays reachable on its
branch, so adopting the winner is a deliberate step:

```bash
git merge <best-harness-branch>    # or cherry-pick / diff it first
```

## Architecture

```
                ┌─────────────────────────────────────────────┐
                │                CodebaseLoop                 │
                │  sample parent commit from Pareto front     │
                │   → worktree checkout                       │
                │   → proposer edits code (+ rationale)       │
                │   → commit  → evaluate objective            │
                │   → archive + record trace → repeat         │
                └────┬──────────┬─────────────┬──────────┬────┘
                     │          │             │          │
             CodeProposerAgent  GitRepo   HarnessArchive TraceMemory
             (Claude; list/read/ (worktrees, (commits +   (memory.jsonl,
              grep/write/edit/   branches,   evaluations, rationale per
              run_check tools)   commits)    Pareto front) iteration)
                     │
              WorkspaceObjective
              (e.g. CommandObjective: run tests/benchmark in the checkout)
```

### Components

- **OrchestratorAgent** (`orchestrator.py`) — scans the codebase and infers
  the objective (description + evaluation command + optional injected eval
  script) via a strict-schema `submit_objective` tool, then validates it by
  running it against HEAD, with repair rounds (`submit_objective` again) or an
  explicit `confirm_objective` for legitimate failures. `InferredObjective`
  persists to / loads from JSON.
- **Harness** (`harness.py`) — one version, with identity and lineage
  (`id`, `iteration`, `parent_id`). In codebase mode the spec is
  `{"commit": <sha>, "summary": ..., "branch": ...}`.
- **GitRepo** (`codebase.py`) — the git plumbing: isolated worktrees per
  iteration, `commit_all`, and `meta-harness/*` branches that keep every
  version's commit reachable (checkout-able, diff-able, merge-able later).
- **CommandObjective / WorkspaceObjective** (`code_objective.py`) — evaluates a
  checkout by running your command (tests, benchmark, lint pipeline). Exit
  code 0 → score 1.0, or print a JSON line
  `{"score": 0.83, "metrics": {"tokens": -1520}}` for rich multi-metric
  results; the metric *vector* defines Pareto dominance, so trade-offs like
  quality-vs-cost survive in the front.
- **CodeProposerAgent** (`code_proposer.py`) — Claude-backed
  (default `claude-opus-4-8`, adaptive thinking). Tools:
  `list_files` / `read_file` / `grep` (selective context — the codebase is far
  larger than the context window), `write_file` / `edit_file` (unique
  str-replace), `run_check` (self-verification against the objective), and a
  strict-schema `submit_changes(summary, rationale)` to finish.
- **HarnessArchive** (`archive.py`) — every `(version, evaluation)` pair as a
  JSON file; exposes `best()` (the argmax) and `pareto_front()`. Runs resume:
  re-running with the same `run_dir` continues from the existing archive.
- **TraceMemory** (`memory.py`) — append-only JSONL of the proposer's
  rationale per iteration, fed back so the agent doesn't re-try what past
  traces already ruled out.
- **CodebaseLoop** (`code_loop.py`) — the iteration loop; stops on budget,
  target score, or stagnation (`patience`). No-op submissions (the proposer
  changed nothing) are recorded in memory, count toward stagnation, and leave
  no branch behind.

### Objective

Formally the loop computes

```
best = argmax_{(h, τ) ∈ Archive × Traces} objective(h)
```

while maintaining the Pareto front over the full metric vector, and sampling
parents from the front (not greedily from the single best) to keep
exploration alive.

## Using it as a library

```python
from meta_harness import CodebaseLoop, CodeProposerAgent, CommandObjective

loop = CodebaseLoop(
    repo_path="path/to/repo",
    proposer=CodeProposerAgent(),
    objective=CommandObjective(
        "python bench/run.py",   # last stdout line: {"score": ..., "metrics": {...}}
        description="Maximize benchmark pass-rate; secondary metric is -tokens.",
    ),
    run_dir="path/to/repo/.meta-harness",
    max_iterations=10,
    patience=3,
)
result = loop.run()
print(result.best.harness.spec)   # {"commit": ..., "summary": ..., "branch": ...}
```

Everything on disk is plain files, inspectable any time:

```bash
meta-harness <run_dir> summary   # all versions, Pareto front marked
meta-harness <run_dir> best      # the argmax version
meta-harness <run_dir> front     # the Pareto front
meta-harness <run_dir> traces    # rationale trace per iteration
```

## Generic (non-codebase) mode

The original spec-dict mode is still available for optimizing abstract
scaffolding (prompts, agent configs) rather than a repo: `MetaHarnessLoop` +
`ProposerAgent` + `FunctionObjective`, with a `ContextStore` for file-system
context larger than the context window. See
`examples/prompt_optimization.py`.

## Tests

```bash
pytest
```

The proposer's agentic loop and the full codebase loop are tested against a
scripted fake client and a temporary git repo — no network or API key needed.

## Safety notes

- The proposer edits code but never runs arbitrary shell commands; the only
  execution is your evaluation command, run by the loop (and by `run_check`)
  inside the worktree. Treat that command's environment accordingly —
  evaluate untrusted changes in a sandbox/CI runner if the stakes warrant it.
- Beware objective gaming: the proposer optimizes exactly what you measure.
  If the evaluation is `pytest -q`, deleting the tests is a valid move unless
  your command guards against it (e.g. run tests from a copy outside the
  worktree, or include test-count in the score). Orchestrator-inferred
  objectives mitigate this by keeping the scorer in an injected file that is
  rewritten before every evaluation and excluded from harness commits; you get
  the same protection by passing `inject={...}` to `CommandObjective`.
