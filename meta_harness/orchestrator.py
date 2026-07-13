"""OrchestratorAgent: scans a codebase and infers the improvement objective.

Before the self-improvement loop can run, something has to decide *what* to
maximize and *how it is measured*. The orchestrator is an LLM agent that
explores the target repository read-only, works out what the project does,
and submits a measurable objective:

- a natural-language description of what is being maximized (for an OCR
  pipeline: extraction accuracy on the sample set; for a parser: round-trip
  fidelity; for a web service: passing tests plus latency),
- a shell command that measures it in a checkout, and
- optionally, a new evaluation script when the repo has no harness that
  measures the true objective.

The evaluation script is *injected* into each worktree at evaluation time and
excluded from harness commits, so the proposer agent can never edit — or
game — the thing that scores it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import anthropic

from meta_harness._agent import run_tool_loop, safe_execute
from meta_harness.code_objective import CommandObjective
from meta_harness.context_store import ContextStore

DEFAULT_MODEL = "claude-opus-4-8"

ORCHESTRATOR_SYSTEM_PROMPT = """\
You are the orchestrator agent of meta-harness, a self-improvement loop that
plugs into a software project. Before the loop can run, you must determine the
project's improvement objective: what should be maximized, and exactly how it
is measured.

Explore the repository with your tools (read-only) and work out:
1. What the project does. READMEs, entry points, module names, and data files
   are the best signals. Example inferences: an OCR pipeline -> extraction
   accuracy on sample documents; a parser -> round-trip fidelity on fixtures;
   a scraper -> fields correctly extracted; a library -> its test suite plus
   performance on hot paths.
2. How to measure it. STRONGLY prefer measurement assets already in the repo:
   test suites, benchmark scripts, eval datasets, golden/fixture files. If the
   repo has ground-truth data but no scorer, write a small evaluation script.
   If it truly has nothing to measure against, fall back to the test suite.
3. Secondary metrics worth tracking for the Pareto front (e.g. -runtime,
   -lines_of_code), when they can be measured cheaply and reliably.

The measurement contract:
- You submit a single shell command that will be run from the repo root of a
  clean checkout. Exit code 0 scores 1.0 and non-zero scores 0.0, UNLESS the
  command's last stdout line is a JSON object like
  {"score": 0.83, "metrics": {"runtime": -12.4}} — always prefer this form:
  a continuous score gives the improvement loop a gradient to climb, where a
  binary pass/fail gives it almost nothing.
- If you provide an evaluation script, the command should invoke it. The
  script is injected fresh into every checkout before each evaluation and is
  NEVER part of the project's commits, so design it to be self-contained and
  deterministic. Base it only on files you actually read — real paths, real
  formats, real function signatures.
- The evaluation must be robust to the code under it changing: score the
  project's *behavior* (outputs vs ground truth), not its implementation
  details. It should also not be gameable by editing the project: keep
  ground-truth answers inside the injected script or derived from data files
  the score does not reward changing.
- Keep it fast and deterministic: it runs on every iteration, and the
  proposer also runs it to self-verify. No network access, no GPU assumptions.

When done, call submit_objective exactly once. Set eval_script_path and
eval_script_content to empty strings if the repo already measures the
objective on its own.
"""


def orchestrator_tools() -> list[dict[str, Any]]:
    return [
        {
            "name": "list_files",
            "description": "List files in the repository (paths relative to the repo root).",
            "input_schema": {
                "type": "object",
                "properties": {
                    "prefix": {
                        "type": "string",
                        "description": "Optional subdirectory to list; empty for the root.",
                    }
                },
                "required": [],
            },
        },
        {
            "name": "read_file",
            "description": "Read a slice of one file. Large files are truncated; pass offset to continue.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path."},
                    "offset": {"type": "integer", "description": "Character offset to start at."},
                },
                "required": ["path"],
            },
        },
        {
            "name": "grep",
            "description": "Regex search across the repository; returns matching lines with locations.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Python regex."},
                    "prefix": {"type": "string", "description": "Optional subdirectory to search."},
                },
                "required": ["pattern"],
            },
        },
    ]


SUBMIT_OBJECTIVE_TOOL: dict[str, Any] = {
    "name": "submit_objective",
    "description": (
        "Submit the inferred objective for the self-improvement loop. "
        "Call exactly once, when your analysis is done."
    ),
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "description": {
                "type": "string",
                "description": (
                    "What is being maximized and how it is measured, written for the "
                    "proposer agent that will improve the code against it."
                ),
            },
            "command": {
                "type": "string",
                "description": "Shell command run from the checkout root that measures the objective.",
            },
            "eval_script_path": {
                "type": "string",
                "description": (
                    "Relative path for a new evaluation script the command invokes, or "
                    "an empty string if the repo already measures the objective."
                ),
            },
            "eval_script_content": {
                "type": "string",
                "description": "Full content of the evaluation script, or an empty string.",
            },
            "rationale": {
                "type": "string",
                "description": (
                    "The evidence: what the project does, why this objective captures its "
                    "purpose, and why this measurement is trustworthy."
                ),
            },
        },
        "required": [
            "description",
            "command",
            "eval_script_path",
            "eval_script_content",
            "rationale",
        ],
        "additionalProperties": False,
    },
}


@dataclass
class InferredObjective:
    description: str
    command: str
    rationale: str
    eval_files: dict[str, str] = field(default_factory=dict)

    def to_objective(self, timeout: float = 600.0) -> CommandObjective:
        return CommandObjective(
            command=self.command,
            description=self.description,
            timeout=timeout,
            inject=self.eval_files,
        )

    # -- persistence (so a run directory records what it optimized) ---------

    def save(self, path: Path | str) -> None:
        Path(path).write_text(
            json.dumps(
                {
                    "description": self.description,
                    "command": self.command,
                    "rationale": self.rationale,
                    "eval_files": self.eval_files,
                },
                indent=2,
                sort_keys=True,
            )
        )

    @classmethod
    def load(cls, path: Path | str) -> "InferredObjective":
        data = json.loads(Path(path).read_text())
        return cls(
            description=data["description"],
            command=data["command"],
            rationale=data["rationale"],
            eval_files=data.get("eval_files", {}),
        )


class OrchestratorAgent:
    def __init__(
        self,
        client: anthropic.Anthropic | None = None,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 32000,
        max_turns: int = 40,
    ):
        self.client = client or anthropic.Anthropic()
        self.model = model
        self.max_tokens = max_tokens
        self.max_turns = max_turns

    def infer_objective(self, repo_path: Path | str) -> InferredObjective:
        fs = ContextStore(repo_path, ignore_dirs={".git"})

        def execute_tool(name: str, tool_input: dict[str, Any]) -> tuple[str, bool]:
            if name == "list_files":
                return safe_execute(lambda: fs.list_files(tool_input.get("prefix", "")))
            if name == "read_file":
                return safe_execute(
                    lambda: fs.read(tool_input["path"], offset=tool_input.get("offset", 0))
                )
            if name == "grep":
                return safe_execute(
                    lambda: fs.grep(tool_input["pattern"], prefix=tool_input.get("prefix", ""))
                )
            return f"unknown tool: {name}", True

        submit_input = run_tool_loop(
            client=self.client,
            model=self.model,
            max_tokens=self.max_tokens,
            max_turns=self.max_turns,
            system_prompt=ORCHESTRATOR_SYSTEM_PROMPT,
            tools=orchestrator_tools() + [SUBMIT_OBJECTIVE_TOOL],
            initial_message=(
                f"The repository to analyze is mounted at the root of your file tools "
                f"(project directory name: {Path(repo_path).resolve().name}).\n"
                "Explore it, determine the improvement objective, and call submit_objective."
            ),
            execute_tool=execute_tool,
            submit_tool_name="submit_objective",
        )

        eval_files: dict[str, str] = {}
        script_path = submit_input["eval_script_path"].strip()
        if script_path:
            eval_files[script_path] = submit_input["eval_script_content"]

        return InferredObjective(
            description=submit_input["description"],
            command=submit_input["command"],
            rationale=submit_input["rationale"],
            eval_files=eval_files,
        )
