"""CodeProposerAgent: proposes the next harness by *editing the codebase*.

Used when meta-harness is plugged into a project: the harness is the project
itself, and one iteration = one set of edits inside an isolated git worktree.
The agent explores the checkout with read tools, edits files in place, can run
the objective's evaluation command to verify itself, and finishes by calling
``submit_changes`` with a commit summary and the rationale trace. The loop
then commits the worktree and evaluates it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import anthropic

from meta_harness._agent import run_tool_loop, safe_execute
from meta_harness.archive import ArchiveEntry, HarnessArchive
from meta_harness.context_store import ContextStore
from meta_harness.memory import TraceMemory

DEFAULT_MODEL = "claude-opus-4-8"

CODE_SYSTEM_PROMPT = """\
You are the proposer agent inside meta-harness, a self-improving loop plugged
into a software project. The project itself is the harness: each iteration you
produce the next version of the codebase so it scores higher on the stated
objective.

You are working inside an isolated checkout of the project at the parent
version. You are given:
- the objective being maximized (and how it is measured),
- a summary of every version tried so far, with the Pareto front marked,
- the rationale traces from prior iterations (your own past reasoning),
- the parent version's commit and evaluation.

Method:
1. Explore first: list_files / read_file / grep to understand the code and,
   using the archive and prior traces, decide what single focused improvement
   this iteration should make. Do not re-try what a prior trace already ruled
   out.
2. Edit with write_file / edit_file. Keep the change coherent and minimal —
   one good improvement per iteration beats a scattershot rewrite, and a
   focused diff produces a rationale future iterations can actually learn from.
3. Verify with run_check before submitting whenever the evaluation is cheap
   enough. If the check regresses, fix it or revert your edit.
4. Call submit_changes exactly once: a one-line summary (used as the commit
   message) and the full rationale trace — what you changed, the evidence it
   is based on, and the predicted effect on the objective.

Match the existing code style. Never invent APIs; read the code you are
modifying first.
"""


def code_tools() -> list[dict[str, Any]]:
    return [
        {
            "name": "list_files",
            "description": "List files in the project checkout (paths relative to the project root).",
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
            "description": (
                "Read a slice of one file. Large files are truncated; pass offset to continue."
            ),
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
            "description": "Regex search across the project; returns matching lines with locations.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Python regex."},
                    "prefix": {"type": "string", "description": "Optional subdirectory to search."},
                },
                "required": ["pattern"],
            },
        },
        {
            "name": "write_file",
            "description": "Create or overwrite a file with the given content.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path."},
                    "content": {"type": "string", "description": "Full file content."},
                },
                "required": ["path", "content"],
            },
        },
        {
            "name": "edit_file",
            "description": (
                "Replace exactly one occurrence of old_str with new_str in a file. "
                "old_str must match the file text exactly and be unique."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path."},
                    "old_str": {"type": "string", "description": "Exact text to replace (must be unique)."},
                    "new_str": {"type": "string", "description": "Replacement text."},
                },
                "required": ["path", "old_str", "new_str"],
            },
        },
        {
            "name": "run_check",
            "description": (
                "Run the objective's evaluation command against your current edits and "
                "see the score and output. Use it to verify changes before submitting."
            ),
            "input_schema": {"type": "object", "properties": {}, "required": []},
        },
    ]


SUBMIT_CHANGES_TOOL: dict[str, Any] = {
    "name": "submit_changes",
    "description": (
        "Finish this iteration. Call exactly once, after your edits are in place. "
        "The edits currently on disk will be committed as the next harness version."
    ),
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "summary": {
                "type": "string",
                "description": "One-line summary of the change (used as the commit message).",
            },
            "rationale": {
                "type": "string",
                "description": (
                    "The rationale trace: what you changed relative to the parent, the evidence "
                    "it is based on, and the predicted effect on the objective."
                ),
            },
        },
        "required": ["summary", "rationale"],
        "additionalProperties": False,
    },
}


@dataclass
class CodeProposal:
    summary: str
    rationale: str


class CodeProposerAgent:
    def __init__(
        self,
        client: anthropic.Anthropic | None = None,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 32000,
        max_turns: int = 50,
    ):
        self.client = client or anthropic.Anthropic()
        self.model = model
        self.max_tokens = max_tokens
        self.max_turns = max_turns

    @staticmethod
    def _task_prompt(
        objective_description: str,
        archive_summary: str,
        memory_summary: str,
        parent: ArchiveEntry | None,
    ) -> str:
        if parent is not None:
            metrics = ", ".join(
                f"{k}={v:.4g}" for k, v in sorted(parent.evaluation.vector().items())
            )
            parent_block = (
                f"Parent version: harness {parent.harness.id} "
                f"(iteration {parent.harness.iteration}, "
                f"commit {parent.harness.spec.get('commit', '?')[:12]}, {metrics}).\n"
                "Your checkout contains exactly this version."
            )
        else:
            parent_block = "This is the first iteration; your checkout is the project as-is."
        return (
            f"## Objective\n{objective_description}\n\n"
            f"## Versions tried so far ([pareto] marks the current front)\n"
            f"{archive_summary}\n\n"
            f"## Rationale traces from prior iterations\n{memory_summary}\n\n"
            f"## {parent_block}\n\n"
            "Explore, make one focused improvement, verify with run_check, then call submit_changes."
        )

    def propose(
        self,
        workspace: Path,
        objective_description: str,
        archive: HarnessArchive,
        memory: TraceMemory,
        parent: ArchiveEntry | None,
        check: Callable[[], str] | None = None,
    ) -> CodeProposal:
        fs = ContextStore(workspace, ignore_dirs={".git"})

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
            if name == "write_file":
                return safe_execute(lambda: fs.write(tool_input["path"], tool_input["content"]))
            if name == "edit_file":
                return safe_execute(
                    lambda: fs.str_replace(
                        tool_input["path"], tool_input["old_str"], tool_input["new_str"]
                    )
                )
            if name == "run_check":
                if check is None:
                    return "run_check is not available for this objective", True
                return safe_execute(check)
            return f"unknown tool: {name}", True

        submit_input = run_tool_loop(
            client=self.client,
            model=self.model,
            max_tokens=self.max_tokens,
            max_turns=self.max_turns,
            system_prompt=CODE_SYSTEM_PROMPT,
            tools=code_tools() + [SUBMIT_CHANGES_TOOL],
            initial_message=self._task_prompt(
                objective_description,
                archive.summary(limit=30),
                memory.summary(last_n=20),
                parent,
            ),
            execute_tool=execute_tool,
            submit_tool_name="submit_changes",
        )
        return CodeProposal(
            summary=submit_input["summary"], rationale=submit_input["rationale"]
        )
