"""ProposerAgent: the LLM-backed agent that proposes the next harness.

The proposer sees the objective description, the archive summary (including
the current Pareto front), the trace memory of prior rationales, and the full
spec of the parent harness it is mutating. It can query the context store
through tools, and it must finish by calling ``submit_harness`` with the new
spec and the rationale trace behind it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import anthropic

from meta_harness.archive import HarnessArchive
from meta_harness.context_store import ContextStore
from meta_harness.harness import Harness
from meta_harness.memory import TraceMemory

DEFAULT_MODEL = "claude-opus-4-8"

SYSTEM_PROMPT = """\
You are the proposer agent inside meta-harness, a self-improving agent system.
Your job each iteration: design the next version of the agent's scaffolding
(the "harness") so that it scores higher on the stated objective.

You are given:
- the objective being maximized,
- a summary of every harness tried so far, with the Pareto front marked,
- the rationale traces from prior iterations (your own past reasoning),
- the full spec of the parent harness you are mutating.

You also have tools to selectively query a file-system context store that is
far larger than your context window. Read only what you need.

Ground your proposal in evidence: what the archive shows worked, what prior
rationales already ruled out, and what the context store says about the task.
Do not re-propose a variant that a prior trace already tried and rejected.

When you are ready, call submit_harness exactly once with the complete new
spec (a full replacement, not a diff) and a rationale that a future iteration
can learn from: what you changed, why, and what you predict it will improve.
"""


def _context_tools() -> list[dict[str, Any]]:
    return [
        {
            "name": "list_context",
            "description": (
                "List files in the context store. Call this first to see what "
                "context exists before reading anything."
            ),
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
            "name": "read_context",
            "description": (
                "Read a slice of one file from the context store. Large files are "
                "truncated; pass offset to continue reading."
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
            "name": "grep_context",
            "description": "Regex search across the context store; returns matching lines with locations.",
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


SUBMIT_TOOL: dict[str, Any] = {
    "name": "submit_harness",
    "description": (
        "Submit the next harness. Call exactly once, when your analysis is done. "
        "The spec must be the complete new scaffolding, not a diff."
    ),
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "spec_json": {
                "type": "string",
                "description": "The complete new harness spec as a JSON object, serialized to a string.",
            },
            "rationale": {
                "type": "string",
                "description": (
                    "The rationale trace: what you changed relative to the parent, the evidence "
                    "it is based on, and the predicted effect on the objective."
                ),
            },
        },
        "required": ["spec_json", "rationale"],
        "additionalProperties": False,
    },
}


@dataclass
class Proposal:
    spec: dict[str, Any]
    rationale: str


class ProposerAgent:
    def __init__(
        self,
        context_store: ContextStore,
        client: anthropic.Anthropic | None = None,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 16000,
        max_turns: int = 25,
    ):
        self.context_store = context_store
        self.client = client or anthropic.Anthropic()
        self.model = model
        self.max_tokens = max_tokens
        self.max_turns = max_turns

    # -- tool execution -----------------------------------------------------

    def _run_tool(self, name: str, tool_input: dict[str, Any]) -> tuple[str, bool]:
        """Execute one context tool; returns (result_text, is_error)."""
        try:
            if name == "list_context":
                result: Any = self.context_store.list_files(tool_input.get("prefix", ""))
            elif name == "read_context":
                result = self.context_store.read(
                    tool_input["path"], offset=tool_input.get("offset", 0)
                )
            elif name == "grep_context":
                result = self.context_store.grep(
                    tool_input["pattern"], prefix=tool_input.get("prefix", "")
                )
            else:
                return f"unknown tool: {name}", True
        except Exception as exc:  # surfaced to the model so it can adapt
            return f"{type(exc).__name__}: {exc}", True
        return result if isinstance(result, str) else json.dumps(result), False

    # -- prompt assembly ----------------------------------------------------

    @staticmethod
    def _task_prompt(
        objective_description: str,
        archive_summary: str,
        memory_summary: str,
        parent: Harness | None,
    ) -> str:
        parent_block = (
            f"Parent harness (id={parent.id}, iteration={parent.iteration}):\n"
            f"{parent.to_json()}"
            if parent is not None
            else "There is no parent harness yet — propose the first one from scratch."
        )
        return (
            f"## Objective\n{objective_description}\n\n"
            f"## Archive (all harnesses tried; [pareto] marks the current front)\n"
            f"{archive_summary}\n\n"
            f"## Rationale traces from prior iterations\n{memory_summary}\n\n"
            f"## {parent_block}\n\n"
            "Explore the context store as needed, then call submit_harness."
        )

    # -- main loop ----------------------------------------------------------

    def propose(
        self,
        objective_description: str,
        archive: HarnessArchive,
        memory: TraceMemory,
        parent: Harness | None,
    ) -> Proposal:
        tools = _context_tools() + [SUBMIT_TOOL]
        messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": self._task_prompt(
                    objective_description,
                    archive.summary(limit=30),
                    memory.summary(last_n=20),
                    parent,
                ),
            }
        ]

        for _ in range(self.max_turns):
            response = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                thinking={"type": "adaptive"},
                output_config={"effort": "high"},
                system=[
                    {
                        "type": "text",
                        "text": SYSTEM_PROMPT,
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
                tools=tools,
                messages=messages,
            )

            if response.stop_reason == "refusal":
                raise RuntimeError("proposer request was refused by the model")

            if response.stop_reason == "pause_turn":
                messages.append({"role": "assistant", "content": response.content})
                continue

            tool_uses = [b for b in response.content if b.type == "tool_use"]
            submit = next((b for b in tool_uses if b.name == "submit_harness"), None)
            if submit is not None:
                spec = json.loads(submit.input["spec_json"])
                if not isinstance(spec, dict):
                    raise ValueError("submit_harness spec_json must encode a JSON object")
                return Proposal(spec=spec, rationale=submit.input["rationale"])

            if response.stop_reason != "tool_use":
                # The model stopped without submitting; nudge it once per turn.
                messages.append({"role": "assistant", "content": response.content})
                messages.append(
                    {
                        "role": "user",
                        "content": "You have not called submit_harness yet. Finish by calling it exactly once.",
                    }
                )
                continue

            messages.append({"role": "assistant", "content": response.content})
            results = []
            for block in tool_uses:
                text, is_error = self._run_tool(block.name, block.input)
                result: dict[str, Any] = {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": text,
                }
                if is_error:
                    result["is_error"] = True
                results.append(result)
            messages.append({"role": "user", "content": results})

        raise RuntimeError(
            f"proposer did not submit a harness within {self.max_turns} turns"
        )
