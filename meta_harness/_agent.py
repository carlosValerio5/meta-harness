"""Shared manual agentic loop used by the proposer and orchestrator agents.

Runs Claude with a tool set until the model calls one of the designated
terminal ("submit") tools, executing every other tool via the caller-provided
``execute_tool`` callback. Handles pause_turn (server-side tool continuation),
refusals, models that stop without submitting, and a hard turn budget.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Sequence


def run_tool_loop(
    *,
    client: Any,
    model: str,
    max_tokens: int,
    max_turns: int,
    system_prompt: str,
    tools: list[dict[str, Any]],
    initial_message: str,
    execute_tool: Callable[[str, dict[str, Any]], tuple[str, bool]],
    submit_tools: str | Sequence[str],
) -> tuple[str, dict[str, Any]]:
    """Drive the agent until it calls one of ``submit_tools``.

    Returns ``(tool_name, tool_input)`` for the terminal call.
    ``execute_tool(name, input) -> (result_text, is_error)`` handles every
    non-terminal tool call.
    """
    terminal = (submit_tools,) if isinstance(submit_tools, str) else tuple(submit_tools)
    messages: list[dict[str, Any]] = [{"role": "user", "content": initial_message}]

    for _ in range(max_turns):
        response = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            thinking={"type": "adaptive"},
            output_config={"effort": "high"},
            system=[
                {
                    "type": "text",
                    "text": system_prompt,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            tools=tools,
            messages=messages,
        )

        if response.stop_reason == "refusal":
            raise RuntimeError("agent request was refused by the model")

        if response.stop_reason == "pause_turn":
            messages.append({"role": "assistant", "content": response.content})
            continue

        tool_uses = [b for b in response.content if b.type == "tool_use"]
        submit = next((b for b in tool_uses if b.name in terminal), None)
        if submit is not None:
            return submit.name, dict(submit.input)

        if response.stop_reason != "tool_use":
            # Stopped without submitting; nudge once per turn.
            messages.append({"role": "assistant", "content": response.content})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"You have not called {' or '.join(terminal)} yet. "
                        "Finish by calling one of them exactly once."
                    ),
                }
            )
            continue

        messages.append({"role": "assistant", "content": response.content})
        results = []
        for block in tool_uses:
            text, is_error = execute_tool(block.name, block.input)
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
        f"agent did not call {' or '.join(terminal)} within {max_turns} turns"
    )


def safe_execute(fn: Callable[[], Any]) -> tuple[str, bool]:
    """Run a tool body; return (text, is_error), surfacing exceptions to the
    model so it can adapt instead of crashing the loop."""
    try:
        result = fn()
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}", True
    if result is None:
        return "ok", False
    return result if isinstance(result, str) else json.dumps(result), False
