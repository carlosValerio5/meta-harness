"""Test doubles for the Anthropic client.

FakeClient replays a scripted sequence of responses so the proposer's manual
agentic loop can be exercised without network access.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class FakeBlock:
    type: str
    text: str = ""
    id: str = "toolu_test"
    name: str = ""
    input: dict[str, Any] = field(default_factory=dict)


@dataclass
class FakeResponse:
    content: list[FakeBlock]
    stop_reason: str = "end_turn"


def submit_response(spec: dict[str, Any], rationale: str) -> FakeResponse:
    return FakeResponse(
        content=[
            FakeBlock(
                type="tool_use",
                name="submit_harness",
                id="toolu_submit",
                input={"spec_json": json.dumps(spec), "rationale": rationale},
            )
        ],
        stop_reason="tool_use",
    )


def tool_call_response(name: str, tool_input: dict[str, Any]) -> FakeResponse:
    return FakeResponse(
        content=[FakeBlock(type="tool_use", name=name, id="toolu_call", input=tool_input)],
        stop_reason="tool_use",
    )


class _FakeMessages:
    def __init__(self, script: list[FakeResponse], calls: list[dict[str, Any]]):
        self._script = script
        self._calls = calls

    def create(self, **kwargs: Any) -> FakeResponse:
        self._calls.append(kwargs)
        if not self._script:
            raise AssertionError("FakeClient script exhausted")
        return self._script.pop(0)


class FakeClient:
    """Stands in for anthropic.Anthropic; replays scripted responses in order."""

    def __init__(self, script: list[FakeResponse]):
        self.calls: list[dict[str, Any]] = []
        self.messages = _FakeMessages(list(script), self.calls)
