"""Tests for the proposer's agentic loop and the full iteration loop,
using a scripted fake in place of the Anthropic client."""

import json

import pytest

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
from tests.conftest import FakeClient, FakeResponse, FakeBlock, submit_response, tool_call_response


def make_proposer(tmp_path, script):
    store = ContextStore(tmp_path / "ctx")
    store.write("notes.md", "the magic number is 7\n")
    return ProposerAgent(context_store=store, client=FakeClient(script)), store


def test_proposer_submits_directly(tmp_path):
    proposer, _ = make_proposer(
        tmp_path, [submit_response({"n": 1}, "start with n=1")]
    )
    proposal = proposer.propose(
        objective_description="maximize n",
        archive=HarnessArchive(tmp_path / "run"),
        memory=TraceMemory(tmp_path / "run" / "memory.jsonl"),
        parent=None,
    )
    assert proposal.spec == {"n": 1}
    assert proposal.rationale == "start with n=1"


def test_proposer_uses_context_tools_before_submitting(tmp_path):
    script = [
        tool_call_response("list_context", {}),
        tool_call_response("read_context", {"path": "notes.md"}),
        submit_response({"n": 7}, "notes.md says the magic number is 7"),
    ]
    proposer, _ = make_proposer(tmp_path, script)
    proposal = proposer.propose(
        objective_description="maximize n",
        archive=HarnessArchive(tmp_path / "run"),
        memory=TraceMemory(tmp_path / "run" / "memory.jsonl"),
        parent=None,
    )
    assert proposal.spec == {"n": 7}

    # The tool results were actually fed back to the model.
    client = proposer.client
    third_call_messages = client.calls[2]["messages"]
    tool_result_texts = [
        block["content"]
        for msg in third_call_messages
        if isinstance(msg.get("content"), list)
        for block in msg["content"]
        if isinstance(block, dict) and block.get("type") == "tool_result"
    ]
    assert any("magic number" in t for t in tool_result_texts)


def test_proposer_surfaces_tool_errors_and_recovers(tmp_path):
    script = [
        tool_call_response("read_context", {"path": "missing.md"}),
        submit_response({"n": 1}, "fallback"),
    ]
    proposer, _ = make_proposer(tmp_path, script)
    proposal = proposer.propose(
        objective_description="maximize n",
        archive=HarnessArchive(tmp_path / "run"),
        memory=TraceMemory(tmp_path / "run" / "memory.jsonl"),
        parent=None,
    )
    assert proposal.spec == {"n": 1}
    second_call_messages = proposer.client.calls[1]["messages"]
    error_results = [
        block
        for msg in second_call_messages
        if isinstance(msg.get("content"), list)
        for block in msg["content"]
        if isinstance(block, dict) and block.get("type") == "tool_result" and block.get("is_error")
    ]
    assert error_results


def test_proposer_raises_on_refusal(tmp_path):
    proposer, _ = make_proposer(
        tmp_path, [FakeResponse(content=[], stop_reason="refusal")]
    )
    with pytest.raises(RuntimeError, match="refused"):
        proposer.propose(
            objective_description="maximize n",
            archive=HarnessArchive(tmp_path / "run"),
            memory=TraceMemory(tmp_path / "run" / "memory.jsonl"),
            parent=None,
        )


def n_objective():
    return FunctionObjective(
        lambda h: Evaluation(
            score=float(h.spec.get("n", 0)),
            metrics={"cost": -float(len(json.dumps(h.spec)))},
        ),
        description="Maximize spec field 'n'; secondary metric is spec brevity.",
    )


def test_loop_runs_iterations_and_tracks_best(tmp_path):
    # Three proposer rounds: n=2, n=5, n=4 (a regression the loop must survive).
    script = [
        submit_response({"n": 2}, "double it"),
        submit_response({"n": 5}, "bigger jump"),
        submit_response({"n": 4}, "step back to test"),
    ]
    proposer, _ = make_proposer(tmp_path, script)
    archive = HarnessArchive(tmp_path / "run")
    memory = TraceMemory(tmp_path / "run" / "memory.jsonl")
    loop = MetaHarnessLoop(
        proposer=proposer,
        objective=n_objective(),
        archive=archive,
        memory=memory,
        max_iterations=3,
        seed=0,
    )
    result = loop.run(initial_harness=Harness(spec={"n": 1}))

    assert result.iterations_run == 3
    assert result.stopped_because == "max_iterations"
    assert result.best.evaluation.score == 5.0
    assert len(archive) == 4  # seed + 3 proposals

    # Lineage: every non-seed harness has a parent that exists in the archive.
    for entry in archive.entries():
        if entry.harness.parent_id is not None:
            assert entry.harness.parent_id in archive

    # Every iteration left a rationale trace.
    rationales = [r.rationale for r in memory.records()]
    assert "bigger jump" in rationales


def test_loop_stops_at_target_score(tmp_path):
    script = [
        submit_response({"n": 3}, "try 3"),
        submit_response({"n": 10}, "try 10"),
    ]
    proposer, _ = make_proposer(tmp_path, script)
    loop = MetaHarnessLoop(
        proposer=proposer,
        objective=n_objective(),
        archive=HarnessArchive(tmp_path / "run"),
        memory=TraceMemory(tmp_path / "run" / "memory.jsonl"),
        max_iterations=10,
        target_score=10.0,
        seed=0,
    )
    result = loop.run(initial_harness=Harness(spec={"n": 1}))
    assert result.stopped_because == "target_score"
    assert result.iterations_run == 2


def test_loop_stops_on_stagnation(tmp_path):
    script = [
        submit_response({"n": 1}, "no change 1"),
        submit_response({"n": 1}, "no change 2"),
    ]
    proposer, _ = make_proposer(tmp_path, script)
    loop = MetaHarnessLoop(
        proposer=proposer,
        objective=n_objective(),
        archive=HarnessArchive(tmp_path / "run"),
        memory=TraceMemory(tmp_path / "run" / "memory.jsonl"),
        max_iterations=10,
        patience=2,
        seed=0,
    )
    result = loop.run(initial_harness=Harness(spec={"n": 5}))
    assert result.stopped_because == "stagnation"
    assert result.iterations_run == 2
