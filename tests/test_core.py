"""Unit tests for the non-LLM components."""

import pytest

from meta_harness import (
    ContextStore,
    Evaluation,
    Harness,
    HarnessArchive,
    TraceMemory,
    TraceRecord,
)
from meta_harness.objective import dominates


def test_harness_roundtrip_and_lineage():
    parent = Harness(spec={"prompt": "v1"})
    child = parent.child({"prompt": "v2"}, note="tweak")
    assert child.parent_id == parent.id
    assert child.iteration == parent.iteration + 1
    assert Harness.from_json(child.to_json()) == child


def test_dominates():
    assert dominates({"score": 2, "cost": -1}, {"score": 1, "cost": -1})
    assert not dominates({"score": 1, "cost": -1}, {"score": 1, "cost": -1})
    # trade-off: neither dominates
    assert not dominates({"score": 2, "cost": -5}, {"score": 1, "cost": -1})
    assert not dominates({"score": 1, "cost": -1}, {"score": 2, "cost": -5})


def test_archive_best_and_pareto_front(tmp_path):
    archive = HarnessArchive(tmp_path)
    a = Harness(spec={"v": "a"})
    b = Harness(spec={"v": "b"})
    c = Harness(spec={"v": "c"})
    archive.add(a, Evaluation(score=1.0, metrics={"cost": -1.0}))
    archive.add(b, Evaluation(score=2.0, metrics={"cost": -5.0}))
    archive.add(c, Evaluation(score=0.5, metrics={"cost": -5.0}))  # dominated by both

    assert archive.best().harness.id == b.id
    front_ids = {e.harness.id for e in archive.pareto_front()}
    assert front_ids == {a.id, b.id}

    # persists across a reopen
    reopened = HarnessArchive(tmp_path)
    assert len(reopened) == 3
    assert a.id in reopened
    summary = reopened.summary()
    assert "[pareto]" in summary


def test_trace_memory_roundtrip(tmp_path):
    memory = TraceMemory(tmp_path / "memory.jsonl")
    memory.append(TraceRecord(iteration=0, harness_id="h0", parent_id=None, rationale="seed", score=1.0))
    memory.append(TraceRecord(iteration=1, harness_id="h1", parent_id="h0", rationale="improved X", score=2.0))
    records = list(memory.records())
    assert [r.harness_id for r in records] == ["h0", "h1"]
    assert "improved X" in memory.summary(last_n=1)
    assert "seed" not in memory.summary(last_n=1)


def test_context_store_read_grep_and_escape(tmp_path):
    store = ContextStore(tmp_path / "ctx")
    store.write("docs/a.md", "alpha\nneedle here\n")
    store.write("docs/b.md", "beta\n")

    paths = [f["path"] for f in store.list_files()]
    assert paths == ["docs/a.md", "docs/b.md"]

    assert store.read("docs/a.md").startswith("alpha")
    hits = store.grep("needle")
    assert len(hits) == 1 and hits[0]["path"] == "docs/a.md" and hits[0]["line"] == 2

    with pytest.raises(ValueError):
        store.read("../outside.txt")


def test_context_store_truncates_long_reads(tmp_path):
    store = ContextStore(tmp_path / "ctx")
    store.write("big.txt", "x" * (ContextStore.MAX_READ_CHARS + 100))
    chunk = store.read("big.txt")
    assert "[truncated" in chunk
    tail = store.read("big.txt", offset=ContextStore.MAX_READ_CHARS)
    assert tail == "x" * 100
