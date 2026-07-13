"""Tests for the codebase layer: git plumbing, command objective, code
proposer, and the full CodebaseLoop against a real (temporary) git repo, with
the LLM replaced by a scripted fake client."""

import subprocess
from pathlib import Path

from meta_harness import (
    CodebaseLoop,
    CodeProposerAgent,
    CommandObjective,
    GitRepo,
)
from tests.conftest import FakeClient, FakeResponse, FakeBlock, tool_call_response


# The evaluation used throughout: score is the integer in value.txt, with a
# secondary metric rewarding short files. Printed as the JSON score protocol.
EVAL_SCRIPT = """\
import json
value = int(open("value.txt").read().strip())
size = len(open("value.txt").read())
print(json.dumps({"score": value, "metrics": {"brevity": -size}}))
"""


def make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "project"
    repo.mkdir()

    def git(*args):
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
            cwd=repo, check=True, capture_output=True,
        )

    git("init", "-q")
    (repo / "value.txt").write_text("1\n")
    (repo / "eval.py").write_text(EVAL_SCRIPT)
    git("add", "-A")
    git("commit", "-q", "-m", "initial")
    return repo


def submit_changes_response(summary: str, rationale: str) -> FakeResponse:
    return FakeResponse(
        content=[
            FakeBlock(
                type="tool_use",
                name="submit_changes",
                id="toolu_submit",
                input={"summary": summary, "rationale": rationale},
            )
        ],
        stop_reason="tool_use",
    )


def objective() -> CommandObjective:
    return CommandObjective(
        command="python eval.py",
        description="Maximize the integer in value.txt; secondary metric rewards brevity.",
        timeout=30,
    )


# -- GitRepo ------------------------------------------------------------------


def test_gitrepo_worktree_commit_roundtrip(tmp_path):
    repo_path = make_repo(tmp_path)
    repo = GitRepo(repo_path)
    head = repo.head()

    ws = repo.add_worktree(tmp_path / "ws", head, branch="meta-harness/test")
    (ws / "value.txt").write_text("9\n")
    sha = repo.commit_all(ws, "bump value")
    assert sha is not None and sha != head

    # No-op commit returns None.
    assert repo.commit_all(ws, "nothing") is None

    repo.remove_worktree(ws)
    # The branch keeps the commit reachable after worktree removal.
    out = subprocess.run(
        ["git", "show", f"{sha}:value.txt"], cwd=repo_path, capture_output=True, text=True
    )
    assert out.stdout.strip() == "9"
    # The main repo HEAD is untouched.
    assert repo.head() == head


# -- CommandObjective -----------------------------------------------------------


def test_command_objective_parses_json_score(tmp_path):
    repo_path = make_repo(tmp_path)
    ev = objective().evaluate(repo_path)
    assert ev.score == 1.0
    assert ev.metrics["brevity"] == -2.0


def test_command_objective_exit_code_fallback(tmp_path):
    ok = CommandObjective("true", "always passes").evaluate(tmp_path)
    assert ok.score == 1.0
    bad = CommandObjective("false", "always fails").evaluate(tmp_path)
    assert bad.score == 0.0
    assert bad.detail["returncode"] == 1


def test_command_objective_format_check_mentions_score(tmp_path):
    repo_path = make_repo(tmp_path)
    text = objective().format_check(repo_path)
    assert "score: 1.0" in text


# -- CodebaseLoop ----------------------------------------------------------------


def test_codebase_loop_end_to_end(tmp_path):
    repo_path = make_repo(tmp_path)
    # Iteration 1: read, edit value 1 -> 5, verify, submit.
    # Iteration 2: edit 5 -> 3 (a regression the loop must record and survive).
    script = [
        tool_call_response("read_file", {"path": "value.txt"}),
        tool_call_response("edit_file", {"path": "value.txt", "old_str": "1", "new_str": "5"}),
        tool_call_response("run_check", {}),
        submit_changes_response("bump value to 5", "eval reads value.txt; higher is better"),
        tool_call_response("edit_file", {"path": "value.txt", "old_str": "5", "new_str": "3"}),
        submit_changes_response("try 3", "testing a lower value"),
    ]
    proposer = CodeProposerAgent(client=FakeClient(script))
    loop = CodebaseLoop(
        repo_path=repo_path,
        proposer=proposer,
        objective=objective(),
        run_dir=tmp_path / "run",
        max_iterations=2,
        seed=0,
    )
    result = loop.run()

    assert result.iterations_run == 2
    assert result.best.evaluation.score == 5.0
    # seed + 2 proposals archived
    assert len(loop.archive) == 3

    # run_check output was fed back to the model with the real score.
    fourth_call_messages = proposer.client.calls[3]["messages"]
    check_results = [
        block["content"]
        for msg in fourth_call_messages
        if isinstance(msg.get("content"), list)
        for block in msg["content"]
        if isinstance(block, dict) and block.get("type") == "tool_result"
    ]
    assert any("score: 5" in t for t in check_results)

    # The target repo's HEAD was never moved.
    seed_entry = [e for e in loop.archive.entries() if e.harness.parent_id is None][0]
    assert GitRepo(repo_path).head() == seed_entry.harness.spec["commit"]

    # Every non-seed harness is a real commit reachable via its branch.
    for entry in loop.archive.entries():
        if entry.harness.parent_id is None:
            continue
        sha = entry.harness.spec["commit"]
        out = subprocess.run(
            ["git", "cat-file", "-t", sha], cwd=repo_path, capture_output=True, text=True
        )
        assert out.stdout.strip() == "commit"
        assert entry.harness.spec["branch"].startswith("meta-harness/")

    # Worktrees are cleaned up.
    assert not any((tmp_path / "run" / "workspaces").iterdir())


def test_codebase_loop_noop_submission_counts_as_stale(tmp_path):
    repo_path = make_repo(tmp_path)
    script = [
        submit_changes_response("no change", "could not find an improvement"),
        submit_changes_response("no change", "still nothing"),
    ]
    loop = CodebaseLoop(
        repo_path=repo_path,
        proposer=CodeProposerAgent(client=FakeClient(script)),
        objective=objective(),
        run_dir=tmp_path / "run",
        max_iterations=5,
        patience=2,
        seed=0,
    )
    result = loop.run()
    assert result.stopped_because == "stagnation"
    assert result.iterations_run == 2
    assert len(loop.archive) == 1  # only the seed; no-ops are not archived

    # No stray meta-harness branches left behind.
    out = subprocess.run(
        ["git", "branch", "--list", "meta-harness/*"],
        cwd=repo_path, capture_output=True, text=True,
    )
    assert out.stdout.strip() == ""

    # The no-op rationales still landed in trace memory.
    rationales = [r.rationale for r in loop.memory.records()]
    assert any("could not find an improvement" in r for r in rationales)


def test_codebase_loop_stops_at_target(tmp_path):
    repo_path = make_repo(tmp_path)
    script = [
        tool_call_response("edit_file", {"path": "value.txt", "old_str": "1", "new_str": "10"}),
        submit_changes_response("bump to 10", "go straight to the target"),
    ]
    loop = CodebaseLoop(
        repo_path=repo_path,
        proposer=CodeProposerAgent(client=FakeClient(script)),
        objective=objective(),
        run_dir=tmp_path / "run",
        max_iterations=5,
        target_score=10.0,
        seed=0,
    )
    result = loop.run()
    assert result.stopped_because == "target_score"
    assert result.iterations_run == 1
    assert result.best.evaluation.score == 10.0


def test_codebase_loop_resumes_from_existing_archive(tmp_path):
    repo_path = make_repo(tmp_path)
    run_dir = tmp_path / "run"

    first = CodebaseLoop(
        repo_path=repo_path,
        proposer=CodeProposerAgent(
            client=FakeClient(
                [
                    tool_call_response(
                        "edit_file", {"path": "value.txt", "old_str": "1", "new_str": "4"}
                    ),
                    submit_changes_response("bump to 4", "first run"),
                ]
            )
        ),
        objective=objective(),
        run_dir=run_dir,
        max_iterations=1,
        seed=0,
    )
    first.run()

    second = CodebaseLoop(
        repo_path=repo_path,
        proposer=CodeProposerAgent(
            client=FakeClient(
                [
                    tool_call_response(
                        "edit_file", {"path": "value.txt", "old_str": "4", "new_str": "8"}
                    ),
                    submit_changes_response("bump to 8", "second run builds on the first"),
                ]
            )
        ),
        objective=objective(),
        run_dir=run_dir,
        max_iterations=1,
        parent_selector=lambda front: max(front, key=lambda e: e.evaluation.score),
        seed=0,
    )
    result = second.run()

    # No duplicate seed; the second run built on the first run's winner.
    assert len(second.archive) == 3
    assert result.best.evaluation.score == 8.0
    best_parent = result.best.harness.parent_id
    assert second.archive.get(best_parent).evaluation.score == 4.0
