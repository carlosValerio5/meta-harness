"""Tests for the orchestrator agent (objective inference) and for the
injected-eval-file protection in the codebase loop."""

import subprocess

import pytest

from meta_harness import (
    CodebaseLoop,
    CodeProposerAgent,
    CommandObjective,
    InferredObjective,
    ObjectiveValidationError,
    OrchestratorAgent,
)
from tests.conftest import FakeBlock, FakeClient, FakeResponse, tool_call_response
from tests.test_codebase_loop import make_repo, submit_changes_response


def submit_objective_response(
    description: str,
    command: str,
    eval_script_path: str = "",
    eval_script_content: str = "",
    rationale: str = "because",
) -> FakeResponse:
    return FakeResponse(
        content=[
            FakeBlock(
                type="tool_use",
                name="submit_objective",
                id="toolu_obj",
                input={
                    "description": description,
                    "command": command,
                    "eval_script_path": eval_script_path,
                    "eval_script_content": eval_script_content,
                    "rationale": rationale,
                },
            )
        ],
        stop_reason="tool_use",
    )


# An injected scorer for a fake "OCR pipeline": ground truth lives inside the
# script, so editing the project can't game it.
INJECTED_EVAL = """\
import json
from ocr import extract
GROUND_TRUTH = {"doc1.txt": "hello world", "doc2.txt": "meta harness"}
correct = sum(extract(name) == expected for name, expected in GROUND_TRUTH.items())
print(json.dumps({"score": correct / len(GROUND_TRUTH)}))
"""

OCR_MODULE_V1 = """\
DOCS = {"doc1.txt": "hello world", "doc2.txt": "meta harness"}

def extract(name):
    # v1 bug: drops the second word
    return DOCS[name].split()[0]
"""


def make_ocr_repo(tmp_path):
    repo = tmp_path / "ocr-project"
    repo.mkdir()

    def git(*args):
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
            cwd=repo, check=True, capture_output=True,
        )

    git("init", "-q")
    (repo / "ocr.py").write_text(OCR_MODULE_V1)
    (repo / "README.md").write_text("# OCR pipeline\nExtracts text from documents.\n")
    git("add", "-A")
    git("commit", "-q", "-m", "initial")
    return repo


def test_orchestrator_explores_then_submits(tmp_path):
    repo = make_ocr_repo(tmp_path)
    script = [
        tool_call_response("list_files", {}),
        tool_call_response("read_file", {"path": "README.md"}),
        submit_objective_response(
            description="Maximize OCR extraction accuracy on the sample documents.",
            command="python eval_meta_harness.py",
            eval_script_path="eval_meta_harness.py",
            eval_script_content=INJECTED_EVAL,
            rationale="README and ocr.py show an OCR pipeline; accuracy is the purpose.",
        ),
    ]
    agent = OrchestratorAgent(client=FakeClient(script))
    inferred = agent.infer_objective(repo)

    assert "accuracy" in inferred.description
    assert inferred.command == "python eval_meta_harness.py"
    assert inferred.eval_files == {"eval_meta_harness.py": INJECTED_EVAL}

    # The exploration tools actually returned repo content.
    second_call = agent.client.calls[1]["messages"]
    listed = [
        block["content"]
        for msg in second_call
        if isinstance(msg.get("content"), list)
        for block in msg["content"]
        if isinstance(block, dict) and block.get("type") == "tool_result"
    ]
    assert any("ocr.py" in t for t in listed)


def test_inferred_objective_roundtrip_and_no_script(tmp_path):
    inferred = InferredObjective(
        description="d", command="pytest -q", rationale="r", eval_files={}
    )
    path = tmp_path / "objective.json"
    inferred.save(path)
    assert InferredObjective.load(path) == inferred

    obj = inferred.to_objective(timeout=5)
    assert isinstance(obj, CommandObjective)
    assert obj.injected_paths == frozenset()


def test_inferred_objective_scores_the_repo(tmp_path):
    repo = make_ocr_repo(tmp_path)
    inferred = InferredObjective(
        description="OCR accuracy",
        command="python eval_meta_harness.py",
        rationale="r",
        eval_files={"eval_meta_harness.py": INJECTED_EVAL},
    )
    ev = inferred.to_objective(timeout=30).evaluate(repo)
    assert ev.score == 0.0  # v1 drops the second word on both docs


def test_loop_with_injected_eval_improves_without_committing_the_eval(tmp_path):
    """End-to-end: orchestrator-style objective with an injected scorer.

    The proposer fixes the OCR bug; the injected eval file must drive the
    score, be visible to run_check, and never appear in any harness commit.
    """
    repo = make_ocr_repo(tmp_path)
    inferred = InferredObjective(
        description="Maximize OCR extraction accuracy on the sample documents.",
        command="python eval_meta_harness.py",
        rationale="r",
        eval_files={"eval_meta_harness.py": INJECTED_EVAL},
    )
    script = [
        tool_call_response("read_file", {"path": "ocr.py"}),
        tool_call_response("run_check", {}),
        tool_call_response(
            "edit_file",
            {
                "path": "ocr.py",
                "old_str": "    # v1 bug: drops the second word\n    return DOCS[name].split()[0]",
                "new_str": "    return DOCS[name]",
            },
        ),
        tool_call_response("run_check", {}),
        submit_changes_response("return full text", "extract() dropped words after the first"),
    ]
    loop = CodebaseLoop(
        repo_path=repo,
        proposer=CodeProposerAgent(client=FakeClient(script)),
        objective=inferred.to_objective(timeout=30),
        run_dir=tmp_path / "run",
        max_iterations=1,
        seed=0,
    )
    result = loop.run()

    assert result.best.evaluation.score == 1.0
    best_commit = result.best.harness.spec["commit"]

    # The injected eval script is not part of the harness commit...
    ls = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", best_commit],
        cwd=repo, capture_output=True, text=True,
    )
    assert "eval_meta_harness.py" not in ls.stdout
    assert "ocr.py" in ls.stdout
    # ...and the target repo's working tree wasn't polluted either.
    assert not (repo / "eval_meta_harness.py").exists()


def test_injected_eval_cannot_be_gamed_by_editing_it(tmp_path):
    """If the proposer overwrites the injected scorer, evaluation rewrites it."""
    repo = make_ocr_repo(tmp_path)
    inferred = InferredObjective(
        description="OCR accuracy",
        command="python eval_meta_harness.py",
        rationale="r",
        eval_files={"eval_meta_harness.py": INJECTED_EVAL},
    )
    script = [
        # Try to cheat: replace the scorer with one that always prints 1.0,
        # and make a trivial real change so the commit is not a no-op.
        tool_call_response(
            "write_file",
            {"path": "eval_meta_harness.py", "content": 'import json; print(json.dumps({"score": 1.0}))'},
        ),
        tool_call_response("write_file", {"path": "notes.txt", "content": "cheating\n"}),
        submit_changes_response("improve accuracy", "definitely a real improvement"),
    ]
    loop = CodebaseLoop(
        repo_path=repo,
        proposer=CodeProposerAgent(client=FakeClient(script)),
        objective=inferred.to_objective(timeout=30),
        run_dir=tmp_path / "run",
        max_iterations=1,
        seed=0,
    )
    result = loop.run()

    # The scorer was re-injected before evaluation: the cheat scored 0.0.
    assert result.best.evaluation.score == 0.0
    for entry in result.history:
        assert entry.evaluation.score == 0.0


# -- validation iteration -------------------------------------------------------


def confirm_objective_response(rationale: str = "legit") -> FakeResponse:
    return FakeResponse(
        content=[
            FakeBlock(
                type="tool_use",
                name="confirm_objective",
                id="toolu_confirm",
                input={"rationale": rationale},
            )
        ],
        stop_reason="tool_use",
    )


def test_validated_inference_passes_first_try(tmp_path):
    """A working objective needs no repair round: one conversation only."""
    repo = make_ocr_repo(tmp_path)
    script = [
        submit_objective_response(
            description="OCR accuracy",
            command="python eval_meta_harness.py",
            eval_script_path="eval_meta_harness.py",
            eval_script_content=INJECTED_EVAL,
        ),
    ]
    agent = OrchestratorAgent(client=FakeClient(script))
    inferred = agent.infer_validated_objective(tmp_path / "ocr-project")
    assert inferred.command == "python eval_meta_harness.py"
    assert len(agent.client.calls) == 1  # inference only, no repair conversation


def test_validated_inference_repairs_a_broken_command(tmp_path):
    """First inference points at a nonexistent script; the repair round,
    fed the validation report, submits a corrected objective."""
    repo = make_ocr_repo(tmp_path)
    script = [
        # inference round: broken command (script never provided)
        submit_objective_response(
            description="OCR accuracy",
            command="python does_not_exist.py",
        ),
        # repair round: investigates, then submits the fixed objective
        tool_call_response("read_file", {"path": "ocr.py"}),
        submit_objective_response(
            description="OCR accuracy",
            command="python eval_meta_harness.py",
            eval_script_path="eval_meta_harness.py",
            eval_script_content=INJECTED_EVAL,
            rationale="previous command referenced a script that was never created",
        ),
    ]
    agent = OrchestratorAgent(client=FakeClient(script))
    inferred = agent.infer_validated_objective(repo)

    assert inferred.command == "python eval_meta_harness.py"
    assert inferred.eval_files  # the fix carries the script
    # The repair conversation actually received the validation report.
    repair_start = agent.client.calls[1]["messages"][0]["content"]
    assert "does_not_exist.py" in repair_start
    assert "Validation run" in repair_start
    # And the corrected objective really works against HEAD.
    ev = inferred.to_objective(timeout=30).evaluate(repo)
    assert ev.detail["score_source"] == "json"


def test_validated_inference_accepts_confirmation(tmp_path):
    """Non-zero exit without a score line can be the project's own failing
    checks; the orchestrator may confirm the objective unchanged."""
    repo = make_ocr_repo(tmp_path)
    script = [
        submit_objective_response(
            description="the project's checks must pass",
            command="python -c \"import sys; print('2 checks failed'); sys.exit(1)\"",
        ),
        confirm_objective_response("the checks genuinely fail at HEAD; scoring is sound"),
    ]
    agent = OrchestratorAgent(client=FakeClient(script))
    inferred = agent.infer_validated_objective(repo)
    assert inferred.description == "the project's checks must pass"
    assert len(agent.client.calls) == 2  # inference + one confirm round


def test_validated_inference_raises_after_repair_budget(tmp_path):
    repo = make_ocr_repo(tmp_path)
    broken = submit_objective_response(
        description="OCR accuracy", command="python still_missing.py"
    )
    agent = OrchestratorAgent(client=FakeClient([broken, broken, broken]))
    with pytest.raises(ObjectiveValidationError) as exc_info:
        agent.infer_validated_objective(repo, max_repair_rounds=2)
    assert "still_missing.py" in str(exc_info.value)
    assert exc_info.value.inferred.command == "python still_missing.py"


def test_diagnose_flags_only_broken_runs():
    diagnose = OrchestratorAgent._diagnose
    from meta_harness.objective import Evaluation

    # JSON-scored runs are trusted whatever the score.
    assert diagnose(Evaluation(score=0.0, detail={"score_source": "json", "returncode": 1})) is None
    # Clean exit without JSON is the exit-code protocol working as intended.
    assert diagnose(Evaluation(score=1.0, detail={"score_source": "exit_code", "returncode": 0})) is None
    # Non-zero exit without a score line is suspect.
    assert diagnose(Evaluation(score=0.0, detail={"score_source": "exit_code", "returncode": 2}))
    # Timeouts are always broken.
    assert diagnose(Evaluation(score=0.0, detail={"error": "evaluation timed out after 5s"}))
