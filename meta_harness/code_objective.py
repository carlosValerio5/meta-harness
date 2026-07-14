"""Objectives that score a checkout of the target codebase.

A WorkspaceObjective evaluates a *directory* (a git worktree of one harness
commit) rather than a spec dict. CommandObjective is the workhorse: run any
shell command in the workspace — a test suite, a benchmark script, a linter
pipeline — and turn its outcome into an Evaluation.

Score protocol, in order of precedence:
1. If the command's last non-empty stdout line is a JSON object with a
   ``score`` field (optionally ``metrics``), that is used. This lets a
   benchmark script report rich, multi-dimensional results for the Pareto
   front, e.g. ``{"score": 0.83, "metrics": {"speed": -12.4}}``.
2. Otherwise exit code 0 scores 1.0 and any failure scores 0.0.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Protocol, runtime_checkable

from meta_harness.objective import Evaluation

_TAIL = 4000  # chars of stdout/stderr kept in the evaluation detail


@runtime_checkable
class WorkspaceObjective(Protocol):
    def evaluate(self, workspace: Path) -> Evaluation: ...

    def describe(self) -> str: ...


class CommandObjective:
    def __init__(
        self,
        command: str | list[str],
        description: str,
        timeout: float = 600.0,
        inject: dict[str, str] | None = None,
    ):
        """``inject`` maps relative paths to file contents written into the
        workspace right before every evaluation. Use it for evaluation
        scripts that are not part of the project: they are (re)written on
        each run and excluded from harness commits, so the proposer can
        neither edit nor game them."""
        self.command = command
        self.description = description
        self.timeout = timeout
        self.inject = dict(inject or {})

    @property
    def injected_paths(self) -> frozenset[str]:
        return frozenset(self.inject)

    def describe(self) -> str:
        return self.description

    def _write_inject(self, workspace: Path) -> None:
        for rel, content in self.inject.items():
            path = Path(workspace) / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)

    def evaluate(self, workspace: Path) -> Evaluation:
        self._write_inject(workspace)
        try:
            proc = subprocess.run(
                self.command,
                cwd=workspace,
                shell=isinstance(self.command, str),
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
        except subprocess.TimeoutExpired:
            return Evaluation(
                score=0.0,
                detail={"error": f"evaluation timed out after {self.timeout}s"},
            )

        detail = {
            "returncode": proc.returncode,
            "stdout_tail": proc.stdout[-_TAIL:],
            "stderr_tail": proc.stderr[-_TAIL:],
        }

        parsed = self._parse_score_line(proc.stdout)
        if parsed is not None:
            detail["score_source"] = "json"
            return Evaluation(
                score=float(parsed["score"]),
                metrics={k: float(v) for k, v in parsed.get("metrics", {}).items()},
                detail=detail,
            )
        detail["score_source"] = "exit_code"
        return Evaluation(score=1.0 if proc.returncode == 0 else 0.0, detail=detail)

    @staticmethod
    def _parse_score_line(stdout: str) -> dict | None:
        for line in reversed(stdout.splitlines()):
            line = line.strip()
            if not line:
                continue
            if line.startswith("{"):
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    return None
                if isinstance(data, dict) and "score" in data:
                    return data
            return None
        return None

    def format_check(self, workspace: Path) -> str:
        """Run the evaluation and render it as text for the proposer's
        run_check tool."""
        ev = self.evaluate(workspace)
        parts = [f"score: {ev.score}"]
        if ev.metrics:
            parts.append("metrics: " + json.dumps(ev.metrics))
        for key in ("returncode", "error"):
            if key in ev.detail:
                parts.append(f"{key}: {ev.detail[key]}")
        for key in ("stdout_tail", "stderr_tail"):
            if ev.detail.get(key):
                parts.append(f"--- {key} ---\n{ev.detail[key]}")
        return "\n".join(parts)
