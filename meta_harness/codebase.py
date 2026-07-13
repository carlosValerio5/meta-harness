"""Git plumbing for codebase harnesses.

When meta-harness is plugged into a project, each harness version *is* a git
commit of that project. GitRepo wraps the handful of operations the loop
needs: creating an isolated worktree per iteration, committing whatever the
proposer changed, and cleaning up. Branches named ``meta-harness/...`` keep
every iteration's commit reachable, so the archive's commit SHAs never get
garbage-collected and any harness can be checked out later.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

GIT_IDENTITY = ["-c", "user.name=meta-harness", "-c", "user.email=meta-harness@local"]


class GitError(RuntimeError):
    pass


class GitRepo:
    def __init__(self, path: Path | str):
        self.path = Path(path).resolve()
        if not (self.path / ".git").exists():
            raise GitError(f"{self.path} is not a git repository")

    def _git(self, *args: str, cwd: Path | None = None) -> str:
        proc = subprocess.run(
            ["git", *GIT_IDENTITY, *args],
            cwd=cwd or self.path,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise GitError(
                f"git {' '.join(args)} failed ({proc.returncode}): {proc.stderr.strip()}"
            )
        return proc.stdout

    def head(self) -> str:
        return self._git("rev-parse", "HEAD").strip()

    def is_dirty(self) -> bool:
        return bool(self._git("status", "--porcelain").strip())

    def add_worktree(self, dest: Path | str, commit: str, branch: str | None = None) -> Path:
        """Check out ``commit`` into a new worktree; on ``branch`` if given."""
        dest = Path(dest).resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        if branch is not None:
            self._git("worktree", "add", "-b", branch, str(dest), commit)
        else:
            self._git("worktree", "add", "--detach", str(dest), commit)
        return dest

    def remove_worktree(self, dest: Path | str) -> None:
        self._git("worktree", "remove", "--force", str(Path(dest).resolve()))

    def delete_branch(self, branch: str) -> None:
        self._git("branch", "-D", branch)

    def commit_all(
        self,
        worktree: Path | str,
        message: str,
        exclude: frozenset[str] | set[str] = frozenset(),
    ) -> str | None:
        """Stage and commit everything in ``worktree`` except ``exclude``.

        ``exclude`` holds relative paths (typically the objective's injected
        evaluation files) that must never become part of a harness commit.
        Returns the new commit SHA, or None if nothing (non-excluded) changed.
        """
        worktree = Path(worktree).resolve()
        add_args = ["add", "-A", "--", "."]
        for rel in sorted(exclude):
            add_args.append(f":(exclude){rel}")
        self._git(*add_args, cwd=worktree)

        changed = [
            line
            for line in self._git("status", "--porcelain", cwd=worktree).splitlines()
            if line.strip() and self._porcelain_path(line) not in exclude
        ]
        if not changed:
            return None
        self._git("commit", "-m", message, cwd=worktree)
        return self._git("rev-parse", "HEAD", cwd=worktree).strip()

    @staticmethod
    def _porcelain_path(line: str) -> str:
        path = line[3:]
        if " -> " in path:  # rename entries: "R  old -> new"
            path = path.split(" -> ", 1)[1]
        return path.strip().strip('"')
