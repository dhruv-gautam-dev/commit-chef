"""Processed-function state tracking on the separate ``optimizer-state`` Git branch.

Purpose:
    Prevents commit-chef from re-processing the same unchanged function over and
    over (whether the previous outcome was ``optimized``, ``no_change``, or
    ``failed``).

How it works:
    - Each function is fingerprinted by a SHA-256 hash of its normalized source
      (line endings normalized to ``\\n`` and outer indentation removed).
    - Results live in ``state.json`` on a dedicated orphan branch named
      ``optimizer-state``, keeping ``main`` and feature PRs completely clean.
    - Reading uses ``git show`` so the working tree is never touched or switched.
    - Writing supports both standalone JSON export (for GitHub Actions' isolated
      publishing step) and a temporary Git worktree commit helper.

Architecture role:
    Read by ``main.py`` before calling ``scanner.py`` so already-processed
    hashes are skipped, and updated at the end of every run.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import textwrap
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

StateStatus = Literal[
    "optimized",
    "documented",
    "no_change",
    "failed",
    "test_pr_open",
    "test_merged",
    "test_pr_closed",
    "test_failed",
]
VALID_STATUSES: tuple[StateStatus, ...] = (
    "optimized",
    "documented",
    "no_change",
    "failed",
    "test_pr_open",
    "test_merged",
    "test_pr_closed",
    "test_failed",
)
DEFAULT_STATE_BRANCH = "optimizer-state"
DEFAULT_STATE_FILENAME = "state.json"


class StateError(RuntimeError):
    """Raised when optimizer state cannot be parsed or persisted safely."""


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def compute_function_hash(source: str) -> str:
    """Return a stable SHA-256 hash for a function's source code.

    Normalizing line endings (Windows CRLF vs Linux LF) and outer indentation
    guarantees that the same function produces the exact same hash on a
    developer's Windows machine and on GitHub Actions Linux runners.
    """
    normalized = source.replace("\r\n", "\n").replace("\r", "\n")
    normalized = textwrap.dedent(normalized).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class StateEntry:
    """Record describing the outcome of processing one function version."""

    code_hash: str
    file_path: str
    qualname: str
    status: StateStatus
    reason: str
    attempts: int
    timestamp: str = field(default_factory=utc_now_iso)
    branch: str | None = None

    def __post_init__(self) -> None:
        if self.status not in VALID_STATUSES:
            raise ValueError(f"Invalid status {self.status!r}; expected one of {VALID_STATUSES}")
        if self.attempts < 0:
            raise ValueError("attempts must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        """Serialize this entry into a JSON-compatible dictionary."""
        return {
            "code_hash": self.code_hash,
            "file_path": self.file_path,
            "qualname": self.qualname,
            "status": self.status,
            "reason": self.reason,
            "attempts": self.attempts,
            "timestamp": self.timestamp,
            "branch": self.branch,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StateEntry:
        """Deserialize and validate a ``StateEntry`` from a dictionary."""
        try:
            return cls(
                code_hash=str(data["code_hash"]),
                file_path=str(data["file_path"]),
                qualname=str(data["qualname"]),
                status=data["status"],
                reason=str(data["reason"]),
                attempts=int(data["attempts"]),
                timestamp=str(data.get("timestamp") or utc_now_iso()),
                branch=data.get("branch"),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise StateError(f"Invalid state entry payload: {exc}") from exc


@dataclass
class OptimizerState:
    """Collection of all processed function entries indexed by ``code_hash``."""

    version: int = 1
    entries: dict[str, StateEntry] = field(default_factory=dict)

    def is_processed(self, code_hash: str) -> bool:
        """Return ``True`` if ``code_hash`` should currently be skipped.

        Functions with status ``test_merged`` are intentionally treated as
        eligible so they proceed to optimization even though their code hash
        is unchanged.
        """
        entry = self.entries.get(code_hash)
        return entry is not None and entry.status != "test_merged"

    def processed_hashes(self) -> set[str]:
        """Return hashes that should be skipped during scanning."""
        return {
            code_hash
            for code_hash, entry in self.entries.items()
            if entry.status != "test_merged"
        }

    def pending_test_pr_entries(self) -> list[StateEntry]:
        """Return all entries currently waiting on an open test PR."""
        return [
            entry
            for entry in self.entries.values()
            if entry.status == "test_pr_open" and entry.branch
        ]

    def record(self, entry: StateEntry) -> None:
        """Insert or update a processed function record."""
        self.entries[entry.code_hash] = entry

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full state with deterministic key ordering."""
        sorted_entries = {
            code_hash: self.entries[code_hash].to_dict()
            for code_hash in sorted(self.entries)
        }
        return {"version": self.version, "entries": sorted_entries}

    def to_json(self) -> str:
        """Return formatted UTF-8 JSON for saving to ``state.json``."""
        return json.dumps(self.to_dict(), indent=2, sort_keys=False) + "\n"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OptimizerState:
        """Deserialize and validate an ``OptimizerState`` from a dictionary."""
        if not isinstance(data, dict):
            raise StateError("State JSON root must be an object")
        raw_entries = data.get("entries", {})
        if not isinstance(raw_entries, dict):
            raise StateError("State JSON 'entries' field must be an object")
        entries: dict[str, StateEntry] = {}
        for key, value in raw_entries.items():
            if not isinstance(value, dict):
                raise StateError(f"State entry {key!r} must be an object")
            entry = StateEntry.from_dict(value)
            entries[entry.code_hash] = entry
        version = int(data.get("version", 1))
        return cls(version=version, entries=entries)

    @classmethod
    def from_json(cls, raw: str) -> OptimizerState:
        """Parse JSON text into an ``OptimizerState``."""
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise StateError(f"Failed to parse state JSON: {exc}") from exc
        return cls.from_dict(data)


def load_pr_statuses_file(path: Path) -> dict[str, str]:
    """Load a ``code_hash -> "merged" | "closed" | "open"`` JSON mapping."""
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise StateError(f"Failed to parse PR statuses JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise StateError("PR statuses JSON root must be an object")
    return {str(k): str(v).lower() for k, v in raw.items()}


def reconcile_test_pr_states(state: OptimizerState, pr_statuses: dict[str, str]) -> int:
    """Transition ``test_pr_open`` entries based on GitHub PR outcomes.

    - ``"merged"`` -> ``"test_merged"`` (eligible for optimization with same hash)
    - ``"closed"`` -> ``"test_pr_closed"`` (skipped until code hash changes)
    - ``"open"``   -> kept as ``"test_pr_open"`` (skipped)

    Returns the number of entries whose status changed.
    """
    updated = 0
    for code_hash, pr_state in pr_statuses.items():
        entry = state.entries.get(code_hash)
        if entry is None or entry.status != "test_pr_open":
            continue
        new_status: StateStatus | None = None
        new_reason = entry.reason
        if pr_state == "merged":
            new_status = "test_merged"
            new_reason = "Test PR merged; function is now eligible for optimization."
        elif pr_state == "closed":
            new_status = "test_pr_closed"
            new_reason = "Test PR closed without merging; skipping until code changes."

        if new_status is not None:
            state.record(
                StateEntry(
                    code_hash=entry.code_hash,
                    file_path=entry.file_path,
                    qualname=entry.qualname,
                    status=new_status,
                    reason=new_reason,
                    attempts=entry.attempts,
                    timestamp=utc_now_iso(),
                    branch=entry.branch,
                )
            )
            updated += 1
    return updated


def load_state_file(path: Path) -> OptimizerState:
    """Load state from a JSON file, returning an empty state if it does not exist."""
    if not path.exists():
        return OptimizerState()
    return OptimizerState.from_json(path.read_text(encoding="utf-8"))


def write_state_file(state: OptimizerState, path: Path) -> None:
    """Write ``state`` as formatted JSON to ``path`` (creating parent dirs)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(state.to_json(), encoding="utf-8")


def _run_git(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    """Run a Git command in ``cwd`` without raising automatically."""
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def _git_ref_exists(repo_root: Path, ref: str) -> bool:
    """Return ``True`` if the given Git ref resolves to a commit."""
    result = _run_git(["rev-parse", "--verify", "--quiet", ref], cwd=repo_root)
    return result.returncode == 0


def load_state_from_git(
    repo_root: Path,
    branch: str = DEFAULT_STATE_BRANCH,
    state_filename: str = DEFAULT_STATE_FILENAME,
) -> OptimizerState:
    """Load ``state.json`` from the state branch without touching the working tree.

    Checks ``origin/<branch>`` first (so CI always sees the latest pushed state)
    and falls back to the local ``<branch>``. Returns an empty state if neither
    branch or file exists yet.
    """
    candidates = [f"origin/{branch}:{state_filename}", f"{branch}:{state_filename}"]
    for spec in candidates:
        result = _run_git(["show", spec], cwd=repo_root)
        if result.returncode == 0:
            return OptimizerState.from_json(result.stdout)
    return OptimizerState()


def commit_state_to_branch(
    repo_root: Path,
    state: OptimizerState,
    branch: str = DEFAULT_STATE_BRANCH,
    state_filename: str = DEFAULT_STATE_FILENAME,
    message: str | None = None,
    push: bool = False,
) -> bool:
    """Commit ``state`` onto an isolated branch using a temporary Git worktree.

    Never switches the caller's active branch or modifies files in ``repo_root``.
    Returns ``True`` if a new commit was created, or ``False`` if nothing changed.
    """
    if branch == "main" or branch == "master":
        raise StateError(
            f"Refusing to write optimizer state directly to protected branch {branch!r}"
        )

    commit_message = message or "chore: update optimizer state"
    has_local = _git_ref_exists(repo_root, f"refs/heads/{branch}")
    has_remote = _git_ref_exists(repo_root, f"refs/remotes/origin/{branch}")

    with tempfile.TemporaryDirectory(prefix="commit-chef-state-") as temp_dir:
        worktree_path = Path(temp_dir) / "wt"
        try:
            if has_local:
                add_res = _run_git(["worktree", "add", str(worktree_path), branch], cwd=repo_root)
            elif has_remote:
                add_res = _run_git(
                    ["worktree", "add", "-B", branch, str(worktree_path), f"origin/{branch}"],
                    cwd=repo_root,
                )
            else:
                add_res = _run_git(
                    ["worktree", "add", "--detach", str(worktree_path)], cwd=repo_root
                )
                if add_res.returncode == 0:
                    orphan_res = _run_git(["checkout", "--orphan", branch], cwd=worktree_path)
                    if orphan_res.returncode != 0:
                        raise StateError(
                            f"Failed to create orphan branch {branch!r}: {orphan_res.stderr}"
                        )
                    # Remove tracked files copied from HEAD inside the temp worktree only.
                    _run_git(["rm", "-rf", "--quiet", "."], cwd=worktree_path)

            if add_res.returncode != 0:
                raise StateError(f"Failed to add temporary worktree: {add_res.stderr}")

            target_file = worktree_path / state_filename
            new_content = state.to_json()
            if target_file.exists() and target_file.read_text(encoding="utf-8") == new_content:
                return False

            target_file.write_text(new_content, encoding="utf-8")
            stage_res = _run_git(["add", state_filename], cwd=worktree_path)
            if stage_res.returncode != 0:
                raise StateError(f"Failed to stage {state_filename}: {stage_res.stderr}")

            commit_res = _run_git(["commit", "-m", commit_message], cwd=worktree_path)
            if commit_res.returncode != 0:
                raise StateError(f"Failed to commit optimizer state: {commit_res.stderr}")

            if push:
                push_res = _run_git(["push", "origin", branch], cwd=worktree_path)
                if push_res.returncode != 0:
                    raise StateError(f"Failed to push {branch!r}: {push_res.stderr}")
            return True
        finally:
            _run_git(["worktree", "remove", "--force", str(worktree_path)], cwd=repo_root)
            _run_git(["worktree", "prune"], cwd=repo_root)
