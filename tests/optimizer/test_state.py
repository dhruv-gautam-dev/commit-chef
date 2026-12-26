"""Unit tests for ``optimizer.state``.

Purpose:
    Verifies function hashing stability (including CRLF vs LF and indentation),
    JSON serialization/validation, and isolated reads/writes on the
    ``optimizer-state`` Git branch without disturbing ``main``.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from optimizer.state import (
    OptimizerState,
    StateEntry,
    StateError,
    commit_state_to_branch,
    compute_function_hash,
    load_pr_statuses_file,
    load_state_file,
    load_state_from_git,
    reconcile_test_pr_states,
    write_state_file,
)


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)


def _init_temp_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test Bot")
    _git(repo, "config", "user.email", "test@example.com")
    (repo / "README.md").write_text("hello\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "initial commit")
    return repo


def test_compute_function_hash_normalizes_eol_and_indent() -> None:
    src_lf = "def add(a, b):\n    return a + b\n"
    src_crlf_indented = "    def add(a, b):\r\n        return a + b\r\n\r\n"
    assert compute_function_hash(src_lf) == compute_function_hash(src_crlf_indented)


def test_compute_function_hash_changes_on_code_edit() -> None:
    h1 = compute_function_hash("def f(x):\n    return x + 1\n")
    h2 = compute_function_hash("def f(x):\n    return x + 2\n")
    assert h1 != h2


def test_state_entry_validation() -> None:
    with pytest.raises(ValueError, match="Invalid status"):
        StateEntry(
            code_hash="abc",
            file_path="src/a.py",
            qualname="fn",
            status="unknown",  # type: ignore[arg-type]
            reason="bad",
            attempts=1,
        )


def test_state_file_round_trip(tmp_path: Path) -> None:
    state = OptimizerState()
    entry = StateEntry(
        code_hash="hash123",
        file_path="src/sample_app/metrics.py",
        qualname="sum_even_squares",
        status="no_change",
        reason="Already idiomatic.",
        attempts=1,
    )
    state.record(entry)
    path = tmp_path / "state.json"
    write_state_file(state, path)

    loaded = load_state_file(path)
    assert loaded.is_processed("hash123")
    assert loaded.entries["hash123"] == entry


def test_load_state_from_invalid_json_raises() -> None:
    with pytest.raises(StateError, match="Failed to parse"):
        OptimizerState.from_json("{not json")


def test_load_state_from_git_returns_empty_when_branch_missing(tmp_path: Path) -> None:
    repo = _init_temp_repo(tmp_path)
    state = load_state_from_git(repo)
    assert state.entries == {}


def test_commit_state_to_branch_creates_orphan_and_preserves_main(tmp_path: Path) -> None:
    repo = _init_temp_repo(tmp_path)
    state = OptimizerState()
    state.record(
        StateEntry(
            code_hash="h1",
            file_path="src/sample_app/metrics.py",
            qualname="sum_even_squares",
            status="optimized",
            reason="Use generator expression with sum().",
            attempts=1,
            branch="commit-chef/sum-even-squares-h1",
        )
    )

    changed = commit_state_to_branch(repo, state, branch="optimizer-state")
    assert changed is True

    # Committing the exact same state again is a no-op.
    changed_again = commit_state_to_branch(repo, state, branch="optimizer-state")
    assert changed_again is False

    # Active branch is still main and working tree is clean.
    head = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert head == "main"
    assert not (repo / "state.json").exists()

    # Loading back from Git sees the persisted entry.
    loaded = load_state_from_git(repo, branch="optimizer-state")
    assert loaded.is_processed("h1")
    assert loaded.entries["h1"].status == "optimized"


def test_commit_state_refuses_main_branch(tmp_path: Path) -> None:
    repo = _init_temp_repo(tmp_path)
    with pytest.raises(StateError, match="protected branch"):
        commit_state_to_branch(repo, OptimizerState(), branch="main")


def test_test_pr_lifecycle_and_reconciliation(tmp_path: Path) -> None:
    state = OptimizerState()
    state.record(
        StateEntry(
            code_hash="h_open",
            file_path="src/a.py",
            qualname="fn_open",
            status="test_pr_open",
            reason="pending",
            attempts=1,
            branch="commit-chef/test-fn-open-h_open",
        )
    )
    state.record(
        StateEntry(
            code_hash="h_merged",
            file_path="src/a.py",
            qualname="fn_merged",
            status="test_pr_open",
            reason="pending",
            attempts=1,
            branch="commit-chef/test-fn-merged-h_merged",
        )
    )
    state.record(
        StateEntry(
            code_hash="h_closed",
            file_path="src/a.py",
            qualname="fn_closed",
            status="test_pr_open",
            reason="pending",
            attempts=1,
            branch="commit-chef/test-fn-closed-h_closed",
        )
    )
    state.record(
        StateEntry(
            code_hash="h_fail",
            file_path="src/a.py",
            qualname="fn_fail",
            status="test_failed",
            reason="failed 3x",
            attempts=3,
        )
    )

    pr_file = tmp_path / "pr_statuses.json"
    pr_file.write_text(
        '{"h_open": "open", "h_merged": "merged", "h_closed": "closed"}',
        encoding="utf-8",
    )
    statuses = load_pr_statuses_file(pr_file)
    changed = reconcile_test_pr_states(state, statuses)
    assert changed == 2

    assert state.entries["h_open"].status == "test_pr_open"
    assert state.entries["h_merged"].status == "test_merged"
    assert state.entries["h_closed"].status == "test_pr_closed"

    # test_merged becomes eligible again even with the exact same code hash.
    assert state.is_processed("h_open")
    assert state.is_processed("h_closed")
    assert state.is_processed("h_fail")
    assert not state.is_processed("h_merged")
    assert "h_merged" not in state.processed_hashes()

