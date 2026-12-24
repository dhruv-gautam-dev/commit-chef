"""CLI orchestrator for commit-chef (end-to-end daily optimization pipeline).

Purpose:
    Coordinates every module in order so a single command runs the complete,
    safe optimization loop — either locally with ``--dry-run`` or inside GitHub
    Actions with strict secret/token isolation.

How it works (pipeline steps):
    1. Load ``optimizer.yaml`` and read processed hashes from ``optimizer-state``.
    2. Use ``scanner.py`` to pick ONE unprocessed function from a tested file.
    3. Run ``validator.py`` baseline checks (Ruff + Pytest, secret-free env).
       Stop immediately without editing anything if baseline fails.
    4. Loop up to ``max_attempts`` (default 3):
       a. Ask ``llm.py`` (or ``FakeLLMClient`` in ``--dry-run``) for an edit.
       b. If ``changed=False``, record ``no_change`` and stop cleanly.
       c. Apply the edit with ``patcher.py`` (keeps decorators, indent & signature).
       d. Verify syntax, Ruff, and Pytest with ``validator.py``.
       e. On any patch or validation error, restore the file byte-for-byte and
          send the error back to the LLM on the next attempt.
    5. On success, record ``optimized`` (in ``--dry-run``, restore the working
       tree and never push). If all attempts fail, record ``failed``.
    6. Export a structured JSON result (and updated ``state.json``) so the
       GitHub Actions Publish step is the ONLY step holding ``GITHUB_TOKEN``.

Architecture role:
    Entry point (``python -m optimizer.main`` or ``commit-chef`` console script).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from optimizer.llm import FakeLLMClient, OpenAIOptimizerClient, OptimizerLLM
from optimizer.patcher import PatchError, apply_patch, restore_file
from optimizer.scanner import OptimizerConfig, TargetFunction, load_config, pick_next_target
from optimizer.state import (
    OptimizerState,
    StateEntry,
    load_state_from_git,
    write_state_file,
)
from optimizer.validator import run_baseline, validate_change

RunStatus = Literal["optimized", "no_change", "failed", "no_targets", "baseline_failed"]


@dataclass(frozen=True)
class RunResult:
    """JSON-serializable summary exported at the end of a commit-chef run."""

    status: RunStatus
    dry_run: bool
    file_path: str | None = None
    qualname: str | None = None
    code_hash: str | None = None
    reason: str = ""
    attempts: int = 0
    branch_name: str | None = None
    pr_title: str | None = None
    pr_body: str | None = None
    state_entry: dict[str, object] | None = None

    def to_json(self) -> str:
        """Serialize this result to formatted UTF-8 JSON."""
        return json.dumps(asdict(self), indent=2) + "\n"


def build_branch_name(target: TargetFunction) -> str:
    """Create a safe, unique branch name that can never collide with ``main``."""
    slug = re.sub(r"[^a-z0-9]+", "-", target.qualname.lower()).strip("-") or "function"
    slug = slug[:40].rstrip("-")
    branch = f"commit-chef/{slug}-{target.short_hash}"
    if branch in {"main", "master"}:
        raise ValueError(f"Generated unsafe branch name: {branch}")
    return branch


def build_pr_title(target: TargetFunction) -> str:
    """Return a concise Pull Request title for an optimized function."""
    return f"perf(commit-chef): optimize {target.qualname}"


def build_pr_body(target: TargetFunction, reason: str, attempts: int) -> str:
    """Return the Markdown Pull Request description explaining the optimization."""
    tests_list = ", ".join(f"`{t}`" for t in target.test_files)
    return (
        "## Summary\n\n"
        f"{reason.strip()}\n\n"
        "## Target\n\n"
        f"- **File:** `{target.file_path}`\n"
        f"- **Function:** `{target.qualname}`\n"
        f"- **Hash:** `{target.short_hash}`\n"
        f"- **Attempts:** {attempts}\n"
        f"- **Matching tests:** {tests_list}\n\n"
        "## Safety checks\n\n"
        "- [x] Baseline `ruff` and `pytest` passed before editing\n"
        "- [x] Function name, signature, decorators, and indentation preserved via AST checks\n"
        "- [x] Patched file passed syntax, `ruff`, and `pytest` with a sanitized environment\n"
        "- [x] Only the target file was modified\n"
    )


def _export_outputs(
    result: RunResult,
    state: OptimizerState,
    result_file: Path | None,
    state_file: Path | None,
    dry_run: bool,
) -> None:
    if result_file is not None:
        result_file.parent.mkdir(parents=True, exist_ok=True)
        result_file.write_text(result.to_json(), encoding="utf-8")
    if state_file is not None and not dry_run:
        write_state_file(state, state_file)


def run_optimizer(
    repo_root: Path,
    config: OptimizerConfig,
    llm_client: OptimizerLLM,
    dry_run: bool = False,
    max_attempts: int | None = None,
    state: OptimizerState | None = None,
    result_file: Path | None = None,
    state_file: Path | None = None,
) -> RunResult:
    """Execute one complete commit-chef run and return its ``RunResult``."""
    attempts_limit = max_attempts if max_attempts is not None else config.max_attempts
    current_state = (
        state
        if state is not None
        else load_state_from_git(repo_root, branch=config.state_branch)
    )

    # Step 1: Pick ONE unprocessed function from a tested file.
    target = pick_next_target(
        repo_root=repo_root,
        config=config,
        processed_hashes=current_state.processed_hashes(),
    )
    if target is None:
        result = RunResult(
            status="no_targets",
            dry_run=dry_run,
            reason="No unprocessed functions in tested target files.",
        )
        _export_outputs(result, current_state, result_file, state_file, dry_run)
        return result

    # Step 2: Run baseline ruff and pytest before touching anything.
    baseline = run_baseline(repo_root, config)
    if not baseline.ok:
        result = RunResult(
            status="baseline_failed",
            dry_run=dry_run,
            file_path=target.file_path,
            qualname=target.qualname,
            code_hash=target.code_hash,
            reason=f"Baseline {baseline.stage} failed:\n{baseline.error}",
        )
        _export_outputs(result, current_state, result_file, state_file, dry_run)
        return result

    # Step 3-6: Ask LLM, patch, validate, retry up to max_attempts.
    last_error: str | None = None
    attempts_used = 0
    for attempt in range(1, attempts_limit + 1):
        attempts_used = attempt
        llm_res = llm_client.optimize(target, last_error=last_error)

        if not llm_res.changed:
            entry = StateEntry(
                code_hash=target.code_hash,
                file_path=target.file_path,
                qualname=target.qualname,
                status="no_change",
                reason=llm_res.reason,
                attempts=attempt,
            )
            current_state.record(entry)
            result = RunResult(
                status="no_change",
                dry_run=dry_run,
                file_path=target.file_path,
                qualname=target.qualname,
                code_hash=target.code_hash,
                reason=llm_res.reason,
                attempts=attempt,
                state_entry=entry.to_dict(),
            )
            _export_outputs(result, current_state, result_file, state_file, dry_run)
            return result

        try:
            backup = apply_patch(repo_root, target, llm_res.updated_code, config)
        except PatchError as exc:
            last_error = f"Patch error: {exc}"
            continue

        validation = validate_change(repo_root, repo_root / target.file_path, config)
        if not validation.ok:
            restore_file(backup)
            last_error = f"{validation.stage} failed:\n{validation.error}"
            continue

        # Success!
        branch_name = build_branch_name(target)
        if dry_run:
            # Keep the developer's working tree completely clean during --dry-run.
            restore_file(backup)

        entry = StateEntry(
            code_hash=target.code_hash,
            file_path=target.file_path,
            qualname=target.qualname,
            status="optimized",
            reason=llm_res.reason,
            attempts=attempt,
            branch=None if dry_run else branch_name,
        )
        current_state.record(entry)
        result = RunResult(
            status="optimized",
            dry_run=dry_run,
            file_path=target.file_path,
            qualname=target.qualname,
            code_hash=target.code_hash,
            reason=llm_res.reason,
            attempts=attempt,
            branch_name=branch_name,
            pr_title=build_pr_title(target),
            pr_body=build_pr_body(target, llm_res.reason, attempt),
            state_entry=entry.to_dict(),
        )
        _export_outputs(result, current_state, result_file, state_file, dry_run)
        return result

    # All attempts exhausted: record `failed` so we don't retry forever.
    failure_reason = last_error or "All optimization attempts failed."
    entry = StateEntry(
        code_hash=target.code_hash,
        file_path=target.file_path,
        qualname=target.qualname,
        status="failed",
        reason=failure_reason,
        attempts=attempts_used,
    )
    current_state.record(entry)
    result = RunResult(
        status="failed",
        dry_run=dry_run,
        file_path=target.file_path,
        qualname=target.qualname,
        code_hash=target.code_hash,
        reason=failure_reason,
        attempts=attempts_used,
        state_entry=entry.to_dict(),
    )
    _export_outputs(result, current_state, result_file, state_file, dry_run)
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for ``commit-chef``."""
    parser = argparse.ArgumentParser(
        prog="commit-chef",
        description="Optimize ONE Python function per day with OpenAI, ruff, and pytest.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("optimizer.yaml"),
        help="Path to optimizer.yaml (default: optimizer.yaml).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path("."),
        help="Repository root directory (default: current directory).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Use a fake offline LLM response, restore files after verification, and do not push.",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=None,
        help="Override max LLM attempts from optimizer.yaml.",
    )
    parser.add_argument(
        "--result-file",
        type=Path,
        default=None,
        help="Optional path to write the structured JSON run result.",
    )
    parser.add_argument(
        "--state-file",
        type=Path,
        default=None,
        help="Optional path to write the updated state.json (skipped on --dry-run).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point returning an OS exit code."""
    args = parse_args(argv)
    repo_root = args.repo_root.resolve()
    config_path = args.config if args.config.is_absolute() else (repo_root / args.config)

    try:
        config = load_config(config_path)
        llm_client: OptimizerLLM = FakeLLMClient() if args.dry_run else OpenAIOptimizerClient()
        result = run_optimizer(
            repo_root=repo_root,
            config=config,
            llm_client=llm_client,
            dry_run=args.dry_run,
            max_attempts=args.max_attempts,
            result_file=args.result_file,
            state_file=args.state_file,
        )
    except Exception as exc:
        print(f"[commit-chef] ERROR: {exc}", file=sys.stderr)
        return 1

    prefix = "[commit-chef --dry-run]" if result.dry_run else "[commit-chef]"
    print(f"{prefix} status={result.status} attempts={result.attempts}")
    if result.file_path and result.qualname:
        print(f"{prefix} target={result.file_path}::{result.qualname}")
    if result.reason:
        print(f"{prefix} reason={result.reason}")
    if result.branch_name:
        print(f"{prefix} branch={result.branch_name}")

    return 1 if result.status == "baseline_failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
