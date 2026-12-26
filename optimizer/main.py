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
import ast
import json
import re
import sys
import textwrap
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from optimizer.llm import FakeLLMClient, OpenAIOptimizerClient, OptimizerLLM
from optimizer.patcher import PatchError, apply_patch, restore_file
from optimizer.scanner import OptimizerConfig, TargetFunction, load_config, pick_next_target
from optimizer.state import (
    OptimizerState,
    StateEntry,
    load_pr_statuses_file,
    load_state_from_git,
    reconcile_test_pr_states,
    write_state_file,
)
from optimizer.test_writer import build_test_pr_body, build_test_pr_title, run_test_writer
from optimizer.validator import (
    is_function_covered,
    run_baseline_with_coverage,
    validate_change,
)

RunStatus = Literal[
    "optimized",
    "documented",
    "no_change",
    "failed",
    "test_pr_open",
    "test_failed",
    "no_targets",
    "baseline_failed",
]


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
    checked_targets: tuple[dict[str, object], ...] = ()

    def to_json(self) -> str:
        """Serialize this result to formatted UTF-8 JSON."""
        return json.dumps(asdict(self), indent=2) + "\n"


def build_branch_name(target: TargetFunction, prefix: str = "") -> str:
    """Create a safe, unique branch name that can never collide with ``main``."""
    slug = re.sub(r"[^a-z0-9]+", "-", target.qualname.lower()).strip("-") or "function"
    slug = slug[:40].rstrip("-")
    branch = f"commit-chef/{prefix}{slug}-{target.short_hash}"
    if branch in {"main", "master"}:
        raise ValueError(f"Generated unsafe branch name: {branch}")
    return branch


def build_pr_title(
    target: TargetFunction,
    kind: Literal["optimized", "documented"] = "optimized",
) -> str:
    """Return a concise Pull Request title for an optimized or documented function."""
    if kind == "documented":
        return f"docs: add comments to {target.qualname}"
    return f"perf: optimize {target.qualname}"


def build_pr_body(
    target: TargetFunction,
    reason: str,
    attempts: int,
    kind: Literal["optimized", "documented"] = "optimized",
) -> str:
    """Return the Markdown Pull Request description explaining the change."""
    tests_list = ", ".join(f"`{t}`" for t in target.test_files)
    extra_check = (
        "- [x] Executable AST verified identical (docstrings/comments only)\n"
        if kind == "documented"
        else ""
    )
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
        f"{extra_check}"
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


def _optimize_single_target(
    repo_root: Path,
    config: OptimizerConfig,
    llm_client: OptimizerLLM,
    target: TargetFunction,
    attempts_limit: int,
    dry_run: bool,
) -> tuple[RunResult, StateEntry]:
    """Run up to ``attempts_limit`` LLM -> patch -> validate cycles on one target."""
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
            return (
                RunResult(
                    status="no_change",
                    dry_run=dry_run,
                    file_path=target.file_path,
                    qualname=target.qualname,
                    code_hash=target.code_hash,
                    reason=llm_res.reason,
                    attempts=attempt,
                    state_entry=entry.to_dict(),
                ),
                entry,
            )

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
        return (
            RunResult(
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
            ),
            entry,
        )

    failure_reason = last_error or "All optimization attempts failed."
    entry = StateEntry(
        code_hash=target.code_hash,
        file_path=target.file_path,
        qualname=target.qualname,
        status="failed",
        reason=failure_reason,
        attempts=attempts_used,
    )
    return (
        RunResult(
            status="failed",
            dry_run=dry_run,
            file_path=target.file_path,
            qualname=target.qualname,
            code_hash=target.code_hash,
            reason=failure_reason,
            attempts=attempts_used,
            state_entry=entry.to_dict(),
        ),
        entry,
    )


def _has_docstring(target: TargetFunction) -> bool:
    """Return ``True`` if ``target`` already starts with a docstring literal."""
    try:
        snippet = textwrap.dedent(target.body_source.replace("\r\n", "\n")).strip("\n")
        tree = ast.parse(snippet)
        if not tree.body or not isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
            return False
        return ast.get_docstring(tree.body[0]) is not None
    except SyntaxError:
        return False


def _rank_comment_candidates(checked_objects: list[TargetFunction]) -> list[TargetFunction]:
    """Rank checked targets for fallback docs (undocumented first, then longest)."""
    return sorted(
        checked_objects,
        key=lambda t: (int(_has_docstring(t)), -(t.end_line - t.start_line + 1), t.file_path),
    )


def _document_target(
    repo_root: Path,
    config: OptimizerConfig,
    llm_client: OptimizerLLM,
    target: TargetFunction,
    attempts_limit: int,
    dry_run: bool,
) -> tuple[RunResult | None, StateEntry | None, str]:
    """Try adding docstring/inline comments without changing executable behavior.

    Returns ``(result, state_entry, "")`` on success, or ``(None, None, reason)``
    explaining why documentation was skipped or failed.
    """
    comment_fn = getattr(llm_client, "comment", None)
    if comment_fn is None:
        return None, None, "LLM client does not support comment fallback."

    last_error: str | None = None
    for attempt in range(1, attempts_limit + 1):
        llm_res = comment_fn(target, last_error=last_error)
        if not llm_res.changed:
            return None, None, f"LLM declined comment change: {llm_res.reason}"

        try:
            backup = apply_patch(
                repo_root, target, llm_res.updated_code, config, comments_only=True
            )
        except PatchError as exc:
            last_error = f"Patch error: {exc}"
            continue

        validation = validate_change(repo_root, repo_root / target.file_path, config)
        if not validation.ok:
            restore_file(backup)
            last_error = f"{validation.stage} failed:\n{validation.error}"
            continue

        branch_name = build_branch_name(target, prefix="docs-")
        if dry_run:
            restore_file(backup)

        entry = StateEntry(
            code_hash=target.code_hash,
            file_path=target.file_path,
            qualname=target.qualname,
            status="documented",
            reason=llm_res.reason,
            attempts=attempt,
            branch=None if dry_run else branch_name,
        )
        return (
            RunResult(
                status="documented",
                dry_run=dry_run,
                file_path=target.file_path,
                qualname=target.qualname,
                code_hash=target.code_hash,
                reason=llm_res.reason,
                attempts=attempt,
                branch_name=branch_name,
                pr_title=build_pr_title(target, kind="documented"),
                pr_body=build_pr_body(target, llm_res.reason, attempt, kind="documented"),
                state_entry=entry.to_dict(),
            ),
            entry,
            "",
        )
    return None, None, last_error or "All comment fallback attempts failed."


def run_optimizer(
    repo_root: Path,
    config: OptimizerConfig,
    llm_client: OptimizerLLM,
    dry_run: bool = False,
    max_attempts: int | None = None,
    max_functions: int | None = None,
    state: OptimizerState | None = None,
    pr_statuses: dict[str, str] | None = None,
    result_file: Path | None = None,
    state_file: Path | None = None,
) -> RunResult:
    """Execute one commit-chef run: write tests if untested, else optimize.

    Each run picks an unprocessed function, checks via ``pytest-cov`` whether
    that function's body lines are actually executed by tests, and:
      - If NOT tested: runs ``test_writer.py`` for ONLY this function (opens
        at most 1 test-only PR or records ``test_failed`` and stops).
      - If tested: runs the optimize flow (up to ``max_functions`` tested
        targets until 1 is optimized, with optional comment fallback).
    """
    attempts_limit = max_attempts if max_attempts is not None else config.max_attempts
    functions_limit = (
        max_functions if max_functions is not None else config.max_functions_per_run
    )
    if functions_limit < 1:
        raise ValueError("max_functions must be >= 1")

    current_state = (
        state
        if state is not None
        else load_state_from_git(repo_root, branch=config.state_branch)
    )
    reconciled_count = reconcile_test_pr_states(current_state, pr_statuses or {})
    state_export_path = state_file if state_file is not None else None

    # Step 1: Pick the next unprocessed function (even if its file has no tests yet).
    first_target = pick_next_target(
        repo_root=repo_root,
        config=config,
        processed_hashes=current_state.processed_hashes(),
    )
    if first_target is None:
        result = RunResult(
            status="no_targets",
            dry_run=dry_run,
            reason="No unprocessed functions in target files.",
        )
        _export_outputs(
            result,
            current_state,
            result_file,
            state_export_path if reconciled_count > 0 else None,
            dry_run,
        )
        return result

    # Step 2: Run baseline ruff + pytest with coverage (exit code 5 allowed at baseline).
    baseline_cov = run_baseline_with_coverage(repo_root, config)
    if not baseline_cov.validation.ok:
        result = RunResult(
            status="baseline_failed",
            dry_run=dry_run,
            file_path=first_target.file_path,
            qualname=first_target.qualname,
            code_hash=first_target.code_hash,
            reason=(
                f"Baseline {baseline_cov.validation.stage} failed:\n"
                f"{baseline_cov.validation.error}"
            ),
        )
        _export_outputs(
            result,
            current_state,
            result_file,
            state_export_path if reconciled_count > 0 else None,
            dry_run,
        )
        return result

    # Step 3: Check whether THIS function's body lines were executed by tests.
    if not is_function_covered(first_target, baseline_cov.executed_lines, repo_root):
        outcome = run_test_writer(
            repo_root=repo_root,
            target=first_target,
            config=config,
            llm_client=llm_client,
            dry_run=dry_run,
            max_attempts=attempts_limit,
        )
        current_state.record(outcome.state_entry)
        if outcome.ok:
            result = RunResult(
                status="test_pr_open",
                dry_run=dry_run,
                file_path=outcome.test_file,
                qualname=first_target.qualname,
                code_hash=first_target.code_hash,
                reason=outcome.reason,
                attempts=outcome.attempts,
                branch_name=outcome.branch_name,
                pr_title=build_test_pr_title(first_target),
                pr_body=build_test_pr_body(
                    first_target, outcome.test_file, outcome.reason, outcome.attempts
                ),
                state_entry=outcome.state_entry.to_dict(),
            )
        else:
            result = RunResult(
                status="test_failed",
                dry_run=dry_run,
                file_path=first_target.file_path,
                qualname=first_target.qualname,
                code_hash=first_target.code_hash,
                reason=outcome.reason,
                attempts=outcome.attempts,
                state_entry=outcome.state_entry.to_dict(),
            )
        _export_outputs(result, current_state, result_file, state_file, dry_run)
        return result

    # Step 4-6 (tested path): Try up to functions_limit COVERED targets until ONE succeeds.
    checked_summaries: list[dict[str, object]] = []
    checked_objects: list[TargetFunction] = []
    last_result: RunResult | None = None
    target: TargetFunction | None = first_target

    for _ in range(functions_limit):
        if target is None:
            break
        # Never optimize an untested function; stop so the next run writes tests for it.
        if not is_function_covered(target, baseline_cov.executed_lines, repo_root):
            break

        checked_objects.append(target)
        step_result, entry = _optimize_single_target(
            repo_root=repo_root,
            config=config,
            llm_client=llm_client,
            target=target,
            attempts_limit=attempts_limit,
            dry_run=dry_run,
        )
        current_state.record(entry)
        checked_summaries.append(
            {
                "file_path": target.file_path,
                "qualname": target.qualname,
                "status": step_result.status,
                "attempts": step_result.attempts,
                "reason": step_result.reason,
            }
        )

        final_result = RunResult(
            status=step_result.status,
            dry_run=step_result.dry_run,
            file_path=step_result.file_path,
            qualname=step_result.qualname,
            code_hash=step_result.code_hash,
            reason=step_result.reason,
            attempts=step_result.attempts,
            branch_name=step_result.branch_name,
            pr_title=step_result.pr_title,
            pr_body=step_result.pr_body,
            state_entry=step_result.state_entry,
            checked_targets=tuple(checked_summaries),
        )
        last_result = final_result

        if step_result.status == "optimized":
            _export_outputs(final_result, current_state, result_file, state_file, dry_run)
            return final_result

        # No PR generated for this function — immediately move to the next unprocessed target.
        target = pick_next_target(
            repo_root=repo_root,
            config=config,
            processed_hashes=current_state.processed_hashes(),
        )

    # Step 7 (fallback): If no optimization PR was generated, try adding docs/comments to
    # checked functions in priority order (undocumented, longest first).
    if config.enable_comment_fallback and getattr(llm_client, "comment", None) is not None:
        for comment_target in _rank_comment_candidates(checked_objects):
            doc_result, doc_entry, skip_reason = _document_target(
                repo_root=repo_root,
                config=config,
                llm_client=llm_client,
                target=comment_target,
                attempts_limit=attempts_limit,
                dry_run=dry_run,
            )
            if doc_result is not None and doc_entry is not None:
                current_state.record(doc_entry)
                checked_summaries.append(
                    {
                        "file_path": comment_target.file_path,
                        "qualname": comment_target.qualname,
                        "status": doc_result.status,
                        "attempts": doc_result.attempts,
                        "reason": doc_result.reason,
                    }
                )
                final_doc = RunResult(
                    status=doc_result.status,
                    dry_run=doc_result.dry_run,
                    file_path=doc_result.file_path,
                    qualname=doc_result.qualname,
                    code_hash=doc_result.code_hash,
                    reason=doc_result.reason,
                    attempts=doc_result.attempts,
                    branch_name=doc_result.branch_name,
                    pr_title=doc_result.pr_title,
                    pr_body=doc_result.pr_body,
                    state_entry=doc_result.state_entry,
                    checked_targets=tuple(checked_summaries),
                )
                _export_outputs(final_doc, current_state, result_file, state_file, dry_run)
                return final_doc

            checked_summaries.append(
                {
                    "file_path": comment_target.file_path,
                    "qualname": comment_target.qualname,
                    "status": "comment_skipped",
                    "attempts": 0,
                    "reason": skip_reason,
                }
            )

    assert last_result is not None
    final_no_pr = RunResult(
        status=last_result.status,
        dry_run=last_result.dry_run,
        file_path=last_result.file_path,
        qualname=last_result.qualname,
        code_hash=last_result.code_hash,
        reason=last_result.reason,
        attempts=last_result.attempts,
        branch_name=last_result.branch_name,
        pr_title=last_result.pr_title,
        pr_body=last_result.pr_body,
        state_entry=last_result.state_entry,
        checked_targets=tuple(checked_summaries),
    )
    _export_outputs(final_no_pr, current_state, result_file, state_file, dry_run)
    return final_no_pr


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
        help="Override max LLM attempts per function from optimizer.yaml.",
    )
    parser.add_argument(
        "--max-functions",
        type=int,
        default=None,
        help="Override max functions to check per run from optimizer.yaml.",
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
    parser.add_argument(
        "--pr-statuses-file",
        type=Path,
        default=None,
        help="Optional JSON mapping pending test PR code hashes to merged/closed/open.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point returning an OS exit code."""
    args = parse_args(argv)
    repo_root = args.repo_root.resolve()
    config_path = args.config if args.config.is_absolute() else (repo_root / args.config)

    try:
        config = load_config(config_path)
        pr_statuses = (
            load_pr_statuses_file(args.pr_statuses_file)
            if args.pr_statuses_file is not None
            else {}
        )
        llm_client: OptimizerLLM = FakeLLMClient() if args.dry_run else OpenAIOptimizerClient()
        result = run_optimizer(
            repo_root=repo_root,
            config=config,
            llm_client=llm_client,
            dry_run=args.dry_run,
            max_attempts=args.max_attempts,
            max_functions=args.max_functions,
            pr_statuses=pr_statuses,
            result_file=args.result_file,
            state_file=args.state_file,
        )
    except Exception as exc:
        print(f"[commit-chef] ERROR: {exc}", file=sys.stderr)
        return 1

    prefix = "[commit-chef --dry-run]" if result.dry_run else "[commit-chef]"
    if len(result.checked_targets) > 1:
        print(f"{prefix} checked={len(result.checked_targets)}")
        for item in result.checked_targets:
            extra = f" — {item['reason']}" if item["status"] == "comment_skipped" else ""
            print(
                f"{prefix}   - {item['file_path']}::{item['qualname']} -> "
                f"{item['status']} (attempts={item['attempts']}){extra}"
            )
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
