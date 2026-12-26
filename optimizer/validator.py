"""Syntax, Ruff, and Pytest validator with strict environment sanitization.

Purpose:
    Proves that the repository is healthy before any edit (baseline) and proves
    that every LLM-generated patch keeps valid syntax, passes Ruff lint checks,
    and passes the full pytest suite.

How it works:
    1. Builds a strict allowlist environment via ``build_sanitized_env()`` so
       ``OPENAI_API_KEY``, ``GITHUB_TOKEN``, ``GH_TOKEN``, and any other secret
       variables are NEVER visible inside ``ruff`` or ``pytest`` subprocesses.
    2. Runs ``ast.parse`` syntax validation before spawning any subprocess.
    3. Invokes ``ruff`` and ``pytest`` via ``sys.executable -m ...`` so it works
       identically inside virtual environments on Windows and Linux.
    4. Captures and truncates failure output to ``max_error_chars`` (keeping the
       tail where tracebacks and assertion summaries appear) for LLM retries.

Architecture role:
    Called twice by ``main.py``: once for the baseline gate (stop immediately
    if failing) and once after each ``patcher.py`` edit inside the retry loop.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from optimizer.scanner import OptimizerConfig, TargetFunction

ValidationStage = Literal["ok", "syntax", "ruff", "pytest"]

# Strict allowlist of OS/runtime env vars safe to pass to ruff and pytest.
# Anything not listed here (OPENAI_*, GITHUB_TOKEN, GH_TOKEN, secrets, etc.)
# is excluded automatically.
_SAFE_ENV_KEYS: frozenset[str] = frozenset(
    {
        "PATH",
        "PATHEXT",
        "COMSPEC",
        "SYSTEMROOT",
        "SYSTEMDRIVE",
        "WINDIR",
        "TEMP",
        "TMP",
        "TMPDIR",
        "HOME",
        "USERPROFILE",
        "HOMEDRIVE",
        "HOMEPATH",
        "APPDATA",
        "LOCALAPPDATA",
        "PROGRAMFILES",
        "PROGRAMFILES(X86)",
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TERM",
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONIOENCODING",
        "PYTHONUTF8",
        "PYTHONNOUSERSITE",
        "PYTHONDONTWRITEBYTECODE",
        "CI",
    }
)


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of a syntax check, Ruff check, Pytest run, or full pipeline."""

    ok: bool
    stage: ValidationStage
    error: str = ""


@dataclass(frozen=True)
class CoverageResult:
    """Outcome of a pytest run with ``pytest-cov`` line coverage data."""

    validation: ValidationResult
    executed_lines: dict[str, set[int]]


def _normalize_cov_path(path: str | Path) -> str:
    """Normalize a file path for cross-platform coverage dictionary lookups."""
    return os.path.normcase(str(Path(path).resolve()))


def build_sanitized_env(
    base_env: Mapping[str, str] | None = None,
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return a copy of the environment containing only safe OS/Python vars.

    Uses a strict allowlist (rather than a denylist) so no API keys, GitHub
    tokens, or unexpected secrets can ever leak into ``ruff`` or ``pytest``.
    ``extra_env`` is reserved for non-secret temp paths such as ``COVERAGE_FILE``.
    """
    source = os.environ if base_env is None else base_env
    sanitized: dict[str, str] = {}
    for key, value in source.items():
        if key.upper() in _SAFE_ENV_KEYS:
            sanitized[key] = value
    if extra_env:
        sanitized.update(extra_env)
    # Force deterministic UTF-8 output across Windows consoles and Linux runners.
    sanitized.setdefault("PYTHONUTF8", "1")
    sanitized.setdefault("PYTHONIOENCODING", "utf-8")
    return sanitized


def _truncate_output(text: str, max_chars: int) -> str:
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return "...(truncated)...\n" + cleaned[-max_chars:]


def check_syntax(file_path: Path) -> ValidationResult:
    """Verify ``file_path`` parses cleanly as Python without executing it."""
    try:
        source = file_path.read_text(encoding="utf-8")
        ast.parse(source, filename=str(file_path))
    except (OSError, UnicodeDecodeError, SyntaxError) as exc:
        return ValidationResult(ok=False, stage="syntax", error=f"Syntax check failed: {exc}")
    return ValidationResult(ok=True, stage="ok")


def _run_tool(
    command: list[str],
    stage: ValidationStage,
    repo_root: Path,
    timeout_seconds: int,
    max_error_chars: int,
    ok_returncodes: tuple[int, ...] = (0,),
    extra_env: Mapping[str, str] | None = None,
) -> ValidationResult:
    env = build_sanitized_env(extra_env=extra_env)
    try:
        completed = subprocess.run(
            command,
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return ValidationResult(
            ok=False,
            stage=stage,
            error=f"{stage} timed out after {timeout_seconds} seconds",
        )
    except OSError as exc:
        return ValidationResult(ok=False, stage=stage, error=f"Failed to run {stage}: {exc}")

    if completed.returncode not in ok_returncodes:
        combined = "\n".join(part for part in (completed.stdout, completed.stderr) if part.strip())
        raw_error = combined or f"{stage} exited with code {completed.returncode}"
        message = _truncate_output(raw_error, max_error_chars)
        return ValidationResult(ok=False, stage=stage, error=message)
    return ValidationResult(ok=True, stage="ok")


def run_ruff(
    repo_root: Path,
    target_paths: list[str] | None = None,
    timeout_seconds: int = 60,
    max_error_chars: int = 4000,
) -> ValidationResult:
    """Run ``ruff check`` in a secret-free subprocess environment."""
    cmd = [sys.executable, "-m", "ruff", "check"]
    if target_paths:
        cmd.extend(target_paths)
    return _run_tool(
        command=cmd,
        stage="ruff",
        repo_root=repo_root,
        timeout_seconds=timeout_seconds,
        max_error_chars=max_error_chars,
    )


def run_ruff_fix(
    repo_root: Path,
    target_paths: list[str],
    timeout_seconds: int = 60,
    max_error_chars: int = 4000,
) -> ValidationResult:
    """Run safe ``ruff check --fix`` on explicit ``target_paths`` only (sanitized env).

    Never passes ``--unsafe-fixes`` and refuses empty ``target_paths`` so it
    can only clean trivial LLM slips (e.g. unused or unsorted imports) in the
    target file. Exit code ``1`` is allowed because unfixable errors are
    caught by the strict ``run_ruff`` check immediately afterward.
    """
    if not target_paths:
        raise ValueError("run_ruff_fix requires explicit target_paths")
    cmd = [sys.executable, "-m", "ruff", "check", "--fix", *target_paths]
    return _run_tool(
        command=cmd,
        stage="ruff",
        repo_root=repo_root,
        timeout_seconds=timeout_seconds,
        max_error_chars=max_error_chars,
        ok_returncodes=(0, 1),
    )


def run_pytest(
    repo_root: Path,
    test_paths: list[str] | None = None,
    allow_no_tests: bool = False,
    timeout_seconds: int = 300,
    max_error_chars: int = 4000,
) -> ValidationResult:
    """Run ``pytest`` in a secret-free subprocess environment.

    When ``allow_no_tests=True``, pytest exit code ``5`` (no tests collected)
    is treated as OK — used at baseline so repos with no tests yet can let
    ``test_writer.py`` generate their first test file.
    """
    cmd = [sys.executable, "-m", "pytest"]
    if test_paths:
        cmd.extend(test_paths)
    ok_codes = (0, 5) if allow_no_tests else (0,)
    return _run_tool(
        command=cmd,
        stage="pytest",
        repo_root=repo_root,
        timeout_seconds=timeout_seconds,
        max_error_chars=max_error_chars,
        ok_returncodes=ok_codes,
    )


def _parse_coverage_json(json_path: Path, repo_root: Path) -> dict[str, set[int]]:
    """Parse a ``coverage.py`` JSON report into normalized path -> executed lines."""
    if not json_path.exists():
        return {}
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}

    files_data = payload.get("files", {})
    if not isinstance(files_data, dict):
        return {}

    result: dict[str, set[int]] = {}
    for raw_path, info in files_data.items():
        if not isinstance(info, dict):
            continue
        candidate = Path(raw_path)
        if not candidate.is_absolute():
            candidate = repo_root / candidate
        norm = _normalize_cov_path(candidate)
        executed = info.get("executed_lines", [])
        if isinstance(executed, list):
            result[norm] = {int(ln) for ln in executed if isinstance(ln, int)}
    return result


def run_pytest_with_coverage(
    repo_root: Path,
    cov_targets: list[str],
    test_paths: list[str] | None = None,
    allow_no_tests: bool = False,
    timeout_seconds: int = 300,
    max_error_chars: int = 4000,
) -> CoverageResult:
    """Run ``pytest`` with ``pytest-cov`` in a sanitized env and return line coverage.

    All coverage artifacts (``.coverage`` and ``coverage.json``) are written
    inside a temporary directory so the repository working tree stays clean.
    """
    with tempfile.TemporaryDirectory(prefix="commit-chef-cov-") as temp_dir:
        cov_data_file = Path(temp_dir) / ".coverage"
        cov_json_file = Path(temp_dir) / "coverage.json"

        cmd = [sys.executable, "-m", "pytest"]
        for cov_target in cov_targets:
            cmd.append(f"--cov={cov_target}")
        cmd.append(f"--cov-report=json:{cov_json_file}")
        if test_paths:
            cmd.extend(test_paths)

        ok_codes = (0, 5) if allow_no_tests else (0,)
        validation = _run_tool(
            command=cmd,
            stage="pytest",
            repo_root=repo_root,
            timeout_seconds=timeout_seconds,
            max_error_chars=max_error_chars,
            ok_returncodes=ok_codes,
            extra_env={"COVERAGE_FILE": str(cov_data_file)},
        )
        if not validation.ok:
            return CoverageResult(validation=validation, executed_lines={})

        executed = _parse_coverage_json(cov_json_file, repo_root)
        return CoverageResult(validation=validation, executed_lines=executed)


def is_function_covered(
    target: TargetFunction,
    executed_lines: Mapping[str, set[int]],
    repo_root: Path,
) -> bool:
    """Return ``True`` iff at least one executable body line of ``target`` ran."""
    if not target.body_lines:
        return False
    norm_path = _normalize_cov_path(repo_root / target.file_path)
    file_lines = executed_lines.get(norm_path, set())
    return bool(set(target.body_lines) & file_lines)


def run_baseline(repo_root: Path, config: OptimizerConfig) -> ValidationResult:
    """Run baseline Ruff and Pytest checks (exit code 5 allowed at baseline)."""
    ruff_res = run_ruff(
        repo_root=repo_root,
        target_paths=None,
        timeout_seconds=config.ruff_timeout_seconds,
        max_error_chars=config.max_error_chars,
    )
    if not ruff_res.ok:
        return ruff_res

    return run_pytest(
        repo_root=repo_root,
        allow_no_tests=True,
        timeout_seconds=config.pytest_timeout_seconds,
        max_error_chars=config.max_error_chars,
    )


def run_baseline_with_coverage(repo_root: Path, config: OptimizerConfig) -> CoverageResult:
    """Run baseline Ruff + Pytest with coverage over ``target_dirs`` in one pass.

    Treats pytest exit code ``5`` (no tests collected) as OK with zero coverage
    so untested functions are routed cleanly to ``test_writer.py``.
    """
    ruff_res = run_ruff(
        repo_root=repo_root,
        target_paths=None,
        timeout_seconds=config.ruff_timeout_seconds,
        max_error_chars=config.max_error_chars,
    )
    if not ruff_res.ok:
        return CoverageResult(validation=ruff_res, executed_lines={})

    cov_targets = [str(d) for d in config.target_dirs if (repo_root / d).is_dir()]
    if not cov_targets:
        cov_targets = ["."]

    return run_pytest_with_coverage(
        repo_root=repo_root,
        cov_targets=cov_targets,
        allow_no_tests=True,
        timeout_seconds=config.pytest_timeout_seconds,
        max_error_chars=config.max_error_chars,
    )


def validate_change(
    repo_root: Path,
    target_file: Path,
    config: OptimizerConfig,
) -> ValidationResult:
    """Validate a patched file: syntax check, then Ruff, then full Pytest suite."""
    syntax_res = check_syntax(target_file)
    if not syntax_res.ok:
        return syntax_res

    rel_target = str(target_file.resolve().relative_to(repo_root.resolve()))
    ruff_res = run_ruff(
        repo_root=repo_root,
        target_paths=[rel_target],
        timeout_seconds=config.ruff_timeout_seconds,
        max_error_chars=config.max_error_chars,
    )
    if not ruff_res.ok:
        return ruff_res

    return run_pytest(
        repo_root=repo_root,
        timeout_seconds=config.pytest_timeout_seconds,
        max_error_chars=config.max_error_chars,
    )
