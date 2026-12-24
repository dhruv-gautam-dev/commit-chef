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
import os
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from optimizer.scanner import OptimizerConfig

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


def build_sanitized_env(base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a copy of the environment containing only safe OS/Python vars.

    Uses a strict allowlist (rather than a denylist) so no API keys, GitHub
    tokens, or unexpected secrets can ever leak into ``ruff`` or ``pytest``.
    """
    source = os.environ if base_env is None else base_env
    sanitized: dict[str, str] = {}
    for key, value in source.items():
        if key.upper() in _SAFE_ENV_KEYS:
            sanitized[key] = value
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
) -> ValidationResult:
    env = build_sanitized_env()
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

    if completed.returncode != 0:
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


def run_pytest(
    repo_root: Path,
    timeout_seconds: int = 300,
    max_error_chars: int = 4000,
) -> ValidationResult:
    """Run ``pytest`` in a secret-free subprocess environment."""
    cmd = [sys.executable, "-m", "pytest"]
    return _run_tool(
        command=cmd,
        stage="pytest",
        repo_root=repo_root,
        timeout_seconds=timeout_seconds,
        max_error_chars=max_error_chars,
    )


def run_baseline(repo_root: Path, config: OptimizerConfig) -> ValidationResult:
    """Run baseline Ruff and Pytest checks before modifying any code."""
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
