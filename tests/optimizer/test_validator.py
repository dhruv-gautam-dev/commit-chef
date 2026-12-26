"""Unit tests for ``optimizer.validator``.

Purpose:
    Verifies that secret environment variables (OpenAI keys, GitHub tokens, and
    arbitrary secrets) are stripped from subprocess environments, and tests
    syntax checking plus mocked Ruff/Pytest failure truncation.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import patch

from optimizer.scanner import OptimizerConfig, TargetFunction
from optimizer.validator import (
    _normalize_cov_path,
    build_sanitized_env,
    check_syntax,
    is_function_covered,
    run_baseline,
    run_pytest,
    validate_change,
)


def test_build_sanitized_env_strips_secrets() -> None:
    dirty = {
        "PATH": "/usr/bin",
        "SYSTEMROOT": "C:\\Windows",
        "OPENAI_API_KEY": "sk-secret",
        "OPENAI_MODEL": "gpt-4o-mini",
        "GITHUB_TOKEN": "ghp_secret",
        "GH_TOKEN": "ghp_other",
        "CUSTOM_SECRET": "top-secret",
        "VIRTUAL_ENV": "/repo/.venv",
    }
    clean = build_sanitized_env(dirty)
    assert clean["PATH"] == "/usr/bin"
    assert clean["VIRTUAL_ENV"] == "/repo/.venv"
    assert "OPENAI_API_KEY" not in clean
    assert "OPENAI_MODEL" not in clean
    assert "GITHUB_TOKEN" not in clean
    assert "GH_TOKEN" not in clean
    assert "CUSTOM_SECRET" not in clean


def test_check_syntax_ok_and_error(tmp_path: Path) -> None:
    good = tmp_path / "good.py"
    good.write_text("def f(x: int) -> int:\n    return x\n", encoding="utf-8")
    assert check_syntax(good).ok

    bad = tmp_path / "bad.py"
    bad.write_text("def f(x:\n    return x\n", encoding="utf-8")
    res = check_syntax(bad)
    assert not res.ok
    assert res.stage == "syntax"


def test_run_pytest_passes_sanitized_env_and_truncates_output(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-do-not-leak")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp-do-not-leak")

    long_output = "X" * 200 + "ASSERTION_TAIL"
    captured: dict[str, object] = {}

    def fake_run(cmd, cwd, env, **kwargs):
        captured["env"] = env
        return subprocess.CompletedProcess(cmd, returncode=1, stdout=long_output, stderr="")

    with patch("optimizer.validator.subprocess.run", side_effect=fake_run):
        res = run_pytest(tmp_path, timeout_seconds=10, max_error_chars=40)

    assert not res.ok
    assert res.stage == "pytest"
    assert res.error.endswith("ASSERTION_TAIL")
    assert len(res.error) < 100
    env = captured["env"]
    assert isinstance(env, dict)
    assert "OPENAI_API_KEY" not in env
    assert "GITHUB_TOKEN" not in env


def test_run_baseline_stops_on_ruff_failure(tmp_path: Path) -> None:
    cfg = OptimizerConfig()
    with patch("optimizer.validator.subprocess.run") as mock_run:
        mock_run.return_value = subprocess.CompletedProcess(
            ["ruff"], returncode=1, stdout="F401 unused import", stderr=""
        )
        res = run_baseline(tmp_path, cfg)

    assert not res.ok
    assert res.stage == "ruff"
    # Pytest should not be invoked once Ruff fails.
    assert mock_run.call_count == 1


def test_validate_change_stops_before_subprocess_on_syntax_error(tmp_path: Path) -> None:
    bad = tmp_path / "src" / "broken.py"
    bad.parent.mkdir(parents=True)
    bad.write_text("def broken(:\n", encoding="utf-8")
    cfg = OptimizerConfig()

    with patch("optimizer.validator.subprocess.run") as mock_run:
        res = validate_change(tmp_path, bad, cfg)

    assert not res.ok
    assert res.stage == "syntax"
    mock_run.assert_not_called()


def test_run_pytest_exit_code_5_handling(tmp_path: Path) -> None:
    with patch("optimizer.validator.subprocess.run") as mock_run:
        mock_run.return_value = subprocess.CompletedProcess(
            ["pytest"], returncode=5, stdout="no tests ran", stderr=""
        )
        assert run_pytest(tmp_path, allow_no_tests=True).ok
        failed = run_pytest(tmp_path, allow_no_tests=False)
        assert not failed.ok
        assert failed.stage == "pytest"


def test_is_function_covered_checks_executable_body_lines(tmp_path: Path) -> None:
    src = tmp_path / "src" / "mod.py"
    src.parent.mkdir(parents=True)
    src.write_text("def f():\n    pass\n", encoding="utf-8")
    target = TargetFunction(
        file_path="src/mod.py",
        name="f",
        qualname="f",
        start_line=1,
        decorator_start_line=1,
        end_line=4,
        indent="",
        source="",
        body_lines=(3, 4),
        body_source="",
        code_hash="abc",
        is_async=False,
        signature_dump="",
        test_files=(),
    )
    norm = _normalize_cov_path(src)
    # Executing only def/docstring lines (1, 2) does NOT count as covered.
    assert not is_function_covered(target, {norm: {1, 2}}, tmp_path)
    # Executing body line 3 counts as covered.
    assert is_function_covered(target, {norm: {3}}, tmp_path)
