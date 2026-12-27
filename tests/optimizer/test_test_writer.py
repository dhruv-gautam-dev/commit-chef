"""Unit tests for ``optimizer.test_writer``.

Purpose:
    Verifies unique test filenames (class methods, duplicate module names, and
    collision disambiguation), exclusive file creation, AST validation, 3x
    pytest verification with ``pytest-cov`` execution proof, retry cleanup to
    ``test_failed``, and ``--dry-run`` cleanup.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from optimizer.llm import TestGenerationResult
from optimizer.scanner import OptimizerConfig, TargetFunction, pick_next_target
from optimizer.test_writer import (
    TestWriterError,
    build_test_file_path,
    infer_module_import,
    run_test_writer,
    validate_generated_test_ast,
    verify_written_tests,
    write_new_test_file,
)
from optimizer.validator import CoverageResult, ValidationResult, _normalize_cov_path


def _write(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


class _ScriptedTestLLM:
    def __init__(self, responses: list[TestGenerationResult]) -> None:
        self._responses = list(responses)
        self.received_errors: list[str | None] = []
        self.received_contexts: list[str | None] = []

    def optimize(self, target: TargetFunction, last_error: str | None = None):
        raise AssertionError("optimize() must not be called during test writer tests")

    def write_tests(
        self,
        target: TargetFunction,
        module_import: str,
        last_error: str | None = None,
        context: str | None = None,
    ) -> TestGenerationResult:
        self.received_errors.append(last_error)
        self.received_contexts.append(context)
        return self._responses.pop(0)


def test_build_test_file_path_handles_methods_duplicates_and_collisions(tmp_path: Path) -> None:
    _write(
        tmp_path / "src/a/utils.py",
        "class Parser:\n"
        "    def __init__(self):\n"
        "        pass\n"
        "\n"
        "    def parse(self, s: str) -> str:\n"
        "        val = s.strip()\n"
        "        return val\n",
    )
    _write(
        tmp_path / "src/b/utils.py",
        "def other(x: int) -> int:\n    y = x + 1\n    return y\n",
    )
    cfg = OptimizerConfig(target_dirs=("src",), test_dirs=("tests",), min_lines=3)
    target = pick_next_target(tmp_path, cfg)
    assert target is not None
    assert target.qualname == "Parser.parse"

    # Duplicate module name `utils.py` includes parent dir `a` and class+method name.
    path = build_test_file_path(target, tmp_path, cfg)
    assert path.as_posix().endswith("/tests/test_a_utils_parser_parse.py")

    # Collision with an existing file adds a short hash suffix instead of overwriting.
    _write(path, "# existing user test\n")
    collided = build_test_file_path(target, tmp_path, cfg)
    assert collided != path
    assert collided.name.startswith("test_a_utils_parser_parse_")
    assert infer_module_import(target) == "a.utils"


def test_write_new_test_file_refuses_to_overwrite(tmp_path: Path) -> None:
    existing = _write(tmp_path / "tests/test_keep.py", "def test_old(): pass\n")
    with pytest.raises(TestWriterError, match="Refusing to overwrite"):
        write_new_test_file(existing, "def test_new(): pass\n")
    assert existing.read_text(encoding="utf-8") == "def test_old(): pass\n"


def test_validate_generated_test_ast_checks_syntax_and_test_func() -> None:
    cleaned = validate_generated_test_ast(
        "```python\ndef test_example() -> None:\n    assert True\n```\n"
    )
    assert cleaned.startswith("def test_example")
    with pytest.raises(TestWriterError, match=r"invalid Python syntax at line 1.*def test_bad"):
        validate_generated_test_ast("def test_bad(:\n")
    with pytest.raises(TestWriterError, match="at least one test_"):
        validate_generated_test_ast("def helper() -> int:\n    return 1\n")


def test_verify_written_tests_requires_body_coverage_and_3_passes(tmp_path: Path) -> None:
    src = _write(
        tmp_path / "src/calc.py",
        "def double(x: int) -> int:\n    res = x * 2\n    return res\n",
    )
    test_file = _write(tmp_path / "tests/test_calc_double.py", "def test_d(): pass\n")
    cfg = OptimizerConfig(target_dirs=("src",), test_dirs=("tests",), min_lines=3)
    target = pick_next_target(tmp_path, cfg)
    assert target is not None

    # Fails if tests pass without executing any body line of target.
    with (
        patch("optimizer.test_writer.run_ruff", return_value=ValidationResult(True, "ok")),
        patch(
            "optimizer.test_writer.run_pytest_with_coverage",
            return_value=CoverageResult(ValidationResult(True, "ok"), {}),
        ),
    ):
        res = verify_written_tests(tmp_path, target, test_file, cfg, repeats=3)
    assert not res.ok
    assert "did NOT execute any body lines" in res.error

    # Passes when coverage hits body lines and all repeat + full-suite runs succeed.
    exec_map = {_normalize_cov_path(src): set(target.body_lines)}
    with (
        patch("optimizer.test_writer.run_ruff", return_value=ValidationResult(True, "ok")),
        patch(
            "optimizer.test_writer.run_pytest_with_coverage",
            return_value=CoverageResult(ValidationResult(True, "ok"), exec_map),
        ),
        patch(
            "optimizer.test_writer.run_pytest",
            return_value=ValidationResult(True, "ok"),
        ) as mock_pytest,
    ):
        ok_res = verify_written_tests(tmp_path, target, test_file, cfg, repeats=3)
    assert ok_res.ok
    # 2 repeat runs + 1 full-suite run = 3 calls to run_pytest (plus 1 coverage run = 4 total).
    assert mock_pytest.call_count == 3


def test_run_test_writer_retries_deletes_on_failure_and_records_test_failed(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path / "src/solo.py",
        "def add_two(x: int) -> int:\n    res = x + 2\n    return res\n",
    )
    cfg = OptimizerConfig(target_dirs=("src",), test_dirs=("tests",), min_lines=3, max_attempts=3)
    target = pick_next_target(tmp_path, cfg)
    assert target is not None

    llm = _ScriptedTestLLM(
        [
            TestGenerationResult(test_code="def test_a():\n    assert False\n", reason=f"try {i}")
            for i in range(3)
        ]
    )
    with patch(
        "optimizer.test_writer.verify_written_tests",
        return_value=ValidationResult(False, "pytest", "AssertionError"),
    ):
        outcome = run_test_writer(tmp_path, target, cfg, llm, dry_run=False)

    assert not outcome.ok
    assert outcome.attempts == 3
    assert outcome.state_entry.status == "test_failed"
    assert not (tmp_path / outcome.test_file).exists()
    assert llm.received_errors[0] is None
    assert "AssertionError" in (llm.received_errors[1] or "")


def test_run_test_writer_dry_run_cleans_up_temp_file(tmp_path: Path) -> None:
    _write(
        tmp_path / "src/solo.py",
        "def add_two(x: int) -> int:\n    res = x + 2\n    return res\n",
    )
    cfg = OptimizerConfig(target_dirs=("src",), test_dirs=("tests",), min_lines=3)
    target = pick_next_target(tmp_path, cfg)
    assert target is not None

    llm = _ScriptedTestLLM(
        [
            TestGenerationResult(
                test_code=(
                    "from solo import add_two\n"
                    "def test_add_two():\n"
                    "    assert add_two(1) == 3\n"
                ),
                reason="Covers normal case.",
            )
        ]
    )
    with patch(
        "optimizer.test_writer.verify_written_tests",
        return_value=ValidationResult(True, "ok"),
    ):
        outcome = run_test_writer(tmp_path, target, cfg, llm, dry_run=True)

    assert outcome.ok
    assert outcome.state_entry.status == "test_pr_open"
    assert outcome.state_entry.branch is None
    assert not (tmp_path / outcome.test_file).exists()


def test_verify_written_tests_auto_fixes_unused_import(tmp_path: Path) -> None:
    src = _write(
        tmp_path / "src/calc.py",
        "def double(x: int) -> int:\n    res = x * 2\n    return res\n",
    )
    test_file = _write(
        tmp_path / "tests/test_calc_double.py",
        "from __future__ import annotations\n"
        "\n"
        "from unittest.mock import MagicMock, patch\n"
        "\n"
        "\n"
        "def test_double() -> None:\n"
        "    with patch('builtins.abs', return_value=2):\n"
        "        assert abs(-2) == 2\n",
    )
    cfg = OptimizerConfig(target_dirs=("src",), test_dirs=("tests",), min_lines=3)
    target = pick_next_target(tmp_path, cfg)
    assert target is not None

    exec_map = {_normalize_cov_path(src): set(target.body_lines)}
    with (
        patch(
            "optimizer.test_writer.run_pytest_with_coverage",
            return_value=CoverageResult(ValidationResult(True, "ok"), exec_map),
        ),
        patch("optimizer.test_writer.run_pytest", return_value=ValidationResult(True, "ok")),
    ):
        res = verify_written_tests(tmp_path, target, test_file, cfg, repeats=3)

    assert res.ok
    cleaned = test_file.read_text(encoding="utf-8")
    assert "MagicMock" not in cleaned
    assert "from unittest.mock import patch" in cleaned


def test_verify_written_tests_annotates_e402_after_sys_modules_stub(tmp_path: Path) -> None:
    _write(tmp_path / "ruff.toml", '[lint]\nselect = ["E4", "E7", "E9", "F"]\n')
    src = _write(
        tmp_path / "src/calc.py",
        "def double(x: int) -> int:\n    res = x * 2\n    return res\n",
    )
    test_file = _write(
        tmp_path / "tests/test_calc_double.py",
        "from __future__ import annotations\n"
        "\n"
        "import sys\n"
        "from unittest.mock import MagicMock\n"
        "\n"
        "sys.modules.setdefault('fake_dep', MagicMock())\n"
        "\n"
        "from calc import double\n"
        "\n"
        "\n"
        "def test_double() -> None:\n"
        "    assert double(2) == 4\n",
    )
    cfg = OptimizerConfig(target_dirs=("src",), test_dirs=("tests",), min_lines=3)
    target = pick_next_target(tmp_path, cfg)
    assert target is not None

    exec_map = {_normalize_cov_path(src): set(target.body_lines)}
    with (
        patch(
            "optimizer.test_writer.run_pytest_with_coverage",
            return_value=CoverageResult(ValidationResult(True, "ok"), exec_map),
        ),
        patch("optimizer.test_writer.run_pytest", return_value=ValidationResult(True, "ok")),
    ):
        res = verify_written_tests(tmp_path, target, test_file, cfg, repeats=3)

    assert res.ok
    assert "from calc import double  # noqa: E402" in test_file.read_text(encoding="utf-8")


def test_extract_target_context_includes_imports_class_init_and_skips_secrets(
    tmp_path: Path,
) -> None:
    from optimizer.test_writer import extract_target_context

    _write(tmp_path / "tests/conftest.py", "# shared fixtures\n")
    _write(
        tmp_path / "src/svc/auth.py",
        "from dataclasses import dataclass\n"
        "\n"
        "API_KEY = 'never-include-me'\n"
        "DEFAULT_ROLE = 'member'\n"
        "\n"
        "@dataclass\n"
        "class User:\n"
        "    name: str\n"
        "\n"
        "def helper(name: str) -> str:\n"
        '    """Normalize a display name."""\n'
        "    return name.strip()\n"
        "\n"
        "class AuthService:\n"
        "    def __init__(self, prefix: str) -> None:\n"
        "        self.prefix = prefix\n"
        "\n"
        "    def build_user(self, raw: str) -> User:\n"
        "        _ = API_KEY\n"
        "        return User(name=helper(f'{self.prefix}:{DEFAULT_ROLE}:{raw}'))\n",
    )
    from optimizer.scanner import scan_candidates

    cfg = OptimizerConfig(target_dirs=("src",), test_dirs=("tests",), min_lines=2)
    target = next(
        c for c in scan_candidates(tmp_path, cfg) if c.qualname == "AuthService.build_user"
    )

    ctx = extract_target_context(tmp_path, target, cfg)
    assert "from dataclasses import dataclass" in ctx
    assert "class AuthService:" in ctx
    assert "def __init__(self, prefix: str) -> None:" in ctx
    assert "class User:" in ctx
    assert "def helper(name: str) -> str:" in ctx
    assert "DEFAULT_ROLE = 'member'" in ctx
    assert "tests/conftest.py exists" in ctx
    # Secret-like constant names are never echoed.
    assert "never-include-me" not in ctx
    assert "API_KEY" not in ctx


def test_verify_written_tests_auto_shims_missing_import_env_var(tmp_path: Path) -> None:
    from optimizer.test_writer import _detect_missing_env_var

    # Only triggers on collection errors, never on runtime assertions.
    err_msg = (
        "ERROR collecting tests/test_chat.py\n"
        "ValueError: GEMINI_API_KEY environment variable is not set."
    )
    assert _detect_missing_env_var(err_msg) == "GEMINI_API_KEY"
    assert (
        _detect_missing_env_var("ValueError: GEMINI_API_KEY environment variable is not set.")
        is None
    )

    _write(tmp_path / "ruff.toml", '[lint]\nselect = ["E4", "E7", "E9", "F"]\n')
    src = _write(
        tmp_path / "src/chat.py",
        "def fetch_profile(user_id: str) -> str:\n    return user_id.strip()\n",
    )
    test_file = _write(
        tmp_path / "tests/test_chat_fetch_profile.py",
        "from __future__ import annotations\n"
        "\n"
        "from chat import fetch_profile\n"
        "\n"
        "\n"
        "def test_fetch_profile() -> None:\n"
        "    assert fetch_profile('u1') == 'u1'\n",
    )
    cfg = OptimizerConfig(target_dirs=("src",), test_dirs=("tests",), min_lines=2)
    target = pick_next_target(tmp_path, cfg)
    assert target is not None

    exec_map = {_normalize_cov_path(src): set(target.body_lines)}
    cov_outcomes = [
        CoverageResult(ValidationResult(False, "pytest", err_msg), {}),
        CoverageResult(ValidationResult(True, "ok"), exec_map),
    ]
    with (
        patch("optimizer.test_writer.run_pytest_with_coverage", side_effect=cov_outcomes),
        patch("optimizer.test_writer.run_pytest", return_value=ValidationResult(True, "ok")),
    ):
        res = verify_written_tests(tmp_path, target, test_file, cfg, repeats=3)

    assert res.ok
    updated = test_file.read_text(encoding="utf-8")
    assert 'os.environ.setdefault("GEMINI_API_KEY", "test-gemini-api-key")' in updated
    assert "from chat import fetch_profile" in updated
