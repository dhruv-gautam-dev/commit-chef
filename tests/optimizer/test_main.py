"""Unit tests for ``optimizer.main`` (orchestration, retry loop, and dry-run).

Purpose:
    Verifies the full commit-chef flow end to end using temporary repos and
    scripted fake LLM responses: baseline failure gate, no-change recording,
    retry with error feedback + byte-exact rollback, 3-attempt failure recording,
    dry-run cleanup, and JSON result/state export.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from optimizer.llm import OptimizationResult
from optimizer.main import build_branch_name, build_pr_title, run_optimizer
from optimizer.scanner import OptimizerConfig, TargetFunction
from optimizer.state import OptimizerState
from optimizer.validator import ValidationResult


class _ScriptedLLM:
    def __init__(self, responses: list[OptimizationResult]) -> None:
        self._responses = list(responses)
        self.received_errors: list[str | None] = []

    def optimize(self, target: TargetFunction, last_error: str | None = None) -> OptimizationResult:
        self.received_errors.append(last_error)
        return self._responses.pop(0)


def _setup_repo(tmp_path: Path) -> Path:
    src = tmp_path / "src" / "calc.py"
    src.parent.mkdir(parents=True)
    src.write_text(
        "def add_one(x: int) -> int:\n"
        "    tmp = x + 1\n"
        "    result = tmp\n"
        "    return result\n",
        encoding="utf-8",
    )
    test = tmp_path / "tests" / "test_calc.py"
    test.parent.mkdir(parents=True)
    test.write_text(
        "from calc import add_one\ndef test_ok(): assert add_one(1) == 2\n",
        encoding="utf-8",
    )
    return src


def test_build_branch_name_is_safe_and_descriptive(tmp_path: Path) -> None:
    target = TargetFunction(
        file_path="src/calc.py",
        name="add_one",
        qualname="Math.add_one",
        start_line=1,
        decorator_start_line=1,
        end_line=4,
        indent="",
        source="",
        body_source="",
        code_hash="12345678abcdef",
        is_async=False,
        signature_dump="",
        test_files=("tests/test_calc.py",),
    )
    branch = build_branch_name(target)
    assert branch == "commit-chef/math-add-one-12345678"
    assert branch != "main"
    assert build_pr_title(target) == "perf: optimize Math.add_one"


def test_run_stops_when_baseline_fails(tmp_path: Path) -> None:
    src = _setup_repo(tmp_path)
    original = src.read_text(encoding="utf-8")
    cfg = OptimizerConfig(target_dirs=("src",), test_dirs=("tests",), min_lines=3)
    llm = _ScriptedLLM([])

    with patch(
        "optimizer.main.run_baseline",
        return_value=ValidationResult(False, "pytest", "boom"),
    ):
        result = run_optimizer(tmp_path, cfg, llm, state=OptimizerState())

    assert result.status == "baseline_failed"
    assert src.read_text(encoding="utf-8") == original
    assert llm.received_errors == []


def test_run_records_no_change_without_editing(tmp_path: Path) -> None:
    src = _setup_repo(tmp_path)
    original = src.read_text(encoding="utf-8")
    cfg = OptimizerConfig(target_dirs=("src",), test_dirs=("tests",), min_lines=3)
    state = OptimizerState()
    llm = _ScriptedLLM(
        [OptimizationResult(updated_code="", changed=False, reason="Already optimal.")]
    )

    with patch("optimizer.main.run_baseline", return_value=ValidationResult(True, "ok")):
        result = run_optimizer(tmp_path, cfg, llm, state=state)

    assert result.status == "no_change"
    assert result.code_hash is not None
    assert state.entries[result.code_hash].status == "no_change"
    assert src.read_text(encoding="utf-8") == original


def test_run_retries_with_error_feedback_and_succeeds(tmp_path: Path) -> None:
    src = _setup_repo(tmp_path)
    cfg = OptimizerConfig(target_dirs=("src",), test_dirs=("tests",), min_lines=3, max_attempts=3)
    state = OptimizerState()
    llm = _ScriptedLLM(
        [
            OptimizationResult(
                updated_code="def add_one(x: int) -> int:\n    return x + 999\n",
                changed=True,
                reason="Buggy attempt.",
            ),
            OptimizationResult(
                updated_code="def add_one(x: int) -> int:\n    return x + 1\n",
                changed=True,
                reason="Simplified return.",
            ),
        ]
    )
    validations = [
        ValidationResult(False, "pytest", "AssertionError: 1000 != 2"),
        ValidationResult(True, "ok"),
    ]
    result_file = tmp_path / "out" / "result.json"
    state_file = tmp_path / "out" / "state.json"

    with (
        patch("optimizer.main.run_baseline", return_value=ValidationResult(True, "ok")),
        patch("optimizer.main.validate_change", side_effect=validations),
    ):
        result = run_optimizer(
            tmp_path,
            cfg,
            llm,
            dry_run=False,
            state=state,
            result_file=result_file,
            state_file=state_file,
        )

    assert result.status == "optimized"
    assert result.attempts == 2
    assert llm.received_errors[0] is None
    assert "AssertionError: 1000 != 2" in (llm.received_errors[1] or "")
    assert "return x + 1" in src.read_text(encoding="utf-8")
    assert result_file.exists()
    assert state_file.exists()
    exported = json.loads(result_file.read_text(encoding="utf-8"))
    assert exported["status"] == "optimized"


def test_run_records_failed_after_max_attempts_and_restores_file(tmp_path: Path) -> None:
    src = _setup_repo(tmp_path)
    original = src.read_text(encoding="utf-8")
    cfg = OptimizerConfig(target_dirs=("src",), test_dirs=("tests",), min_lines=3, max_attempts=3)
    state = OptimizerState()
    llm = _ScriptedLLM(
        [
            OptimizationResult(
                updated_code="def add_one(x: int) -> int:\n    return x + 2\n",
                changed=True,
                reason=f"Bad try {i}",
            )
            for i in range(3)
        ]
    )

    with (
        patch("optimizer.main.run_baseline", return_value=ValidationResult(True, "ok")),
        patch(
            "optimizer.main.validate_change",
            return_value=ValidationResult(False, "pytest", "still broken"),
        ),
    ):
        result = run_optimizer(tmp_path, cfg, llm, state=state)

    assert result.status == "failed"
    assert result.attempts == 3
    assert result.code_hash is not None
    assert state.entries[result.code_hash].status == "failed"
    assert src.read_text(encoding="utf-8") == original


def test_dry_run_restores_file_even_on_success(tmp_path: Path) -> None:
    src = _setup_repo(tmp_path)
    original = src.read_text(encoding="utf-8")
    cfg = OptimizerConfig(target_dirs=("src",), test_dirs=("tests",), min_lines=3)
    llm = _ScriptedLLM(
        [
            OptimizationResult(
                updated_code="def add_one(x: int) -> int:\n    return x + 1\n",
                changed=True,
                reason="Dry-run optimization.",
            )
        ]
    )
    state_file = tmp_path / "state.json"

    with (
        patch("optimizer.main.run_baseline", return_value=ValidationResult(True, "ok")),
        patch("optimizer.main.validate_change", return_value=ValidationResult(True, "ok")),
    ):
        result = run_optimizer(
            tmp_path,
            cfg,
            llm,
            dry_run=True,
            state=OptimizerState(),
            state_file=state_file,
        )

    assert result.status == "optimized"
    assert result.dry_run is True
    assert src.read_text(encoding="utf-8") == original
    assert not state_file.exists()
