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

from optimizer.llm import OptimizationResult, TestGenerationResult
from optimizer.main import build_branch_name, build_pr_title, run_optimizer
from optimizer.scanner import OptimizerConfig, TargetFunction
from optimizer.state import OptimizerState, StateEntry
from optimizer.test_writer import TestWriteOutcome
from optimizer.validator import CoverageResult, ValidationResult, _normalize_cov_path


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


def _covered_baseline(src: Path, lines: set[int]) -> CoverageResult:
    return CoverageResult(
        validation=ValidationResult(True, "ok"),
        executed_lines={_normalize_cov_path(src): lines},
    )


def test_run_stops_when_baseline_fails(tmp_path: Path) -> None:
    src = _setup_repo(tmp_path)
    original = src.read_text(encoding="utf-8")
    cfg = OptimizerConfig(target_dirs=("src",), test_dirs=("tests",), min_lines=3)
    llm = _ScriptedLLM([])

    with patch(
        "optimizer.main.run_baseline_with_coverage",
        return_value=CoverageResult(ValidationResult(False, "pytest", "boom"), {}),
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

    with patch(
        "optimizer.main.run_baseline_with_coverage",
        return_value=_covered_baseline(src, {2, 3, 4}),
    ):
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
        patch(
            "optimizer.main.run_baseline_with_coverage",
            return_value=_covered_baseline(src, {2, 3, 4}),
        ),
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
        patch(
            "optimizer.main.run_baseline_with_coverage",
            return_value=_covered_baseline(src, {2, 3, 4}),
        ),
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
        patch(
            "optimizer.main.run_baseline_with_coverage",
            return_value=_covered_baseline(src, {2, 3, 4}),
        ),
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


def _setup_multi_func_repo(tmp_path: Path) -> Path:
    src = tmp_path / "src" / "math_ops.py"
    src.parent.mkdir(parents=True)
    src.write_text(
        "def fn_one(x: int) -> int:\n"
        "    a = x + 1\n"
        "    return a\n"
        "\n"
        "def fn_two(x: int) -> int:\n"
        "    b = x * 2\n"
        "    return b\n"
        "\n"
        "def fn_three(x: int) -> int:\n"
        "    c = x - 1\n"
        "    return c\n",
        encoding="utf-8",
    )
    test = tmp_path / "tests" / "test_math_ops.py"
    test.parent.mkdir(parents=True)
    test.write_text("def test_ok(): pass\n", encoding="utf-8")
    return src


def test_run_advances_after_no_change_and_stops_after_first_optimization(tmp_path: Path) -> None:
    _setup_multi_func_repo(tmp_path)
    cfg = OptimizerConfig(
        target_dirs=("src",),
        test_dirs=("tests",),
        min_lines=3,
        max_functions_per_run=5,
    )
    state = OptimizerState()
    state_file = tmp_path / "state.json"
    llm = _ScriptedLLM(
        [
            OptimizationResult(updated_code="", changed=False, reason="fn_one already clean."),
            OptimizationResult(
                updated_code="def fn_two(x: int) -> int:\n    return x * 2\n",
                changed=True,
                reason="Simplified fn_two.",
            ),
        ]
    )

    with (
        patch(
            "optimizer.main.run_baseline_with_coverage",
            return_value=_covered_baseline(tmp_path / "src/math_ops.py", {2, 3, 6, 7, 10, 11}),
        ),
        patch("optimizer.main.validate_change", return_value=ValidationResult(True, "ok")),
    ):
        result = run_optimizer(tmp_path, cfg, llm, state=state, state_file=state_file)

    assert result.status == "optimized"
    assert result.qualname == "fn_two"
    assert len(result.checked_targets) == 2
    assert [c["qualname"] for c in result.checked_targets] == ["fn_one", "fn_two"]
    # Both no_change (fn_one) and optimized (fn_two) are persisted; fn_three is untouched.
    saved = json.loads(state_file.read_text(encoding="utf-8"))
    statuses = {entry["qualname"]: entry["status"] for entry in saved["entries"].values()}
    assert statuses == {"fn_one": "no_change", "fn_two": "optimized"}


def test_run_advances_after_failed_and_respects_max_functions_cap(tmp_path: Path) -> None:
    src = _setup_multi_func_repo(tmp_path)
    original = src.read_text(encoding="utf-8")
    cfg = OptimizerConfig(
        target_dirs=("src",),
        test_dirs=("tests",),
        min_lines=3,
        max_attempts=1,
        max_functions_per_run=2,
    )
    state = OptimizerState()
    llm = _ScriptedLLM(
        [
            OptimizationResult(
                updated_code="def fn_one(x: int) -> int:\n    return x + 99\n",
                changed=True,
                reason="Breaks test.",
            ),
            OptimizationResult(updated_code="", changed=False, reason="fn_two clean."),
        ]
    )

    with (
        patch(
            "optimizer.main.run_baseline_with_coverage",
            return_value=_covered_baseline(src, {2, 3, 6, 7, 10, 11}),
        ),
        patch(
            "optimizer.main.validate_change",
            return_value=ValidationResult(False, "pytest", "AssertionError"),
        ),
    ):
        result = run_optimizer(tmp_path, cfg, llm, state=state)

    assert result.status == "no_change"
    assert len(result.checked_targets) == 2
    statuses = {entry.qualname: entry.status for entry in state.entries.values()}
    assert statuses == {"fn_one": "failed", "fn_two": "no_change"}
    # fn_one was restored after failure; fn_three was never tried because cap=2.
    assert src.read_text(encoding="utf-8") == original


class _CommentFallbackLLM:
    def __init__(
        self,
        opt_responses: list[OptimizationResult],
        comment_response: OptimizationResult,
    ) -> None:
        self._opt = list(opt_responses)
        self._comment = comment_response
        self.commented_target: str | None = None

    def optimize(self, target: TargetFunction, last_error: str | None = None) -> OptimizationResult:
        return self._opt.pop(0)

    def comment(self, target: TargetFunction, last_error: str | None = None) -> OptimizationResult:
        self.commented_target = target.qualname
        return self._comment


def test_comment_fallback_runs_when_no_optimization_pr_generated(tmp_path: Path) -> None:
    src = tmp_path / "src" / "complex_mod.py"
    src.parent.mkdir(parents=True)
    src.write_text(
        "def short_fn(x: int) -> int:\n"
        '    """Already documented."""\n'
        "    y = x + 1\n"
        "    return y\n"
        "\n"
        "def longer_fn(x: int) -> int:\n"
        "    a = x + 1\n"
        "    b = a * 2\n"
        "    c = b - 3\n"
        "    return c\n",
        encoding="utf-8",
    )
    test = tmp_path / "tests" / "test_complex_mod.py"
    test.parent.mkdir(parents=True)
    test.write_text("def test_ok(): pass\n", encoding="utf-8")

    cfg = OptimizerConfig(
        target_dirs=("src",),
        test_dirs=("tests",),
        min_lines=3,
        max_functions_per_run=5,
        enable_comment_fallback=True,
    )
    state = OptimizerState()
    llm = _CommentFallbackLLM(
        opt_responses=[
            OptimizationResult(updated_code="", changed=False, reason="short ok"),
            OptimizationResult(updated_code="", changed=False, reason="longer ok"),
        ],
        comment_response=OptimizationResult(
            updated_code=(
                "def longer_fn(x: int) -> int:\n"
                '    """Transform ``x`` via linear scaling steps."""\n'
                "    # Apply offset, scale, and shift\n"
                "    a = x + 1\n"
                "    b = a * 2\n"
                "    c = b - 3\n"
                "    return c\n"
            ),
            changed=True,
            reason="Added docstring and clarifying inline comment.",
        ),
    )

    with (
        patch(
            "optimizer.main.run_baseline_with_coverage",
            return_value=_covered_baseline(src, {2, 3, 4, 7, 8, 9, 10}),
        ),
        patch("optimizer.main.validate_change", return_value=ValidationResult(True, "ok")),
    ):
        result = run_optimizer(tmp_path, cfg, llm, state=state)

    assert llm.commented_target == "longer_fn"
    assert result.status == "documented"
    assert result.pr_title == "docs: add comments to longer_fn"
    assert result.branch_name is not None
    assert result.branch_name.startswith("commit-chef/docs-longer-fn-")
    assert state.entries[result.code_hash].status == "documented"  # type: ignore[index]
    assert '"""Transform ``x`` via linear scaling steps."""' in src.read_text(encoding="utf-8")


def test_untested_function_triggers_test_writer_only_not_optimize(tmp_path: Path) -> None:
    src = _setup_repo(tmp_path)
    cfg = OptimizerConfig(target_dirs=("src",), test_dirs=("tests",), min_lines=3)
    state = OptimizerState()
    llm = _ScriptedLLM([])  # optimize() must NOT be called!

    fake_outcome = TestWriteOutcome(
        ok=True,
        test_file="tests/test_calc_add_one.py",
        reason="Covered normal, edge, and error cases.",
        attempts=1,
        branch_name="commit-chef/test-add-one-12345678",
        state_entry=StateEntry(
            code_hash="placeholder",
            file_path="src/calc.py",
            qualname="add_one",
            status="test_pr_open",
            reason="Covered normal, edge, and error cases.",
            attempts=1,
            branch="commit-chef/test-add-one-12345678",
        ),
    )

    with (
        patch(
            "optimizer.main.run_baseline_with_coverage",
            return_value=CoverageResult(ValidationResult(True, "ok"), {}),
        ),
        patch("optimizer.main.run_test_writer", return_value=fake_outcome) as mock_writer,
    ):
        result = run_optimizer(tmp_path, cfg, llm, dry_run=True, state=state)

    mock_writer.assert_called_once()
    assert result.status == "test_pr_open"
    assert result.dry_run is True
    assert result.file_path == "tests/test_calc_add_one.py"
    assert result.pr_title == "test: add tests for add_one"
    assert src.read_text(encoding="utf-8").startswith("def add_one")


def test_merged_test_pr_unlocks_optimization_with_same_hash(tmp_path: Path) -> None:
    src = _setup_repo(tmp_path)
    cfg = OptimizerConfig(target_dirs=("src",), test_dirs=("tests",), min_lines=3)

    from optimizer.scanner import pick_next_target

    target = pick_next_target(tmp_path, cfg)
    assert target is not None

    state = OptimizerState()
    state.record(
        StateEntry(
            code_hash=target.code_hash,
            file_path=target.file_path,
            qualname=target.qualname,
            status="test_pr_open",
            reason="waiting for merge",
            attempts=1,
            branch="commit-chef/test-add-one-deadbeef",
        )
    )
    llm = _ScriptedLLM(
        [
            OptimizationResult(
                updated_code="def add_one(x: int) -> int:\n    return x + 1\n",
                changed=True,
                reason="Simplified return after test PR merged.",
            )
        ]
    )

    # Even with identical code_hash, pr_statuses={"<hash>": "merged"} unlocks optimization!
    with (
        patch(
            "optimizer.main.run_baseline_with_coverage",
            return_value=_covered_baseline(src, {2, 3, 4}),
        ),
        patch("optimizer.main.validate_change", return_value=ValidationResult(True, "ok")),
    ):
        result = run_optimizer(
            tmp_path,
            cfg,
            llm,
            state=state,
            pr_statuses={target.code_hash: "merged"},
        )

    assert result.status == "optimized"
    assert result.code_hash == target.code_hash
    assert isinstance(TestGenerationResult(test_code="x", reason="y"), TestGenerationResult)

