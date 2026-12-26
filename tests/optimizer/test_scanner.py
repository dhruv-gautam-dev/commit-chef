"""Unit tests for ``optimizer.scanner``.

Purpose:
    Verifies config loading, protected-path blocking (tests, optimizer, workflows,
    configs, .env files), test-file matching, decorator/method scanning, inner
    function exclusion, and skipping already-processed function hashes.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from optimizer.scanner import (
    ConfigError,
    OptimizerConfig,
    find_matching_test_files,
    is_allowed_new_test_path,
    is_allowed_target,
    is_protected_path,
    load_config,
    pick_next_target,
    scan_candidates,
)


def _write(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_is_protected_path_blocks_sensitive_and_meta_paths() -> None:
    assert is_protected_path("tests/test_app.py")
    assert is_protected_path("optimizer/main.py")
    assert is_protected_path(".github/workflows/optimize.yml")
    assert is_protected_path("optimizer.yaml")
    assert is_protected_path("pyproject.toml")
    assert is_protected_path(".env")
    assert is_protected_path("src/.env.local")
    assert is_protected_path("../outside.py")
    assert not is_protected_path("src/sample_app/metrics.py")


def test_is_allowed_target_enforces_target_dirs_and_globs() -> None:
    cfg = OptimizerConfig(target_dirs=("src",), exclude_globs=("**/__init__.py", "**/skip_*.py"))
    assert is_allowed_target("src/app/core.py", cfg)
    assert not is_allowed_target("src/app/__init__.py", cfg)
    assert not is_allowed_target("src/app/skip_me.py", cfg)
    assert not is_allowed_target("scripts/helper.py", cfg)
    assert not is_allowed_target("tests/test_a.py", cfg)
    assert not is_allowed_target("optimizer/scanner.py", cfg)


def test_load_config_valid_and_invalid(tmp_path: Path) -> None:
    cfg_file = _write(
        tmp_path / "optimizer.yaml",
        "target_dirs:\n  - src\ntest_dirs:\n  - tests\nmin_lines: 3\nmax_attempts: 2\n",
    )
    cfg = load_config(cfg_file)
    assert cfg.target_dirs == ("src",)
    assert cfg.min_lines == 3
    assert cfg.max_attempts == 2

    bad_file = _write(tmp_path / "bad.yaml", "min_lines: 0\n")
    with pytest.raises(ConfigError, match="positive integer"):
        load_config(bad_file)


def test_scanner_picks_only_tested_files_and_skips_nested_and_processed(tmp_path: Path) -> None:
    _write(
        tmp_path / "src/pkg/tested.py",
        """from functools import lru_cache

@lru_cache(maxsize=8)
def decorated_func(x: int) -> int:
    def inner(y: int) -> int:
        return y * 2
    total = inner(x)
    return total + 1

class Calculator:
    def __init__(self, factor: int) -> None:
        self.factor = factor

    def scale(self, value: int) -> int:
        result = value * self.factor
        return result
""",
    )
    _write(
        tmp_path / "src/pkg/untested.py",
        """def lonely(a: int) -> int:
    b = a + 1
    c = b + 2
    return c
""",
    )
    _write(tmp_path / "tests/test_tested.py", "def test_placeholder(): pass\n")

    cfg = OptimizerConfig(target_dirs=("src",), test_dirs=("tests",), min_lines=3)
    candidates = scan_candidates(tmp_path, cfg, require_test_file=True)
    qualnames = [c.qualname for c in candidates]
    # inner() and __init__() are excluded; untested.py is excluded when require_test_file=True.
    assert qualnames == ["decorated_func", "Calculator.scale"]

    # By default, scan_candidates ALSO includes untested files so test_writer can handle them.
    all_candidates = scan_candidates(tmp_path, cfg)
    assert [c.qualname for c in all_candidates] == ["decorated_func", "Calculator.scale", "lonely"]
    assert all_candidates[2].test_files == ()
    assert len(all_candidates[2].body_lines) >= 2

    first = candidates[0]
    assert first.source.startswith("@lru_cache")
    assert first.decorator_start_line < first.start_line
    assert first.indent == ""
    assert candidates[1].indent == "    "

    # When the first function's hash is already processed, the next one is picked.
    next_target = pick_next_target(
        tmp_path, cfg, processed_hashes={first.code_hash}, require_test_file=True
    )
    assert next_target is not None
    assert next_target.qualname == "Calculator.scale"

    # When all hashes are processed, returns None.
    all_hashes = {c.code_hash for c in all_candidates}
    assert pick_next_target(tmp_path, cfg, processed_hashes=all_hashes) is None


def test_find_matching_test_files_recognizes_generated_names(tmp_path: Path) -> None:
    src = _write(tmp_path / "src/pkg/utils.py", "def parse(): pass\n")
    _write(tmp_path / "tests/test_utils_parse.py", "def test_p(): pass\n")
    _write(tmp_path / "tests/test_pkg_utils_helper.py", "def test_h(): pass\n")
    _write(tmp_path / "tests/test_unrelated.py", "def test_u(): pass\n")

    matches = find_matching_test_files(src, tmp_path, ("tests",))
    assert matches == ("tests/test_pkg_utils_helper.py", "tests/test_utils_parse.py")


def test_is_allowed_new_test_path_guards_writes() -> None:
    cfg = OptimizerConfig(target_dirs=("src",), test_dirs=("tests",))
    assert is_allowed_new_test_path("tests/test_metrics_sum.py", cfg)
    assert not is_allowed_new_test_path("src/test_metrics.py", cfg)
    assert not is_allowed_new_test_path("tests/helper.py", cfg)
    assert not is_allowed_new_test_path("../tests/test_escape.py", cfg)
