"""Unit tests for ``optimizer.patcher``.

Purpose:
    Verifies exact-span patching, decorator preservation, class method
    indentation, Windows CRLF preservation, signature/name enforcement,
    protected-path blocking, and byte-exact rollback via ``restore_file``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from optimizer.patcher import PatchError, apply_patch, restore_file
from optimizer.scanner import OptimizerConfig, pick_next_target


def _setup_file(tmp_path: Path, rel_path: str, content: str, eol: str = "\n") -> Path:
    src = tmp_path / rel_path
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_bytes(content.replace("\n", eol).encode("utf-8"))

    test_file = tmp_path / "tests" / f"test_{src.stem}.py"
    test_file.parent.mkdir(parents=True, exist_ok=True)
    test_file.write_text("def test_ok(): pass\n", encoding="utf-8")
    return src


def test_apply_patch_preserves_decorators_comments_and_rollback(tmp_path: Path) -> None:
    original = (
        "# header comment\n"
        "from functools import lru_cache\n"
        "\n"
        "@lru_cache(maxsize=4)\n"
        "def compute(x: int) -> int:\n"
        "    value = x + 1\n"
        "    value = value * 2\n"
        "    return value\n"
        "\n"
        "# footer comment\n"
    )
    src = _setup_file(tmp_path, "src/mod.py", original)
    cfg = OptimizerConfig(target_dirs=("src",), test_dirs=("tests",), min_lines=3)
    target = pick_next_target(tmp_path, cfg)
    assert target is not None

    # LLM returns updated function without decorators (and even with matching decorator echo).
    updated = (
        "@lru_cache(maxsize=4)\n"
        "def compute(x: int) -> int:\n"
        '    """Doubled incremented value."""\n'
        "    return (x + 1) * 2\n"
    )
    backup = apply_patch(tmp_path, target, updated, cfg)
    patched = src.read_text(encoding="utf-8")
    assert patched.count("@lru_cache(maxsize=4)") == 1
    assert "# header comment" in patched
    assert "# footer comment" in patched
    assert "return (x + 1) * 2" in patched

    restore_file(backup)
    assert src.read_bytes() == backup.original_bytes


def test_apply_patch_preserves_method_indent_and_crlf(tmp_path: Path) -> None:
    original = (
        "class Box:\n"
        "    def __init__(self, n: int) -> None:\n"
        "        self.n = n\n"
        "\n"
        "    def triple(self, x: int) -> int:\n"
        "        a = x + x\n"
        "        b = a + x\n"
        "        return b * self.n\n"
    )
    src = _setup_file(tmp_path, "src/box.py", original, eol="\r\n")
    cfg = OptimizerConfig(target_dirs=("src",), test_dirs=("tests",), min_lines=3)
    target = pick_next_target(tmp_path, cfg)
    assert target is not None
    assert target.qualname == "Box.triple"

    # Dedented function returned by LLM should be re-indented cleanly with CRLF.
    updated = "def triple(self, x: int) -> int:\n    return 3 * x * self.n\n"
    apply_patch(tmp_path, target, updated, cfg)
    raw = src.read_bytes()
    assert b"\r\n" in raw
    text = raw.decode("utf-8")
    assert "    def triple(self, x: int) -> int:\r\n        return 3 * x * self.n\r\n" in text


def test_apply_patch_rejects_signature_change_and_modified_decorator(tmp_path: Path) -> None:
    original = (
        "from functools import lru_cache\n"
        "@lru_cache(maxsize=4)\n"
        "def fn(a: int, b: int = 1) -> int:\n"
        "    c = a + b\n"
        "    return c\n"
    )
    src = _setup_file(tmp_path, "src/sig.py", original)
    cfg = OptimizerConfig(target_dirs=("src",), test_dirs=("tests",), min_lines=3)
    target = pick_next_target(tmp_path, cfg)
    assert target is not None

    with pytest.raises(PatchError, match="signature"):
        apply_patch(tmp_path, target, "def fn(a: int, b: int = 2) -> int:\n    return a + b\n", cfg)

    with pytest.raises(PatchError, match="decorators"):
        apply_patch(
            tmp_path,
            target,
            "@lru_cache(maxsize=64)\ndef fn(a: int, b: int = 1) -> int:\n    return a + b\n",
            cfg,
        )

    # Original file must remain completely untouched after rejected patches.
    assert src.read_text(encoding="utf-8") == original


def test_apply_patch_rejects_extra_top_level_code(tmp_path: Path) -> None:
    original = "def ok(x: int) -> int:\n    y = x + 1\n    return y\n"
    _setup_file(tmp_path, "src/extra.py", original)
    cfg = OptimizerConfig(target_dirs=("src",), test_dirs=("tests",), min_lines=3)
    target = pick_next_target(tmp_path, cfg)
    assert target is not None

    with pytest.raises(PatchError, match="exactly one function"):
        apply_patch(
            tmp_path,
            target,
            "import os\ndef ok(x: int) -> int:\n    return x + 1\n",
            cfg,
        )


def test_apply_patch_comments_only_allows_docs_and_blocks_logic_change(tmp_path: Path) -> None:
    original = (
        "def compute(x: int) -> int:\n"
        "    y = x + 1\n"
        "    return y * 2\n"
    )
    src = _setup_file(tmp_path, "src/comment_me.py", original)
    cfg = OptimizerConfig(target_dirs=("src",), test_dirs=("tests",), min_lines=3)
    target = pick_next_target(tmp_path, cfg)
    assert target is not None

    # Rejects any change to executable logic.
    with pytest.raises(PatchError, match="Comment-only patch modified executable code"):
        apply_patch(
            tmp_path,
            target,
            "def compute(x: int) -> int:\n    return (x + 1) * 2\n",
            cfg,
            comments_only=True,
        )
    assert src.read_text(encoding="utf-8") == original

    # Accepts docstring + inline comment when executable AST is identical.
    documented = (
        "def compute(x: int) -> int:\n"
        '    """Increment ``x`` and double the result."""\n'
        "    # Shift by 1 before scaling\n"
        "    y = x + 1\n"
        "    return y * 2\n"
    )
    apply_patch(tmp_path, target, documented, cfg, comments_only=True)
    result = src.read_text(encoding="utf-8")
    assert '"""Increment ``x`` and double the result."""' in result
    assert "# Shift by 1 before scaling" in result
