"""Exact-span AST-verified function patcher with byte-exact rollback.

Purpose:
    Replaces ONLY the single target function inside its source file while
    keeping all decorators, indentation, line endings (Windows CRLF or Linux
    LF), comments, and surrounding code completely untouched.

How it works:
    1. Re-checks that the target path is allowed and stays inside ``repo_root``.
    2. Captures the original file's exact bytes inside a ``PatchBackup`` so any
       later failure can restore the file byte-for-byte.
    3. Parses the LLM's ``updated_code`` with ``ast`` and checks:
       - It defines exactly ONE ``def`` / ``async def`` function.
       - Its name, async/sync kind, arguments, defaults, and annotations match
         the original ``signature_dump``.
       - If the LLM echoed decorator lines, they match the original decorators
         and are stripped so the original decorators remain verbatim without
         duplication.
    4. Re-indents the function body to match ``target.indent`` and splices it
       into ``lines[target.start_line - 1 : target.end_line]``.
    5. Runs ``ast.parse`` on the full result before writing to disk.

Architecture role:
    Called by ``main.py`` after ``llm.py`` returns ``changed=True``. If patching
    or ``validator.py`` fails, ``main.py`` calls ``restore_file(backup)``.
"""

from __future__ import annotations

import ast
import textwrap
from dataclasses import dataclass
from pathlib import Path

from optimizer.scanner import OptimizerConfig, TargetFunction, is_allowed_target, signature_dump


class PatchError(RuntimeError):
    """Raised when an LLM patch violates safety, syntax, or signature rules."""


@dataclass(frozen=True)
class PatchBackup:
    """Stores the original raw bytes of a file before patching for rollback."""

    file_path: Path
    original_bytes: bytes


def restore_file(backup: PatchBackup) -> None:
    """Restore a file byte-for-byte from its pre-patch ``PatchBackup``."""
    backup.file_path.write_bytes(backup.original_bytes)


def _detect_newline(text: str) -> str:
    """Return ``'\\r\\n'`` if the file uses CRLF line endings, otherwise ``'\\n'``."""
    return "\r\n" if "\r\n" in text else "\n"


def _decorator_dumps(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    return [ast.dump(dec, include_attributes=False) for dec in node.decorator_list]


def _extract_original_node(
    file_text: str, target: TargetFunction
) -> ast.FunctionDef | ast.AsyncFunctionDef:
    """Locate the original AST function node inside ``file_text``."""
    try:
        tree = ast.parse(file_text, filename=target.file_path)
    except SyntaxError as exc:
        raise PatchError(f"Original file has syntax error: {exc}") from exc

    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.lineno == target.start_line
            and node.name == target.name
        ):
            return node
    raise PatchError(
        f"Could not locate {target.qualname!r} at line {target.start_line} in {target.file_path}"
    )


def _strip_docstring(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> ast.FunctionDef | ast.AsyncFunctionDef:
    """Return a shallow copy of ``node`` with a leading docstring removed."""
    import copy

    clone = copy.deepcopy(node)
    if (
        clone.body
        and isinstance(clone.body[0], ast.Expr)
        and isinstance(clone.body[0].value, ast.Constant)
        and isinstance(clone.body[0].value.value, str)
    ):
        clone.body = clone.body[1:] or [ast.Pass()]
    return clone


def _prepare_replacement_lines(
    updated_code: str,
    original_node: ast.FunctionDef | ast.AsyncFunctionDef,
    target: TargetFunction,
    newline: str,
    trailing_newline: bool,
    comments_only: bool = False,
) -> list[str]:
    """Validate ``updated_code`` and format it to match indentation and line endings."""
    if not updated_code or not updated_code.strip():
        raise PatchError("LLM returned empty updated_code")

    normalized_snippet = updated_code.replace("\r\n", "\n").replace("\r", "\n")
    dedented = textwrap.dedent(normalized_snippet).strip("\n")

    try:
        snippet_tree = ast.parse(dedented)
    except SyntaxError as exc:
        raise PatchError(f"Updated code has invalid Python syntax: {exc}") from exc

    if len(snippet_tree.body) != 1 or not isinstance(
        snippet_tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)
    ):
        raise PatchError(
            "Updated code must contain exactly one function definition (no extra top-level code)"
        )

    new_node = snippet_tree.body[0]
    new_sig = signature_dump(new_node)
    if new_sig != target.signature_dump:
        raise PatchError(
            "Updated code changed the function name, async kind, or signature "
            f"(expected {target.signature_dump}, got {new_sig})"
        )

    # Decorators are always kept verbatim from the original file.
    # If the LLM echoed decorators, ensure they match and strip them out.
    snippet_lines = dedented.split("\n")
    if new_node.decorator_list:
        if _decorator_dumps(new_node) != _decorator_dumps(original_node):
            raise PatchError("Updated code modified the function's decorators")
        snippet_lines = snippet_lines[new_node.lineno - 1 :]

    if comments_only:
        old_stripped = ast.dump(_strip_docstring(original_node), include_attributes=False)
        new_stripped = ast.dump(_strip_docstring(new_node), include_attributes=False)
        if old_stripped != new_stripped:
            raise PatchError(
                "Comment-only patch modified executable code (only docstrings/comments allowed)"
            )
        old_body_norm = textwrap.dedent(
            target.body_source.replace("\r\n", "\n").replace("\r", "\n")
        ).strip()
        new_body_norm = "\n".join(snippet_lines).strip()
        if new_body_norm == old_body_norm:
            raise PatchError("Comment-only patch made no changes to the function")

    reindented: list[str] = []
    last_idx = len(snippet_lines) - 1
    for idx, line in enumerate(snippet_lines):
        # Preserve blank lines as truly empty (do not add trailing whitespace).
        content = f"{target.indent}{line}" if line.strip() else ""
        eol = newline if (idx < last_idx or trailing_newline) else ""
        reindented.append(content + eol)
    return reindented


def apply_patch(
    repo_root: Path,
    target: TargetFunction,
    updated_code: str,
    config: OptimizerConfig,
    comments_only: bool = False,
) -> PatchBackup:
    """Safely replace ``target`` in place and return a backup for rollback.

    Raises ``PatchError`` without writing to disk if any safety, syntax,
    decorator, or signature rule fails.
    """
    if not is_allowed_target(target.file_path, config):
        raise PatchError(f"Refusing to patch protected or disallowed path: {target.file_path}")

    resolved_root = repo_root.resolve()
    file_path = (repo_root / target.file_path).resolve()
    try:
        file_path.relative_to(resolved_root)
    except ValueError as exc:
        raise PatchError(f"Target path escapes repository root: {target.file_path}") from exc

    if not file_path.is_file():
        raise PatchError(f"Target file does not exist: {target.file_path}")

    original_bytes = file_path.read_bytes()
    backup = PatchBackup(file_path=file_path, original_bytes=original_bytes)

    try:
        original_text = original_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PatchError(f"Target file is not valid UTF-8: {exc}") from exc

    newline = _detect_newline(original_text)
    original_node = _extract_original_node(original_text, target)

    lines = original_text.splitlines(keepends=True)
    if target.start_line < 1 or target.end_line > len(lines) or target.start_line > target.end_line:
        raise PatchError(
            f"Invalid target line span {target.start_line}-{target.end_line} "
            f"for {target.file_path} ({len(lines)} lines)"
        )

    trailing_newline = lines[target.end_line - 1].endswith(("\n", "\r"))
    replacement_lines = _prepare_replacement_lines(
        updated_code=updated_code,
        original_node=original_node,
        target=target,
        newline=newline,
        trailing_newline=trailing_newline,
        comments_only=comments_only,
    )

    new_lines = [
        *lines[: target.start_line - 1],
        *replacement_lines,
        *lines[target.end_line :],
    ]
    new_text = "".join(new_lines)

    try:
        ast.parse(new_text, filename=target.file_path)
    except SyntaxError as exc:
        raise PatchError(f"Patched file failed syntax check: {exc}") from exc

    file_path.write_bytes(new_text.encode("utf-8"))
    return backup
