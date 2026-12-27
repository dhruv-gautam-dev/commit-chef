"""Automated unit-test writer for untested Python functions.

Purpose:
    When ``scanner.py`` picks a function whose body lines are NOT executed by
    existing tests (verified via ``pytest-cov``), this module asks the LLM to
    write a standalone pytest file for ONLY that function and verifies it
    passes cleanly 3 consecutive times before opening a test-only PR.

How it works:
    1. Builds a unique filename ``tests/test_<module>_<function>.py`` (with
       class-method names and duplicate-module disambiguation).
    2. Creates ONLY that brand-new file using exclusive open mode (``"x"``) —
       source code and existing test files are NEVER modified or overwritten.
    3. Validates AST syntax and presence of at least one ``test_*`` function.
    4. Runs ``ruff check <new_test_file>`` in a sanitized environment.
    5. Runs ``pytest`` on ``<new_test_file>`` **3 times** (with ``pytest-cov``
       on run 1 proving the target function's body lines were executed), plus
       one full-suite ``pytest`` run to catch any fixture/import collision.
    6. Retries up to ``max_attempts`` (default 3). On any failure, deletes the
       new test file immediately. After 3 failures, records ``test_failed``.

Architecture role:
    Called by ``main.py`` when the picked target function is untested.
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from optimizer.llm import OptimizerLLM
from optimizer.scanner import (
    OptimizerConfig,
    TargetFunction,
    is_allowed_new_test_path,
    normalize_rel_path,
)
from optimizer.state import StateEntry
from optimizer.validator import (
    ValidationResult,
    check_syntax,
    is_function_covered,
    run_pytest,
    run_pytest_with_coverage,
    run_ruff,
    run_ruff_fix,
)


class TestWriterError(RuntimeError):
    """Raised when generated test code or its target path violates safety rules."""

    __test__ = False


@dataclass(frozen=True)
class TestWriteOutcome:
    """Result returned by ``run_test_writer`` for one untested target function."""

    __test__ = False

    ok: bool
    test_file: str
    reason: str
    attempts: int
    branch_name: str | None
    state_entry: StateEntry


def _slug_part(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return cleaned or "item"


def _has_duplicate_module_stem(
    repo_root: Path,
    target: TargetFunction,
    config: OptimizerConfig,
) -> bool:
    """Return ``True`` if multiple files in ``target_dirs`` share ``target``'s filename stem."""
    target_stem = PurePosixPath(target.file_path).stem.lower()
    stems: Counter[str] = Counter()
    for rel_dir in config.target_dirs:
        base = repo_root / rel_dir
        if not base.is_dir():
            continue
        for py_file in base.rglob("*.py"):
            if py_file.name == "__init__.py":
                continue
            stems[py_file.stem.lower()] += 1
    return stems[target_stem] > 1


def build_test_file_path(
    target: TargetFunction,
    repo_root: Path,
    config: OptimizerConfig,
) -> Path:
    """Build a unique destination path ``<test_dir>/test_<module>_<function>.py``.

    Handles:
      - Class methods (``Class.method`` -> ``class_method``)
      - Duplicate module stems across subpackages (prepends parent dir slug)
      - Existing filename collisions (appends short hash suffix so existing
        test files are never overwritten)
    """
    test_dir = normalize_rel_path(config.test_dirs[0]) if config.test_dirs else "tests"
    posix_path = PurePosixPath(target.file_path)
    module_part = _slug_part(posix_path.stem)
    func_part = _slug_part(target.qualname.replace(".", "_"))

    parts: list[str] = []
    if _has_duplicate_module_stem(repo_root, target, config):
        parent_name = posix_path.parent.name
        if parent_name:
            parts.append(_slug_part(parent_name))
    parts.append(module_part)
    parts.append(func_part)

    base_name = f"test_{'_'.join(parts)}.py"
    rel_candidate = normalize_rel_path(f"{test_dir}/{base_name}")
    full_candidate = repo_root / rel_candidate

    if full_candidate.exists():
        # Never overwrite an existing test file; disambiguate with short hash.
        rel_candidate = normalize_rel_path(
            f"{test_dir}/test_{'_'.join(parts)}_{target.short_hash[:6]}.py"
        )
        full_candidate = repo_root / rel_candidate

    if not is_allowed_new_test_path(rel_candidate, config):
        raise TestWriterError(f"Generated test path is not allowed: {rel_candidate}")

    resolved_root = repo_root.resolve()
    try:
        full_candidate.resolve().relative_to(resolved_root)
    except ValueError as exc:
        raise TestWriterError(
            f"Generated test path escapes repository root: {rel_candidate}"
        ) from exc

    return full_candidate


_SECRET_NAME_RE = re.compile(r"(KEY|SECRET|TOKEN|PASSWORD|CREDENTIAL)", re.IGNORECASE)


def _node_source_slice(lines: list[str], node: ast.AST) -> str:
    start = getattr(node, "lineno", None)
    end = getattr(node, "end_lineno", None)
    if not isinstance(start, int) or not isinstance(end, int):
        return ""
    return "".join(lines[start - 1 : end]).rstrip()


def _format_function_header(lines: list[str], node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """Return a concise function header (def line through closing colon + docstring)."""
    if node.body:
        end_line = node.body[0].lineno - 1
        if end_line < node.lineno:
            end_line = node.lineno
    else:
        end_line = node.end_lineno or node.lineno
    header = "".join(lines[node.lineno - 1 : end_line]).rstrip()
    doc = ast.get_docstring(node)
    if doc:
        first_line = doc.splitlines()[0].strip()
        indent = " " * (node.col_offset + 4)
        return f'{header}\n{indent}"""{first_line}"""\n{indent}...'
    return f"{header}\n{' ' * (node.col_offset + 4)}..."


def extract_target_context(
    repo_root: Path,
    target: TargetFunction,
    config: OptimizerConfig,
    max_chars: int = 3500,
) -> str:
    """Extract compact, secret-free AST context from ``target``'s source file only.

    Includes:
      - Top-level ``import`` / ``from ... import`` lines (exact mock paths).
      - Enclosing class header & ``__init__`` (when ``target`` is a class method).
      - Referenced same-file helper signatures & class/schema definitions
        (skipping any constant name matching secret keywords).
      - Whether ``<test_dir>/conftest.py`` exists (without reading its contents).
    """
    source_path = repo_root / target.file_path
    try:
        raw_text = source_path.read_text(encoding="utf-8")
        tree = ast.parse(raw_text, filename=target.file_path)
    except (OSError, UnicodeDecodeError, SyntaxError):
        return ""

    lines = raw_text.splitlines(keepends=True)
    sections: list[str] = []

    # 1. Top-level imports (exact lines so LLM uses accurate mock paths).
    import_lines = [
        _node_source_slice(lines, node)
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    if import_lines:
        sections.append("# Top-level imports\n" + "\n".join(import_lines))

    # 2. Collect referenced identifier names inside target's AST.
    target_node: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    enclosing_class: ast.ClassDef | None = None
    for node in tree.body:
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.lineno == target.start_line
            and node.name == target.name
        ):
            target_node = node
            break
        if isinstance(node, ast.ClassDef):
            for child in node.body:
                if (
                    isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and child.lineno == target.start_line
                    and child.name == target.name
                ):
                    target_node = child
                    enclosing_class = node
                    break
            if target_node is not None:
                break

    referenced: set[str] = set()
    if target_node is not None:
        for child in ast.walk(target_node):
            if isinstance(child, ast.Name):
                referenced.add(child.id)

    # 3. Enclosing class header & __init__ signature for class methods.
    if enclosing_class is not None:
        class_parts = [f"class {enclosing_class.name}:"]
        if enclosing_class.bases:
            bases = ", ".join(ast.unparse(b) for b in enclosing_class.bases)
            class_parts = [f"class {enclosing_class.name}({bases}):"]
        for item in enclosing_class.body:
            if (
                isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                and item.name == "__init__"
            ):
                class_parts.append(_node_source_slice(lines, item))
                break
        sections.append("# Enclosing class\n" + "\n".join(class_parts))

    # 4. Same-file referenced helper/class definitions (never secret-like constants).
    ref_blocks: list[str] = []
    for node in tree.body:
        if node is target_node or node is enclosing_class:
            continue
        if isinstance(node, ast.ClassDef) and node.name in referenced:
            snippet = _node_source_slice(lines, node)
            if len(snippet) > 900:
                snippet = f"class {node.name}: ..."
            ref_blocks.append(snippet)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in referenced:
            ref_blocks.append(_format_function_header(lines, node))
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if (
                    isinstance(tgt, ast.Name)
                    and tgt.id in referenced
                    and not _SECRET_NAME_RE.search(tgt.id)
                ):
                    ref_blocks.append(_node_source_slice(lines, node))
                    break
    if ref_blocks:
        sections.append("# Referenced same-file definitions\n" + "\n\n".join(ref_blocks))

    # 5. Note if <test_dir>/conftest.py exists (do not read contents).
    if config.test_dirs:
        test_dir = normalize_rel_path(config.test_dirs[0])
        conftest_path = repo_root / test_dir / "conftest.py"
        if conftest_path.is_file():
            sections.append(f"# Note: {test_dir}/conftest.py exists in this repo")

    context = "\n\n".join(sections).strip()
    if len(context) > max_chars:
        context = context[:max_chars].rstrip() + "\n# ...(context truncated)..."
    return context


def infer_module_import(target: TargetFunction) -> str:
    """Infer a Python import path from ``target.file_path``."""
    posix = PurePosixPath(normalize_rel_path(target.file_path))
    parts = list(posix.with_suffix("").parts)
    if parts and parts[0] == "src":
        parts = parts[1:]
    return ".".join(parts)


_FENCE_RE = re.compile(r"^\s*```(?:python|py)?\s*\n(.*?)\n```\s*$", re.DOTALL | re.IGNORECASE)


def _strip_markdown_fences(code: str) -> str:
    """Strip wrapping Markdown code fences if the LLM included them in JSON."""
    cleaned = code.replace("\r\n", "\n").replace("\r", "\n").strip()
    match = _FENCE_RE.match(cleaned)
    if match:
        return match.group(1)
    return cleaned


def validate_generated_test_ast(test_code: str) -> str:
    """Sanitize outer fences, verify valid syntax, and confirm at least one test."""
    if not test_code or not test_code.strip():
        raise TestWriterError("LLM returned empty test_code")
    cleaned = _strip_markdown_fences(test_code)
    try:
        tree = ast.parse(cleaned)
    except SyntaxError as exc:
        lines = cleaned.split("\n")
        lineno = exc.lineno or 0
        bad_line = lines[lineno - 1].strip() if 1 <= lineno <= len(lines) else ""
        detail = f" -> {bad_line!r}" if bad_line else ""
        raise TestWriterError(
            f"Generated test code has invalid Python syntax at line {lineno}: {exc.msg}{detail}"
        ) from exc

    has_test = any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")
        for node in ast.walk(tree)
    )
    if not has_test:
        raise TestWriterError("Generated test code must define at least one test_* function")
    return cleaned


def write_new_test_file(path: Path, test_code: str) -> None:
    """Create a brand-new test file exclusively (never overwriting existing files)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    content = test_code.replace("\r\n", "\n").replace("\r", "\n").rstrip("\n") + "\n"
    try:
        with path.open("x", encoding="utf-8") as handle:
            handle.write(content)
    except FileExistsError as exc:
        raise TestWriterError(f"Refusing to overwrite existing file: {path}") from exc


def delete_test_file(path: Path) -> None:
    """Safely delete a generated test file if it exists."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def build_test_branch_name(target: TargetFunction) -> str:
    """Create a safe, unique branch name for a test-only Pull Request."""
    slug = re.sub(r"[^a-z0-9]+", "-", target.qualname.lower()).strip("-") or "function"
    slug = slug[:40].rstrip("-")
    branch = f"commit-chef/test-{slug}-{target.short_hash}"
    if branch in {"main", "master"}:
        raise ValueError(f"Generated unsafe branch name: {branch}")
    return branch


def build_test_pr_title(target: TargetFunction) -> str:
    """Return a concise PR title and commit message for a test-only PR."""
    return f"test: add tests for {target.qualname}"


def build_test_pr_body(
    target: TargetFunction,
    test_rel_path: str,
    reason: str,
    attempts: int,
) -> str:
    """Return the Markdown PR body for a generated unit-test PR."""
    return (
        "## Summary\n\n"
        f"{reason.strip()}\n\n"
        "## Target\n\n"
        f"- **Source file:** `{target.file_path}`\n"
        f"- **Function:** `{target.qualname}`\n"
        f"- **Hash:** `{target.short_hash}`\n"
        f"- **New test file:** `{test_rel_path}`\n"
        f"- **Attempts:** {attempts}\n\n"
        "## Safety checks\n\n"
        "- [x] No source code or existing test files were modified\n"
        "- [x] New test file passed `ast.parse` and `ruff check` with a sanitized environment\n"
        "- [x] New test file passed `pytest` 3 consecutive times on unchanged code\n"
        "- [x] `pytest-cov` verified the target function's body lines were executed\n"
        "- [x] Full `pytest` suite passed with no regressions\n\n"
        "> Once this PR is merged, this function automatically becomes eligible for optimization.\n"
    )


_E402_BLOCK_RE = re.compile(
    r"E402\b.*?\n\s*-->\s+[^:\r\n]+:(\d+):\d+",
    re.DOTALL,
)


def _annotate_e402_lines(test_file: Path, ruff_output: str) -> bool:
    """Append ``# noqa: E402`` to generated-test import lines placed after mocks/env setup.

    Ensures generated tests that stub ``sys.modules`` or ``os.environ`` before
    importing the target module also pass the repository's own ``ruff check .``
    on future baseline runs.
    """
    line_numbers = {int(match.group(1)) for match in _E402_BLOCK_RE.finditer(ruff_output)}
    if not line_numbers:
        return False

    lines = test_file.read_text(encoding="utf-8").splitlines(keepends=True)
    changed = False
    for lineno in sorted(line_numbers):
        if not (1 <= lineno <= len(lines)):
            continue
        raw = lines[lineno - 1]
        if "noqa" in raw:
            continue
        eol = "\r\n" if raw.endswith("\r\n") else ("\n" if raw.endswith("\n") else "")
        body = raw[: -len(eol)] if eol else raw
        if body.lstrip().startswith(("import ", "from ")):
            lines[lineno - 1] = f"{body}  # noqa: E402{eol}"
            changed = True

    if changed:
        test_file.write_text("".join(lines), encoding="utf-8")
    return changed


_MISSING_ENV_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b([A-Z][A-Z0-9_]{2,})\s+environment variable is not set\b"),
    re.compile(r"\b([A-Z][A-Z0-9_]{2,})\s+env(?:ironment)?\s+var(?:iable)?\s+(?:is\s+)?missing\b"),
    re.compile(r"os\.environ\[['\"]([A-Z][A-Z0-9_]{2,})['\"]\]"),
    re.compile(r"KeyError:\s*['\"]([A-Z][A-Z0-9_]{2,})['\"]"),
    re.compile(r"\b([A-Z][A-Z0-9_]{2,})\s*\n\s*Field required\b"),
)


def _detect_missing_env_var(pytest_output: str) -> str | None:
    """Extract a missing uppercase env var name from a pytest collection error.

    Strictly requires ``ERROR collecting`` so runtime test assertions are never
    auto-shimmed — only import-time environment checks in brand-new test files.
    """
    if "ERROR collecting" not in pytest_output:
        return None
    for pattern in _MISSING_ENV_PATTERNS:
        match = pattern.search(pytest_output)
        if match:
            return match.group(1)
    return None


def _dummy_env_value(var_name: str) -> str:
    """Return a harmless placeholder value matching common env var naming."""
    upper = var_name.upper()
    if "DATABASE_URL" in upper or "DB_URL" in upper:
        return "sqlite+aiosqlite:///:memory:"
    if upper.endswith("_URL"):
        return "https://example.invalid"
    return f"test-{var_name.lower().replace('_', '-')}"


def _inject_env_default(test_file: Path, var_name: str) -> bool:
    """Insert ``os.environ.setdefault(var_name, dummy)`` before imports in a new test file."""
    content = test_file.read_text(encoding="utf-8")
    if f'setdefault("{var_name}"' in content or f"setdefault('{var_name}'" in content:
        return False

    dummy_val = _dummy_env_value(var_name)
    stmt = f'os.environ.setdefault("{var_name}", "{dummy_val}")'
    lines = content.splitlines(keepends=True)

    # Keep `from __future__ import ...` strictly at the top (Python syntax requirement).
    insert_at = 0
    while insert_at < len(lines):
        stripped = lines[insert_at].strip()
        if (
            not stripped
            or stripped.startswith("#")
            or stripped.startswith("from __future__ import ")
        ):
            insert_at += 1
        else:
            break

    has_os_import = bool(re.search(r"^\s*import\s+os\b", content, re.MULTILINE))
    prefix_lines = [] if has_os_import else ["import os\n"]
    prefix_lines.append(f"{stmt}\n")
    if insert_at < len(lines) and lines[insert_at].strip():
        prefix_lines.append("\n")

    new_lines = [*lines[:insert_at], *prefix_lines, *lines[insert_at:]]
    test_file.write_text("".join(new_lines), encoding="utf-8")
    return True


def _run_ruff_clean(
    repo_root: Path,
    test_file: Path,
    rel_test: str,
    config: OptimizerConfig,
) -> ValidationResult:
    """Run safe ``ruff check --fix``, annotate ``E402`` if needed, and verify."""
    run_ruff_fix(
        repo_root=repo_root,
        target_paths=[rel_test],
        timeout_seconds=config.ruff_timeout_seconds,
        max_error_chars=config.max_error_chars,
    )
    ruff_res = run_ruff(
        repo_root=repo_root,
        target_paths=[rel_test],
        timeout_seconds=config.ruff_timeout_seconds,
        max_error_chars=config.max_error_chars,
    )
    if not ruff_res.ok and "E402" in ruff_res.error:
        if _annotate_e402_lines(test_file, ruff_res.error):
            ruff_res = run_ruff(
                repo_root=repo_root,
                target_paths=[rel_test],
                timeout_seconds=config.ruff_timeout_seconds,
                max_error_chars=config.max_error_chars,
            )
    return ruff_res


def verify_written_tests(
    repo_root: Path,
    target: TargetFunction,
    test_file: Path,
    config: OptimizerConfig,
    repeats: int = 3,
    max_env_shims: int = 3,
) -> ValidationResult:
    """Verify a newly generated test file (syntax, ruff, 3x pytest + coverage, full suite)."""
    syntax_res = check_syntax(test_file)
    if not syntax_res.ok:
        return syntax_res

    rel_test = normalize_rel_path(test_file.resolve().relative_to(repo_root.resolve()))
    ruff_res = _run_ruff_clean(repo_root, test_file, rel_test, config)
    if not ruff_res.ok:
        return ruff_res

    # Run 1: verify tests collect, pass, and execute target's body lines via pytest-cov.
    # If collection fails strictly due to a missing import-time env var, inject a harmless
    # dummy os.environ.setdefault(...) at the top of this new test file and re-verify.
    cov_parent = normalize_rel_path(PurePosixPath(target.file_path).parent) or "."
    cov_res = run_pytest_with_coverage(
        repo_root=repo_root,
        cov_targets=[cov_parent],
        test_paths=[rel_test],
        allow_no_tests=False,
        timeout_seconds=config.pytest_timeout_seconds,
        max_error_chars=config.max_error_chars,
    )
    shims_applied = 0
    while not cov_res.validation.ok and shims_applied < max_env_shims:
        missing_var = _detect_missing_env_var(cov_res.validation.error)
        if not missing_var or not _inject_env_default(test_file, missing_var):
            break
        shims_applied += 1
        ruff_res = _run_ruff_clean(repo_root, test_file, rel_test, config)
        if not ruff_res.ok:
            return ruff_res
        cov_res = run_pytest_with_coverage(
            repo_root=repo_root,
            cov_targets=[cov_parent],
            test_paths=[rel_test],
            allow_no_tests=False,
            timeout_seconds=config.pytest_timeout_seconds,
            max_error_chars=config.max_error_chars,
        )

    if not cov_res.validation.ok:
        return cov_res.validation
    if not is_function_covered(target, cov_res.executed_lines, repo_root):
        return ValidationResult(
            ok=False,
            stage="pytest",
            error=(
                f"Generated tests passed but did NOT execute any body lines of "
                f"{target.file_path}::{target.qualname}."
            ),
        )

    # Runs 2..repeats: prove deterministic passing on unchanged code.
    for run_idx in range(2, repeats + 1):
        repeat_res = run_pytest(
            repo_root=repo_root,
            test_paths=[rel_test],
            allow_no_tests=False,
            timeout_seconds=config.pytest_timeout_seconds,
            max_error_chars=config.max_error_chars,
        )
        if not repeat_res.ok:
            return ValidationResult(
                ok=False,
                stage="pytest",
                error=f"Repeat run {run_idx}/{repeats} failed:\n{repeat_res.error}",
            )

    # Final safety check: full test suite has no import/fixture collisions.
    return run_pytest(
        repo_root=repo_root,
        allow_no_tests=False,
        timeout_seconds=config.pytest_timeout_seconds,
        max_error_chars=config.max_error_chars,
    )


def run_test_writer(
    repo_root: Path,
    target: TargetFunction,
    config: OptimizerConfig,
    llm_client: OptimizerLLM,
    dry_run: bool = False,
    max_attempts: int | None = None,
) -> TestWriteOutcome:
    """Attempt up to ``max_attempts`` times to write verified unit tests for ``target``.

    Always deletes the generated file on failure or in ``--dry-run`` mode.
    """
    attempts_limit = max_attempts if max_attempts is not None else config.max_attempts
    write_tests_fn = getattr(llm_client, "write_tests", None)
    if write_tests_fn is None:
        entry = StateEntry(
            code_hash=target.code_hash,
            file_path=target.file_path,
            qualname=target.qualname,
            status="test_failed",
            reason="LLM client does not support test generation.",
            attempts=0,
        )
        return TestWriteOutcome(
            ok=False,
            test_file="",
            reason=entry.reason,
            attempts=0,
            branch_name=None,
            state_entry=entry,
        )

    test_path = build_test_file_path(target, repo_root, config)
    rel_test_path = normalize_rel_path(test_path.relative_to(repo_root))
    module_import = infer_module_import(target)
    module_context = extract_target_context(repo_root, target, config)
    last_error: str | None = None
    attempts_used = 0

    for attempt in range(1, attempts_limit + 1):
        attempts_used = attempt
        llm_res = write_tests_fn(
            target,
            module_import,
            last_error=last_error,
            context=module_context,
        )

        try:
            cleaned_code = validate_generated_test_ast(llm_res.test_code)
            write_new_test_file(test_path, cleaned_code)
        except TestWriterError as exc:
            delete_test_file(test_path)
            last_error = f"Test generation error: {exc}"
            continue

        validation = verify_written_tests(repo_root, target, test_path, config, repeats=3)
        if not validation.ok:
            delete_test_file(test_path)
            last_error = f"{validation.stage} failed:\n{validation.error}"
            continue

        branch_name = build_test_branch_name(target)
        if dry_run:
            # Keep developer's working tree completely clean during --dry-run.
            delete_test_file(test_path)

        entry = StateEntry(
            code_hash=target.code_hash,
            file_path=target.file_path,
            qualname=target.qualname,
            status="test_pr_open",
            reason=llm_res.reason,
            attempts=attempt,
            branch=None if dry_run else branch_name,
        )
        return TestWriteOutcome(
            ok=True,
            test_file=rel_test_path,
            reason=llm_res.reason,
            attempts=attempt,
            branch_name=branch_name,
            state_entry=entry,
        )

    delete_test_file(test_path)
    failure_reason = last_error or "All test-writer attempts failed."
    entry = StateEntry(
        code_hash=target.code_hash,
        file_path=target.file_path,
        qualname=target.qualname,
        status="test_failed",
        reason=failure_reason,
        attempts=attempts_used,
    )
    return TestWriteOutcome(
        ok=False,
        test_file=rel_test_path,
        reason=failure_reason,
        attempts=attempts_used,
        branch_name=None,
        state_entry=entry,
    )
