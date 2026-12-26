"""AST-based target function scanner and ``optimizer.yaml`` config loader.

Purpose:
    Finds ONE eligible, untested-never, unprocessed Python function to optimize
    during each daily run of commit-chef.

How it works:
    1. Loads ``optimizer.yaml`` into a validated ``OptimizerConfig`` object.
    2. Walks only Python files inside ``target_dirs``, strictly blocking
       protected paths (``tests/``, ``optimizer/``, ``.github/``, configs,
       and any ``.env*`` file).
    3. Keeps only files that have a matching test file (``test_<name>.py`` or
       ``<name>_test.py``) inside ``test_dirs``.
    4. Parses each file with ``ast`` (top-level functions and class methods;
       nested inner functions are excluded).
    5. Computes the normalized SHA-256 hash of each function (including
       decorators) and skips hashes already recorded on ``optimizer-state``.
    6. Returns the first eligible ``TargetFunction`` in deterministic order.

Architecture role:
    Called by ``main.py`` after loading ``optimizer-state`` hashes. Also exports
    ``is_allowed_target`` and ``signature_dump`` so ``patcher.py`` enforces the
    exact same safety and signature rules.
"""

from __future__ import annotations

import ast
import fnmatch
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from optimizer.state import DEFAULT_STATE_BRANCH, compute_function_hash

# Hardcoded paths that commit-chef is NEVER allowed to scan or modify,
# regardless of what someone puts in optimizer.yaml.
PROTECTED_PREFIXES: tuple[str, ...] = (
    "tests/",
    "optimizer/",
    ".github/",
    ".git/",
    ".venv/",
    "venv/",
)

PROTECTED_FILENAMES: frozenset[str] = frozenset(
    {
        "optimizer.yaml",
        "optimizer.yml",
        "pyproject.toml",
        "setup.cfg",
        "setup.py",
    }
)

_ENV_FILE_RE = re.compile(r"^\.env(\..+)?$", re.IGNORECASE)


class ConfigError(RuntimeError):
    """Raised when ``optimizer.yaml`` is missing or invalid."""


@dataclass(frozen=True)
class OptimizerConfig:
    """Validated runtime settings loaded from ``optimizer.yaml``."""

    target_dirs: tuple[str, ...] = ("src",)
    test_dirs: tuple[str, ...] = ("tests",)
    exclude_globs: tuple[str, ...] = ("**/__init__.py",)
    min_lines: int = 4
    max_attempts: int = 3
    max_functions_per_run: int = 5
    enable_comment_fallback: bool = True
    base_branch: str = "main"
    state_branch: str = DEFAULT_STATE_BRANCH
    pr_label: str = "commit-chef"
    ruff_timeout_seconds: int = 60
    pytest_timeout_seconds: int = 300
    max_error_chars: int = 4000


def normalize_rel_path(path: str | Path) -> str:
    """Convert a relative path to a clean POSIX string (forward slashes)."""
    raw = str(path).replace("\\", "/").strip()
    while raw.startswith("./"):
        raw = raw[2:]
    return raw.rstrip("/")


def is_protected_path(rel_posix_path: str) -> bool:
    """Return ``True`` if ``rel_posix_path`` points to a protected file/dir."""
    norm = normalize_rel_path(rel_posix_path)
    if not norm or norm.startswith("/") or ".." in PurePosixPath(norm).parts:
        return True
    # Windows drive letter check (e.g. C:/...)
    if re.match(r"^[A-Za-z]:/", norm):
        return True

    lower = norm.lower()
    if any(lower.startswith(prefix) for prefix in PROTECTED_PREFIXES):
        return True

    name = PurePosixPath(norm).name
    if name.lower() in PROTECTED_FILENAMES:
        return True
    if _ENV_FILE_RE.match(name):
        return True
    return False


def _matches_any_glob(rel_posix_path: str, globs: tuple[str, ...]) -> bool:
    """Return ``True`` if ``rel_posix_path`` matches any configured exclusion glob."""
    for pattern in globs:
        pat = normalize_rel_path(pattern)
        if fnmatch.fnmatch(rel_posix_path, pat):
            return True
        if pat.startswith("**/") and fnmatch.fnmatch(rel_posix_path, pat[3:]):
            return True
    return False


def is_allowed_target(rel_posix_path: str, config: OptimizerConfig) -> bool:
    """Check whether ``rel_posix_path`` is permitted to be scanned and edited."""
    norm = normalize_rel_path(rel_posix_path)
    if is_protected_path(norm):
        return False
    if not norm.endswith(".py"):
        return False

    in_target_dir = any(
        norm == d or norm.startswith(f"{d}/")
        for d in (normalize_rel_path(t) for t in config.target_dirs)
        if d
    )
    if not in_target_dir:
        return False

    return not _matches_any_glob(norm, config.exclude_globs)


def is_allowed_new_test_path(rel_posix_path: str, config: OptimizerConfig) -> bool:
    """Check whether ``rel_posix_path`` is a safe destination for a new test file.

    Enforces that generated test files live strictly inside ``test_dirs``,
    match ``test_*.py``, contain no path traversal, and stay inside the repo.
    """
    norm = normalize_rel_path(rel_posix_path)
    if not norm or norm.startswith("/") or ".." in PurePosixPath(norm).parts:
        return False
    if re.match(r"^[A-Za-z]:/", norm):
        return False
    name = PurePosixPath(norm).name
    if not (name.startswith("test_") and name.endswith(".py")):
        return False
    return any(
        norm == d or norm.startswith(f"{d}/")
        for d in (normalize_rel_path(t) for t in config.test_dirs)
        if d
    )


def _as_str_tuple(value: Any, field_name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    if value is None:
        return default
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ConfigError(f"{field_name!r} must be a list of strings")
    return tuple(normalize_rel_path(item) for item in value)


def _as_positive_int(value: Any, field_name: str, default: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigError(f"{field_name!r} must be a positive integer")
    return value


def _as_bool(value: Any, field_name: str, default: bool) -> bool:
    if value is None:
        return default
    if not isinstance(value, bool):
        raise ConfigError(f"{field_name!r} must be a boolean")
    return value


def load_config(config_path: Path) -> OptimizerConfig:
    """Load and validate ``optimizer.yaml`` into an ``OptimizerConfig``."""
    if not config_path.exists():
        raise ConfigError(f"Config file not found: {config_path}")

    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Failed to parse {config_path}: {exc}") from exc

    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ConfigError("optimizer.yaml root must be a YAML mapping")

    return OptimizerConfig(
        target_dirs=_as_str_tuple(raw.get("target_dirs"), "target_dirs", ("src",)),
        test_dirs=_as_str_tuple(raw.get("test_dirs"), "test_dirs", ("tests",)),
        exclude_globs=_as_str_tuple(raw.get("exclude_globs"), "exclude_globs", ("**/__init__.py",)),
        min_lines=_as_positive_int(raw.get("min_lines"), "min_lines", 4),
        max_attempts=_as_positive_int(raw.get("max_attempts"), "max_attempts", 3),
        max_functions_per_run=_as_positive_int(
            raw.get("max_functions_per_run"), "max_functions_per_run", 5
        ),
        enable_comment_fallback=_as_bool(
            raw.get("enable_comment_fallback"), "enable_comment_fallback", True
        ),
        base_branch=str(raw.get("base_branch") or "main"),
        state_branch=str(raw.get("state_branch") or DEFAULT_STATE_BRANCH),
        pr_label=str(raw.get("pr_label") or "commit-chef"),
        ruff_timeout_seconds=_as_positive_int(
            raw.get("ruff_timeout_seconds"), "ruff_timeout_seconds", 60
        ),
        pytest_timeout_seconds=_as_positive_int(
            raw.get("pytest_timeout_seconds"), "pytest_timeout_seconds", 300
        ),
        max_error_chars=_as_positive_int(raw.get("max_error_chars"), "max_error_chars", 4000),
    )


def signature_dump(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """Return a canonical AST fingerprint of a function's name and signature.

    Comparing this before and after patching guarantees the LLM cannot rename
    a function, change sync/async kind, alter parameters/defaults, or change
    type annotations.
    """
    kind = "async" if isinstance(node, ast.AsyncFunctionDef) else "sync"
    args_dump = ast.dump(node.args, include_attributes=False)
    returns_dump = ast.dump(node.returns, include_attributes=False) if node.returns else "None"
    return f"{kind}:{node.name}:{args_dump}->{returns_dump}"


@dataclass(frozen=True)
class TargetFunction:
    """Represents a single function selected by ``scanner.py`` for optimization."""

    file_path: str
    name: str
    qualname: str
    start_line: int
    decorator_start_line: int
    end_line: int
    indent: str
    source: str
    body_source: str
    code_hash: str
    is_async: bool
    signature_dump: str
    test_files: tuple[str, ...]
    body_lines: tuple[int, ...] = ()

    @property
    def short_hash(self) -> str:
        """Short 8-character hash prefix used in branch names and logs."""
        return self.code_hash[:8]


def _collect_executable_body_lines(node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[int, ...]:
    """Collect executable line numbers inside ``node.body`` (excluding docstrings)."""
    stmts = node.body
    if (
        stmts
        and isinstance(stmts[0], ast.Expr)
        and isinstance(stmts[0].value, ast.Constant)
        and isinstance(stmts[0].value.value, str)
    ):
        stmts = stmts[1:]

    lines: set[int] = set()
    for stmt in stmts:
        for child in ast.walk(stmt):
            lineno = getattr(child, "lineno", None)
            if isinstance(lineno, int) and lineno > node.lineno:
                lines.add(lineno)
    return tuple(sorted(lines))


def find_matching_test_files(
    source_file: Path,
    repo_root: Path,
    test_dirs: tuple[str, ...],
) -> tuple[str, ...]:
    """Locate test files matching ``source_file`` (including generated test writer files).

    Recognizes:
      - ``test_<stem>.py`` and ``<stem>_test.py``
      - ``test_<stem>_<func>.py`` (generated by ``test_writer.py``)
      - ``test_<parent>_<stem>_<func>.py`` (disambiguated duplicate module names)
    """
    stem = source_file.stem.lower()
    exact_names = {f"test_{stem}.py", f"{stem}_test.py"}
    prefix_token = f"test_{stem}_"
    infix_token = f"_{stem}_"

    matches: list[str] = []
    for rel_dir in test_dirs:
        test_root = repo_root / rel_dir
        if not test_root.is_dir():
            continue
        for candidate in sorted(test_root.rglob("*.py")):
            lower_name = candidate.name.lower()
            is_match = lower_name in exact_names or (
                lower_name.endswith(".py")
                and (
                    lower_name.startswith(prefix_token)
                    or (lower_name.startswith("test_") and infix_token in lower_name)
                )
            )
            if is_match:
                rel = normalize_rel_path(candidate.relative_to(repo_root))
                matches.append(rel)
    return tuple(sorted(set(matches)))


def _leading_whitespace(line: str) -> str:
    return line[: len(line) - len(line.lstrip(" \t"))]


def _extract_functions_from_file(
    file_path: Path,
    rel_path: str,
    test_files: tuple[str, ...],
    min_lines: int,
) -> list[TargetFunction]:
    """Parse ``file_path`` with ``ast`` and collect top-level functions & class methods."""
    try:
        raw_text = file_path.read_text(encoding="utf-8")
        tree = ast.parse(raw_text, filename=rel_path)
    except (OSError, UnicodeDecodeError, SyntaxError):
        return []

    lines = raw_text.splitlines(keepends=True)
    targets: list[TargetFunction] = []

    def _visit_body(body: list[ast.stmt], class_prefix: list[str]) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                # Recurse into class bodies so methods are supported with qualname Class.method.
                _visit_body(node.body, [*class_prefix, node.name])
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                # Skip nested inner functions automatically by not recursing into node.body.
                if node.end_lineno is None:
                    continue
                if class_prefix and node.name == "__init__":
                    continue
                line_count = node.end_lineno - node.lineno + 1
                if line_count < min_lines:
                    continue

                decorator_start = (
                    min(d.lineno for d in node.decorator_list)
                    if node.decorator_list
                    else node.lineno
                )
                source = "".join(lines[decorator_start - 1 : node.end_lineno])
                body_source = "".join(lines[node.lineno - 1 : node.end_lineno])
                indent = _leading_whitespace(lines[node.lineno - 1])
                qualname = ".".join([*class_prefix, node.name])
                targets.append(
                    TargetFunction(
                        file_path=rel_path,
                        name=node.name,
                        qualname=qualname,
                        start_line=node.lineno,
                        decorator_start_line=decorator_start,
                        end_line=node.end_lineno,
                        indent=indent,
                        source=source,
                        body_source=body_source,
                        code_hash=compute_function_hash(source),
                        is_async=isinstance(node, ast.AsyncFunctionDef),
                        signature_dump=signature_dump(node),
                        test_files=test_files,
                        body_lines=_collect_executable_body_lines(node),
                    )
                )

    _visit_body(tree.body, [])
    return targets


def scan_candidates(
    repo_root: Path,
    config: OptimizerConfig,
    processed_hashes: set[str] | None = None,
    require_test_file: bool = False,
) -> list[TargetFunction]:
    """Return all eligible, unprocessed target functions in deterministic order.

    By default, functions from files without matching test files are included
    so ``main.py`` can route them to ``test_writer.py`` (verified via
    ``pytest-cov``). Pass ``require_test_file=True`` to restrict to files that
    already have matching test filenames.
    """
    seen_hashes = processed_hashes or set()
    candidates: list[TargetFunction] = []

    seen_files: set[str] = set()
    for rel_dir in config.target_dirs:
        base_dir = repo_root / rel_dir
        if not base_dir.is_dir():
            continue
        for py_file in sorted(base_dir.rglob("*.py")):
            rel_path = normalize_rel_path(py_file.relative_to(repo_root))
            if rel_path in seen_files:
                continue
            seen_files.add(rel_path)

            if not is_allowed_target(rel_path, config):
                continue

            test_files = find_matching_test_files(py_file, repo_root, config.test_dirs)
            if require_test_file and not test_files:
                continue

            for target in _extract_functions_from_file(
                py_file, rel_path, test_files, config.min_lines
            ):
                if target.code_hash not in seen_hashes:
                    candidates.append(target)

    candidates.sort(key=lambda t: (t.file_path, t.start_line))
    return candidates


def pick_next_target(
    repo_root: Path,
    config: OptimizerConfig,
    processed_hashes: set[str] | None = None,
    require_test_file: bool = False,
) -> TargetFunction | None:
    """Pick ONE unprocessed function, or ``None`` if exhausted."""
    candidates = scan_candidates(
        repo_root,
        config,
        processed_hashes=processed_hashes,
        require_test_file=require_test_file,
    )
    return candidates[0] if candidates else None
