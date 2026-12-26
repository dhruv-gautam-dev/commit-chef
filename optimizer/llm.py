"""OpenAI Structured Outputs client and offline ``FakeLLMClient`` for dry-runs.

Purpose:
    Asks an LLM to suggest a safe, behavior-preserving optimization for ONE
    Python function and returns a strictly typed ``OptimizationResult``.

How it works:
    - Defines ``OptimizationResult`` (Pydantic model) with ``updated_code``,
      ``changed`` (bool), and ``reason``.
    - ``OpenAIOptimizerClient`` reads ``OPENAI_API_KEY``, ``OPENAI_MODEL``, and
      optional ``OPENAI_BASE_URL`` solely from environment variables (never
      hardcoding keys and never reading or sending ``.env`` files). Setting
      ``OPENAI_BASE_URL`` lets you use OpenAI-compatible providers like Google
      Gemini without changing code.
    - Sends only the target function source, its path/name, and the previous
      validation error (if retrying).
    - ``FakeLLMClient`` provides a deterministic offline response for
      ``--dry-run`` with zero network calls or API keys.

Architecture role:
    Called by ``main.py`` inside the retry loop (up to 3 attempts). Its output
    is handed to ``patcher.py`` when ``changed`` is ``True``, or recorded as
    ``no_change`` on ``optimizer-state`` when ``changed`` is ``False``.
"""

from __future__ import annotations

import os
from typing import Any, Protocol

from openai import APIStatusError, OpenAI
from pydantic import BaseModel, Field

from optimizer.scanner import TargetFunction

SYSTEM_PROMPT = """You are commit-chef, a careful Python code optimization assistant.
You receive ONE Python function (and optionally the error from your previous attempt).

Rules you MUST follow:
1. Keep the EXACT function name, async/sync kind, parameter list, defaults, type annotations,
   return annotation, and observable behavior (including exceptions and edge cases).
2. Do NOT add new external dependencies or extra top-level statements/imports.
3. Return ONLY the single function definition in `updated_code` (omit decorator lines;
   the patcher preserves the original decorators automatically).
4. Prefer meaningful, readable improvements (performance, clarity, avoiding redundant work).
5. "No change needed" is a VALID and good answer. If the function is already clean and
   efficient, set `changed` to false, leave `updated_code` empty, and briefly explain why.
6. Never guess or request secrets, credentials, or `.env` files.
"""

COMMENT_SYSTEM_PROMPT = """You are commit-chef, a careful Python documentation assistant.
You receive ONE Python function (and optionally the error from your previous attempt).
Your ONLY job is to improve clarity by adding a concise docstring and/or brief inline
comments explaining complex or non-obvious logic.

Rules you MUST follow:
1. Do NOT change ANY executable code, control flow, variable names, literals, or logic.
2. Keep the EXACT function name, async/sync kind, parameter list, defaults, type annotations,
   and return annotation.
3. Return ONLY the single function definition in `updated_code` (omit decorator lines).
4. Add short, genuinely useful comments (why something is done, edge cases, non-obvious steps).
   Avoid noisy comments that just restate trivial lines.
5. If the function already has a clear docstring and adequate comments, set `changed` to false,
   leave `updated_code` empty, and briefly explain why.
6. Never guess or request secrets, credentials, or `.env` files.
"""

TEST_WRITER_SYSTEM_PROMPT = """You are commit-chef, a careful Python unit-test author.
You receive ONE Python function and its import path (and optionally the error from a previous
attempt). Write a single standalone pytest file testing ONLY that function.

Rules you MUST follow:
1. Cover normal cases, edge cases (empty inputs, boundaries, None/zero/negatives), and error
   cases (`pytest.raises(...)` where applicable).
2. Mock ALL network, HTTP, database, LLM, and external API calls using `unittest.mock` or
   `monkeypatch` (pytest runs with NO API keys, NO tokens, and NO live network access).
3. Test ONLY the given function (do not edit or propose changes to source code or other tests).
4. Make sure the tests actually CALL and execute the target function's body lines.
5. Output raw, valid, clean Python code formatted for Ruff (line length <= 100, sorted imports,
   `from __future__ import annotations`, no unused imports or variables). Do NOT wrap `test_code`
   in Markdown code fences (no triple backticks).
6. If importing the target module raises a missing-env error (`ValidationError`, `KeyError`,
   `ValueError` for `DATABASE_URL`, `SECRET_KEY`, `API_KEY`, etc.), set harmless dummy values via
   `os.environ.setdefault(...)` BEFORE importing the target module, and either put the import
   INSIDE the test function/fixture OR append `# noqa: E402` to that import line.
   Do NOT stub compiled runtime dependencies like `greenlet` with `MagicMock()`.
7. For `async def` functions, do NOT assume `pytest-asyncio` is installed. Write synchronous
   `def test_...():` functions and call `asyncio.run(...)` from Python's built-in `asyncio`.
8. Mock dependencies at the EXACT import path shown in the module imports context (for example,
   `patch("pkg.module.helper")`). For class methods, construct the instance using the provided
   `__init__` signature (or `object.__new__(ClassName)` / `MagicMock(spec=...)` if `__init__`
   connects to live services).
9. Never include secrets, credentials, or `.env` references.
"""


class LLMConfigError(RuntimeError):
    """Raised when required OpenAI environment variables are missing."""


class LLMResponseError(RuntimeError):
    """Raised when the LLM fails to return a valid structured response."""


class OptimizationResult(BaseModel):
    """Structured output returned by the LLM for one optimization attempt."""

    updated_code: str = Field(
        description=(
            "The full updated Python function definition without decorators, or empty if unchanged."
        )
    )
    changed: bool = Field(
        description="True if a worthwhile optimization is proposed; False if no change is needed."
    )
    reason: str = Field(
        description="Short, clear explanation of the optimization or why no change is needed."
    )


class TestGenerationResult(BaseModel):
    """Structured output returned by the LLM when generating unit tests."""

    __test__ = False

    test_code: str = Field(
        description="Complete standalone pytest file contents testing only the target function."
    )
    reason: str = Field(
        description="Short summary of the normal, edge, and error cases covered."
    )


class OptimizerLLM(Protocol):
    """Minimal protocol implemented by both real and dry-run LLM clients."""

    def optimize(self, target: TargetFunction, last_error: str | None = None) -> OptimizationResult:
        """Suggest an optimization (or no change) for ``target``."""
        ...


def build_user_prompt(target: TargetFunction, last_error: str | None = None) -> str:
    """Build a minimal, secret-free prompt containing only the target function."""
    parts = [
        f"File: {target.file_path}",
        f"Function: {target.qualname}",
        "",
        "Original function (do not include decorators in updated_code):",
        "```python",
        target.body_source.rstrip(),
        "```",
    ]
    if last_error:
        parts.extend(
            [
                "",
                (
                    "Your previous attempt failed validation with this error. "
                    "Fix it or return changed=false:"
                ),
                "```text",
                last_error.strip(),
                "```",
            ]
        )
    return "\n".join(parts)


def build_test_writer_prompt(
    target: TargetFunction,
    module_import: str,
    last_error: str | None = None,
    context: str | None = None,
) -> str:
    """Build a minimal, secret-free prompt for generating unit tests for one function."""
    parts = [
        f"Source file: {target.file_path}",
        f"Module import path: {module_import}",
        f"Target function: {target.qualname}",
        f"Is async: {target.is_async}",
    ]
    if context and context.strip():
        parts.extend(
            [
                "",
                "Module context (imports, class header, and referenced same-file defs):",
                "```python",
                context.strip(),
                "```",
            ]
        )
    parts.extend(
        [
            "",
            "Function source to test (cover normal, edge, and error cases; mock network/DB):",
            "```python",
            target.source.rstrip(),
            "```",
        ]
    )
    if target.is_async:
        parts.extend(
            [
                "",
                "Note: Target is async. Use built-in `asyncio.run(...)` inside sync `def test_*()` "
                "functions (do NOT use `@pytest.mark.asyncio`).",
            ]
        )
    if last_error:
        parts.extend(
            [
                "",
                "Your previous generated test file failed verification with this error. Fix it:",
                "```text",
                last_error.strip(),
                "```",
            ]
        )
    return "\n".join(parts)


def get_openai_env() -> tuple[str, str]:
    """Read ``OPENAI_API_KEY`` and ``OPENAI_MODEL`` from environment variables."""
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    model = os.environ.get("OPENAI_MODEL", "").strip()

    missing: list[str] = []
    if not api_key:
        missing.append("OPENAI_API_KEY")
    if not model:
        missing.append("OPENAI_MODEL")

    if missing:
        names = ", ".join(missing)
        raise LLMConfigError(
            f"Missing required environment variable(s): {names}. "
            "Set them in your shell or GitHub Secrets, or pass --dry-run."
        )
    return api_key, model


def get_openai_base_url() -> str | None:
    """Read optional ``OPENAI_BASE_URL`` for OpenAI-compatible APIs (e.g. Gemini)."""
    raw = os.environ.get("OPENAI_BASE_URL", "").strip()
    return raw or None


class OpenAIOptimizerClient:
    """OpenAI-compatible client using Structured Outputs (``OptimizationResult``)."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        client: Any | None = None,
    ) -> None:
        if api_key is None or model is None:
            env_key, env_model = get_openai_env()
            api_key = api_key if api_key is not None else env_key
            model = model if model is not None else env_model

        if not api_key.strip():
            raise LLMConfigError("OPENAI_API_KEY must not be empty")
        if not model.strip():
            raise LLMConfigError("OPENAI_MODEL must not be empty")

        resolved_base_url = base_url if base_url is not None else get_openai_base_url()
        self.model = model
        self.base_url = resolved_base_url
        if client is not None:
            self._client = client
        elif resolved_base_url:
            self._client = OpenAI(api_key=api_key, base_url=resolved_base_url)
        else:
            self._client = OpenAI(api_key=api_key)

    def _request_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_format: type[BaseModel] = OptimizationResult,
    ) -> Any:
        try:
            response = self._client.chat.completions.parse(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format=response_format,
                temperature=0.2,
            )
        except APIStatusError as exc:
            detail = exc.body if exc.body is not None else exc.response.text
            raise LLMResponseError(
                f"LLM API request failed (status {exc.status_code}, model={self.model}): {detail}"
            ) from exc

        message = response.choices[0].message
        if getattr(message, "refusal", None):
            raise LLMResponseError(f"LLM refused request: {message.refusal}")
        parsed = getattr(message, "parsed", None)
        if parsed is None:
            raise LLMResponseError("LLM returned no parsed structured output")
        if isinstance(parsed, response_format):
            return parsed
        return response_format.model_validate(parsed)

    def optimize(self, target: TargetFunction, last_error: str | None = None) -> OptimizationResult:
        """Call OpenAI Structured Outputs and return an ``OptimizationResult``."""
        user_prompt = build_user_prompt(target, last_error=last_error)
        return self._request_structured(SYSTEM_PROMPT, user_prompt, OptimizationResult)

    def comment(self, target: TargetFunction, last_error: str | None = None) -> OptimizationResult:
        """Ask the LLM to add docstrings/inline comments without changing code logic."""
        user_prompt = build_user_prompt(target, last_error=last_error)
        return self._request_structured(COMMENT_SYSTEM_PROMPT, user_prompt, OptimizationResult)

    def write_tests(
        self,
        target: TargetFunction,
        module_import: str,
        last_error: str | None = None,
        context: str | None = None,
    ) -> TestGenerationResult:
        """Ask the LLM to generate standalone offline pytest tests for ``target``."""
        user_prompt = build_test_writer_prompt(
            target, module_import, last_error=last_error, context=context
        )
        return self._request_structured(
            TEST_WRITER_SYSTEM_PROMPT, user_prompt, TestGenerationResult
        )


class FakeLLMClient:
    """Deterministic offline LLM client used by ``--dry-run`` and tests."""

    def __init__(self, result: OptimizationResult | None = None) -> None:
        self._fixed_result = result

    def optimize(self, target: TargetFunction, last_error: str | None = None) -> OptimizationResult:
        """Return a canned safe optimization without making any network call."""
        if self._fixed_result is not None:
            return self._fixed_result

        if target.name == "sum_even_squares" and "total = total + squared" in target.body_source:
            return OptimizationResult(
                updated_code=(
                    "def sum_even_squares(numbers: list[int]) -> int:\n"
                    '    """Return the sum of squares of all even integers in ``numbers``."""\n'
                    "    return sum(value * value for value in numbers if value % 2 == 0)\n"
                ),
                changed=True,
                reason=(
                    "[dry-run] Replaced manual accumulator loop with a generator expression "
                    "passed to sum() for clarity and conciseness."
                ),
            )

        return OptimizationResult(
            updated_code="",
            changed=False,
            reason=f"[dry-run] No change proposed for {target.qualname}.",
        )

    def comment(self, target: TargetFunction, last_error: str | None = None) -> OptimizationResult:
        """Return a canned no-op comment result during offline dry-runs."""
        if self._fixed_result is not None:
            return self._fixed_result
        return OptimizationResult(
            updated_code="",
            changed=False,
            reason=f"[dry-run] No comment fallback proposed for {target.qualname}.",
        )

    def write_tests(
        self,
        target: TargetFunction,
        module_import: str,
        last_error: str | None = None,
        context: str | None = None,
    ) -> TestGenerationResult:
        """Return a deterministic offline test skeleton for ``--dry-run``."""
        return TestGenerationResult(
            test_code=(
                "from __future__ import annotations\n\n"
                f"import {module_import} as target_mod\n\n\n"
                f"def test_{target.name}_is_callable() -> None:\n"
                f"    assert hasattr(target_mod, {target.name.split('.')[0]!r})\n"
            ),
            reason=f"[dry-run] Generated placeholder unit test for {target.qualname}.",
        )
