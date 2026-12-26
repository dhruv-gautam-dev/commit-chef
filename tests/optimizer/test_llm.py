"""Unit tests for ``optimizer.llm``.

Purpose:
    Verifies environment-variable validation, minimal secret-free prompt
    construction, OpenAI Structured Outputs parsing (with a mocked client),
    refusal handling, and deterministic ``FakeLLMClient`` dry-run responses.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from optimizer.llm import (
    FakeLLMClient,
    LLMConfigError,
    LLMResponseError,
    OpenAIOptimizerClient,
    OptimizationResult,
    build_user_prompt,
    get_openai_base_url,
    get_openai_env,
)
from optimizer.scanner import TargetFunction


def _sample_target(name: str = "sum_even_squares", body: str | None = None) -> TargetFunction:
    src = body or (
        "def sum_even_squares(numbers: list[int]) -> int:\n"
        "    total = 0\n"
        "    for value in numbers:\n"
        "        if value % 2 == 0:\n"
        "            squared = value * value\n"
        "            total = total + squared\n"
        "    return total\n"
    )
    return TargetFunction(
        file_path="src/sample_app/metrics.py",
        name=name,
        qualname=name,
        start_line=1,
        decorator_start_line=1,
        end_line=7,
        indent="",
        source=src,
        body_source=src,
        code_hash="deadbeef12345678",
        is_async=False,
        signature_dump="sync:sum_even_squares:...",
        test_files=("tests/test_metrics.py",),
    )


def test_get_openai_env_raises_when_missing(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    with pytest.raises(LLMConfigError, match="OPENAI_API_KEY, OPENAI_MODEL"):
        get_openai_env()


def test_build_user_prompt_includes_only_target_and_last_error() -> None:
    target = _sample_target()
    prompt = build_user_prompt(target, last_error="AssertionError: expected 20")
    assert "src/sample_app/metrics.py" in prompt
    assert "def sum_even_squares" in prompt
    assert "AssertionError: expected 20" in prompt
    assert ".env" not in prompt


def test_openai_client_parses_structured_output() -> None:
    expected = OptimizationResult(
        updated_code=(
            "def sum_even_squares(numbers: list[int]) -> int:\n"
            "    return sum(v * v for v in numbers if v % 2 == 0)\n"
        ),
        changed=True,
        reason="Simplify accumulator loop.",
    )
    mock_client = MagicMock()
    mock_client.chat.completions.parse.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(parsed=expected, refusal=None))]
    )

    client = OpenAIOptimizerClient(api_key="sk-test", model="gpt-4o-mini", client=mock_client)
    result = client.optimize(_sample_target())

    assert result == expected
    call_kwargs = mock_client.chat.completions.parse.call_args.kwargs
    assert call_kwargs["model"] == "gpt-4o-mini"
    assert call_kwargs["response_format"] is OptimizationResult


def test_openai_client_raises_on_refusal() -> None:
    mock_client = MagicMock()
    mock_client.chat.completions.parse.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(parsed=None, refusal="Policy refusal"))]
    )

    client = OpenAIOptimizerClient(api_key="sk-test", model="gpt-4o-mini", client=mock_client)
    with pytest.raises(LLMResponseError, match="refused"):
        client.optimize(_sample_target())


def test_get_openai_base_url_optional(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    assert get_openai_base_url() is None

    monkeypatch.setenv(
        "OPENAI_BASE_URL",
        "  https://generativelanguage.googleapis.com/v1beta/openai/  ",
    )
    assert get_openai_base_url() == "https://generativelanguage.googleapis.com/v1beta/openai/"


def test_openai_client_passes_base_url_when_set(monkeypatch) -> None:
    gemini_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
    monkeypatch.setenv("OPENAI_API_KEY", "gem-test")
    monkeypatch.setenv("OPENAI_MODEL", "gemini-2.5-flash")
    monkeypatch.setenv("OPENAI_BASE_URL", gemini_url)

    with patch("optimizer.llm.OpenAI") as mock_openai:
        client = OpenAIOptimizerClient()

    assert client.base_url == gemini_url
    mock_openai.assert_called_once_with(api_key="gem-test", base_url=gemini_url)


def test_openai_client_omits_base_url_when_unset(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4o-mini")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    with patch("optimizer.llm.OpenAI") as mock_openai:
        client = OpenAIOptimizerClient()

    assert client.base_url is None
    mock_openai.assert_called_once_with(api_key="sk-test")


def test_fake_llm_client_dry_run_behavior() -> None:
    fake = FakeLLMClient()
    res = fake.optimize(_sample_target())
    assert res.changed is True
    assert "sum(value * value" in res.updated_code

    other_res = fake.optimize(_sample_target(name="other_fn", body="def other_fn():\n    pass\n"))
    assert other_res.changed is False
    assert other_res.updated_code == ""


def test_build_test_writer_prompt_includes_context_and_async_guidance() -> None:
    from optimizer.llm import TEST_WRITER_SYSTEM_PROMPT, build_test_writer_prompt

    async_target = TargetFunction(
        file_path="app/auth.py",
        name="login",
        qualname="login",
        start_line=1,
        decorator_start_line=1,
        end_line=3,
        indent="",
        source="async def login(x: int) -> int:\n    return x\n",
        body_source="async def login(x: int) -> int:\n    return x\n",
        code_hash="abcd1234",
        is_async=True,
        signature_dump="async:login:...",
        test_files=(),
        body_lines=(2,),
    )
    prompt = build_test_writer_prompt(
        async_target,
        module_import="app.auth",
        context="# Top-level imports\nimport httpx\n",
    )
    assert "Module context" in prompt
    assert "import httpx" in prompt
    assert "asyncio.run" in prompt
    assert "asyncio.run" in TEST_WRITER_SYSTEM_PROMPT
