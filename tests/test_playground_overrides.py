"""Tests for per-request overrides, validation, caps, tool subset rules, and isolation."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from src.agent_builder.api.app import create_app
from src.agent_builder.config.schema import AgentConfig, ExecutionConfig, LLMConfig
from src.agent_builder.llm.base import BaseLLMProvider
from src.agent_builder.llm.fake import FakeLLMProvider
from src.agent_builder.models import LLMMessage, LLMResponse, ToolSpec
from src.agent_builder.tools.builtins import register_builtin_tools
from src.agent_builder.tools.registry import ToolRegistry


def _make_app(
    *,
    llm_override: BaseLLMProvider | None = None,
) -> tuple[Any, dict[str, AgentConfig], ToolRegistry]:
    registry = ToolRegistry()
    register_builtin_tools(registry)

    configs = {
        "math-agent": AgentConfig(
            name="math-agent",
            version="1.0.0",
            description="Math tutor",
            llm=LLMConfig(provider="fake", model="fake-base", temperature=0.2, max_tokens=512),
            system_prompt="Base system prompt.",
            tools=["calculator"],
            execution=ExecutionConfig(max_iterations=5, timeout_seconds=30.0, max_repeats=3),
        )
    }
    app = create_app(registry=registry, llm_override=llm_override, configs=configs)
    return app, configs, registry


def test_overrides_all_fields_applied_and_no_mutation() -> None:
    """Each override field reaches the constructed engine/provider without mutating config/registry."""
    app, configs, registry = _make_app(llm_override=None)
    client = TestClient(app)

    captured: dict[str, Any] = {}

    class _RecordingFakeProvider(FakeLLMProvider):
        async def complete(
            self,
            messages: list[LLMMessage],
            tools: list[ToolSpec] | None = None,
            **kwargs: Any,
        ) -> LLMResponse:
            captured["messages"] = messages
            captured["tools"] = [t.name for t in (tools or [])]
            return LLMResponse(content="overridden answer", finish_reason="stop")

    with patch("src.agent_builder.config.loader.create_llm_provider") as mock_factory:
        def _fake_factory(provider: str, model: str, **kwargs: Any) -> BaseLLMProvider:
            captured["provider"] = provider
            captured["model"] = model
            captured["llm_kwargs"] = kwargs
            return _RecordingFakeProvider(model=model, **kwargs)

        mock_factory.side_effect = _fake_factory

        resp = client.post(
            "/agents/math-agent/run",
            json={
                "prompt": "Hello",
                "overrides": {
                    "provider": "fake",
                    "model": "fake-custom",
                    "temperature": 0.9,
                    "max_tokens": 1024,
                    "max_iterations": 8,
                    "timeout_seconds": 45.0,
                    "max_repeats": 4,
                    "system_prompt": "Custom system prompt.",
                    "tools": [],
                },
            },
        )

    assert resp.status_code == 200
    assert resp.json()["final_answer"] == "overridden answer"
    assert captured["provider"] == "fake"
    assert captured["model"] == "fake-custom"
    assert captured["llm_kwargs"]["temperature"] == 0.9
    assert captured["llm_kwargs"]["max_tokens"] == 1024
    assert captured["messages"][0].role == "system"
    assert captured["messages"][0].content == "Custom system prompt."
    assert captured["tools"] == []

    # Stored config and registry must remain completely untouched
    stored = configs["math-agent"]
    assert stored.llm.model == "fake-base"
    assert stored.llm.temperature == 0.2
    assert stored.llm.max_tokens == 512
    assert stored.system_prompt == "Base system prompt."
    assert stored.tools == ["calculator"]
    assert stored.execution.max_iterations == 5
    assert registry.has("mock_search")


def test_overrides_validation_422_and_extra_forbid() -> None:
    """Invalid bounds, unknown fields, and duplicate tools return HTTP 422."""
    app, _, _ = _make_app(llm_override=FakeLLMProvider(responses=["ok"]))
    client = TestClient(app)

    bad_payloads = [
        {"temperature": 2.5},
        {"temperature": -0.1},
        {"max_tokens": 0},
        {"max_iterations": 0},
        {"timeout_seconds": 0},
        {"max_repeats": 1},
        {"system_prompt": ""},
        {"tools": ["calculator", "calculator"]},
        {"unknown_field": 123},
    ]
    for ov in bad_payloads:
        r = client.post("/agents/math-agent/run", json={"prompt": "Hi", "overrides": ov})
        assert r.status_code == 422, f"Expected 422 for {ov}, got {r.status_code}"


def test_overrides_server_caps_enforced(monkeypatch: pytest.MonkeyPatch) -> None:
    """Server-side hard caps from env vars reject exceeding overrides with 422."""
    monkeypatch.setenv("AGENT_BUILDER_MAX_ITERATIONS_CAP", "10")
    monkeypatch.setenv("AGENT_BUILDER_MAX_TIMEOUT_CAP", "60")
    monkeypatch.setenv("AGENT_BUILDER_MAX_TOKENS_CAP", "2048")
    monkeypatch.setenv("AGENT_BUILDER_MAX_SYSTEM_PROMPT_CHARS", "20")

    app, _, _ = _make_app(llm_override=FakeLLMProvider(responses=["ok"]))
    client = TestClient(app)

    assert client.post(
        "/agents/math-agent/run",
        json={"prompt": "Hi", "overrides": {"max_iterations": 11}},
    ).status_code == 422
    assert client.post(
        "/agents/math-agent/run",
        json={"prompt": "Hi", "overrides": {"timeout_seconds": 61.0}},
    ).status_code == 422
    assert client.post(
        "/agents/math-agent/run",
        json={"prompt": "Hi", "overrides": {"max_tokens": 2049}},
    ).status_code == 422
    assert client.post(
        "/agents/math-agent/run",
        json={"prompt": "Hi", "overrides": {"system_prompt": "x" * 21}},
    ).status_code == 422


def test_overrides_tool_subset_and_allow_any_tool_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tools must be a subset of configured tools unless AGENT_BUILDER_ALLOW_ANY_TOOL is enabled."""
    app_strict, _, _ = _make_app(llm_override=FakeLLMProvider(responses=["ok", "ok"]))
    client_strict = TestClient(app_strict)

    # Unknown registry tool -> 422 listing available tools
    r_unknown = client_strict.post(
        "/agents/math-agent/run",
        json={"prompt": "Hi", "overrides": {"tools": ["does_not_exist"]}},
    )
    assert r_unknown.status_code == 422
    assert "Available tools" in r_unknown.json()["detail"]

    # Registry tool not in agent's configured tools -> 422
    r_disallowed = client_strict.post(
        "/agents/math-agent/run",
        json={"prompt": "Hi", "overrides": {"tools": ["mock_search"]}},
    )
    assert r_disallowed.status_code == 422

    # Subset of configured tools -> 200
    assert client_strict.post(
        "/agents/math-agent/run",
        json={"prompt": "Hi", "overrides": {"tools": ["calculator"]}},
    ).status_code == 200

    # With AGENT_BUILDER_ALLOW_ANY_TOOL=true -> any registry tool allowed
    monkeypatch.setenv("AGENT_BUILDER_ALLOW_ANY_TOOL", "true")
    app_wide, _, _ = _make_app(llm_override=FakeLLMProvider(responses=["ok"]))
    client_wide = TestClient(app_wide)
    assert client_wide.post(
        "/agents/math-agent/run",
        json={"prompt": "Hi", "overrides": {"tools": ["mock_search"]}},
    ).status_code == 200


def test_overrides_concurrent_requests_isolated() -> None:
    """Concurrent requests with different overrides do not bleed into each other."""
    class _EchoSystemProvider(BaseLLMProvider):
        def __init__(self) -> None:
            super().__init__(model="echo")

        @property
        def provider_name(self) -> str:
            return "echo"

        async def complete(
            self,
            messages: list[LLMMessage],
            tools: list[ToolSpec] | None = None,
            **kwargs: Any,
        ) -> LLMResponse:
            await asyncio.sleep(0.02)
            sys_msg = next((m.content for m in messages if m.role == "system"), "")
            tool_names = ",".join(t.name for t in (tools or []))
            return LLMResponse(content=f"{sys_msg}|{tool_names}", finish_reason="stop")

    async def _run() -> None:
        app, _, _ = _make_app(llm_override=_EchoSystemProvider())
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as ac:
            r1, r2 = await asyncio.gather(
                ac.post(
                    "/agents/math-agent/run",
                    json={
                        "prompt": "Hi",
                        "overrides": {"system_prompt": "SYS_A", "tools": ["calculator"]},
                    },
                ),
                ac.post(
                    "/agents/math-agent/run",
                    json={
                        "prompt": "Hi",
                        "overrides": {"system_prompt": "SYS_B", "tools": []},
                    },
                ),
            )

        assert r1.status_code == 200 and r1.json()["final_answer"] == "SYS_A|calculator"
        assert r2.status_code == 200 and r2.json()["final_answer"] == "SYS_B|"

    asyncio.run(_run())
