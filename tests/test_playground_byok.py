"""Tests for Bring-Your-Own API Key (X-LLM-API-Key) handling and secret safety."""

from __future__ import annotations

import asyncio
import importlib
import logging
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from src.agent_builder.api.app import create_app
from src.agent_builder.config.schema import AgentConfig, LLMConfig
from src.agent_builder.llm.base import BaseLLMProvider
from src.agent_builder.llm.fake import FakeLLMProvider
from src.agent_builder.llm.openai import OpenAIProvider
from src.agent_builder.memory import InMemorySessionStore
from src.agent_builder.models import LLMMessage, LLMResponse, ToolSpec
from src.agent_builder.observability.logger import mask_sensitive_data

_APP_MODULE = importlib.import_module("src.agent_builder.api.app")


def _make_app(
    *,
    provider: str = "fake",
    model: str = "fake-model",
    store: InMemorySessionStore | None = None,
) -> Any:
    configs = {
        "test-agent": AgentConfig(
            name="test-agent",
            version="1.0.0",
            llm=LLMConfig(provider=provider, model=model),
            system_prompt="Be concise.",
            tools=[],
        )
    }
    return create_app(configs=configs, session_store=store or InMemorySessionStore())


def test_byok_reaches_provider_factory_and_never_leaks(caplog: pytest.LogCaptureFixture) -> None:
    """X-LLM-API-Key reaches create_llm_provider for that request only and is absent from logs/responses/sessions/repr."""
    secret_key = "sk-byok-super-secret-987654"
    store = InMemorySessionStore()
    app = _make_app(store=store)
    client = TestClient(app)

    sid = client.post("/sessions", json={"agent": "test-agent"}).json()["session_id"]

    recorded_keys: list[str | None] = []
    created_providers: list[BaseLLMProvider] = []

    with (
        caplog.at_level(logging.DEBUG),
        patch.object(_APP_MODULE, "create_llm_provider") as mock_factory,
    ):
        def _fake_factory(provider: str, model: str, **kwargs: Any) -> BaseLLMProvider:
            recorded_keys.append(kwargs.get("api_key"))
            p = FakeLLMProvider(responses=["Hello securely."], model=model)
            created_providers.append(p)
            return p

        mock_factory.side_effect = _fake_factory

        resp = client.post(
            "/agents/test-agent/run",
            headers={"X-LLM-API-Key": secret_key},
            json={"prompt": "Say hello", "session_id": sid},
        )

    assert resp.status_code == 200
    assert recorded_keys == [secret_key]
    assert secret_key not in resp.text
    assert secret_key not in caplog.text
    assert all(secret_key not in repr(p) for p in created_providers)

    sess = client.get(f"/sessions/{sid}").json()
    assert secret_key not in str(sess)

    # Second request without header uses environment (no api_key kwarg)
    with patch("src.agent_builder.config.loader.create_llm_provider") as mock_loader_factory:
        mock_loader_factory.side_effect = lambda provider, model, **kw: FakeLLMProvider(
            responses=["Env key used."], model=model
        )
        r2 = client.post("/agents/test-agent/run", json={"prompt": "Again"})
        assert r2.status_code == 200
        assert "api_key" not in mock_loader_factory.call_args.kwargs


def test_byok_redaction_and_openai_repr() -> None:
    """Phase 6 mask_sensitive_data redacts X-LLM-API-Key and OpenAIProvider.__repr__ hides api_key."""
    masked = mask_sensitive_data({"X-LLM-API-Key": "sk-secret-abc", "other": "visible"})
    assert masked == {"X-LLM-API-Key": "[REDACTED]", "other": "visible"}

    p = OpenAIProvider(api_key="sk-secret-abc")
    assert "sk-secret-abc" not in repr(p)


def test_byok_missing_key_and_provider_auth_error_mapped_cleanly() -> None:
    """Missing key or provider 401 maps to clean 401 without raw SDK exception or secret."""
    secret_key = "sk-wrong-key-xyz"
    app = _make_app(provider="anthropic", model="claude-3-5-haiku-20241022")
    client = TestClient(app)

    # 1. Missing key (no header, no env) -> 401 without key material
    with patch.dict("os.environ", {}, clear=False):
        import os
        os.environ.pop("ANTHROPIC_API_KEY", None)
        r_missing = client.post("/agents/test-agent/run", json={"prompt": "Hi"})
        assert r_missing.status_code == 401
        assert "API key" in r_missing.json()["detail"]

    # 2. Provider auth failure (401) -> clean 401, no secret leaked
    class _FailingAuthProvider(BaseLLMProvider):
        @property
        def provider_name(self) -> str:
            return "anthropic"

        async def complete(
            self,
            messages: list[LLMMessage],
            tools: list[ToolSpec] | None = None,
            **kwargs: Any,
        ) -> LLMResponse:
            raise RuntimeError(f"AuthenticationError [401]: bad key {secret_key}")

    with patch.object(_APP_MODULE, "create_llm_provider") as mock_factory:
        mock_factory.return_value = _FailingAuthProvider(model="claude-3-5-haiku-20241022")
        r_auth = client.post(
            "/agents/test-agent/run",
            headers={"X-LLM-API-Key": secret_key},
            json={"prompt": "Hi"},
        )
    assert r_auth.status_code == 401
    assert secret_key not in r_auth.text
    assert r_auth.json()["detail"] == "LLM provider authentication failed"


def test_byok_concurrent_requests_isolated() -> None:
    """Two concurrent requests with different BYO keys keep their keys isolated."""
    class _KeyEchoProvider(BaseLLMProvider):
        def __init__(self, key_tag: str) -> None:
            super().__init__(model="fake-model")
            self._tag = key_tag

        @property
        def provider_name(self) -> str:
            return "fake"

        async def complete(
            self,
            messages: list[LLMMessage],
            tools: list[ToolSpec] | None = None,
            **kwargs: Any,
        ) -> LLMResponse:
            await asyncio.sleep(0.02)
            return LLMResponse(content=f"used:{self._tag}", finish_reason="stop")

    async def _run() -> None:
        app = _make_app()
        key_map = {"sk-a": "KEY_A", "sk-b": "KEY_B"}
        with patch.object(_APP_MODULE, "create_llm_provider") as mock_factory:
            mock_factory.side_effect = lambda provider, model, **kw: _KeyEchoProvider(
                key_map[kw["api_key"]]
            )
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
            ) as ac:
                r1, r2 = await asyncio.gather(
                    ac.post(
                        "/agents/test-agent/run",
                        headers={"X-LLM-API-Key": "sk-a"},
                        json={"prompt": "Hi"},
                    ),
                    ac.post(
                        "/agents/test-agent/run",
                        headers={"X-LLM-API-Key": "sk-b"},
                        json={"prompt": "Hi"},
                    ),
                )
        assert r1.status_code == 200 and r1.json()["final_answer"] == "used:KEY_A"
        assert r2.status_code == 200 and r2.json()["final_answer"] == "used:KEY_B"

    asyncio.run(_run())


def test_byok_https_refusal_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    """When AGENT_BUILDER_REQUIRE_HTTPS_FOR_BYOK=true, non-HTTPS non-localhost requests with key are refused."""
    monkeypatch.setenv("AGENT_BUILDER_REQUIRE_HTTPS_FOR_BYOK", "true")
    app = _make_app()

    async def _run() -> None:
        with patch.object(_APP_MODULE, "create_llm_provider") as mock_factory:
            mock_factory.side_effect = lambda provider, model, **kw: FakeLLMProvider(
                responses=["ok"], model=model
            )
            # Non-localhost HTTP -> refused (400)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://api.example.com",
            ) as ac:
                r_http = await ac.post(
                    "/agents/test-agent/run",
                    headers={"X-LLM-API-Key": "sk-test"},
                    json={"prompt": "Hi"},
                )
                assert r_http.status_code == 400

            # Localhost HTTP -> allowed (200)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://localhost:8000",
            ) as ac_local:
                r_local = await ac_local.post(
                    "/agents/test-agent/run",
                    headers={"X-LLM-API-Key": "sk-test"},
                    json={"prompt": "Hi"},
                )
                assert r_local.status_code == 200

            # HTTPS remote -> allowed (200)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="https://api.example.com",
            ) as ac_https:
                r_https = await ac_https.post(
                    "/agents/test-agent/run",
                    headers={"X-LLM-API-Key": "sk-test"},
                    json={"prompt": "Hi"},
                )
                assert r_https.status_code == 200

    asyncio.run(_run())


def test_byok_not_in_openapi_examples() -> None:
    """Ensure no real or example secret appears in OpenAPI schema for X-LLM-API-Key."""
    app = _make_app()
    schema = app.openapi()
    schema_str = str(schema)
    assert "sk-" not in schema_str
