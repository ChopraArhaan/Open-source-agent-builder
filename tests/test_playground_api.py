"""Tests for playground CORS, metadata routes, and trace delivery."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.agent_builder.api.app import create_app


def test_cors_defaults_to_localhost_dev_and_allows_byok_header() -> None:
    """Default CORS allows localhost dev origins and X-LLM-API-Key while rejecting unknown origins."""
    app = create_app(configs={})
    client = TestClient(app)

    # Localhost Vite dev origin -> allowed with X-LLM-API-Key
    r_ok = client.options(
        "/health",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Content-Type, X-LLM-API-Key",
        },
    )
    assert r_ok.status_code == 200
    assert r_ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    allowed_headers = (r_ok.headers.get("access-control-allow-headers") or "").lower()
    assert "x-llm-api-key" in allowed_headers
    assert r_ok.headers.get("access-control-expose-headers") is None

    # Unknown origin -> rejected
    r_bad = client.options(
        "/health",
        headers={
            "Origin": "https://evil.example.com",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert r_bad.headers.get("access-control-allow-origin") is None


def test_cors_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """CORS_ORIGINS env var overrides default localhost origins."""
    monkeypatch.setenv("CORS_ORIGINS", "https://playground.example.com")
    app = create_app(configs={})
    client = TestClient(app)

    r_ok = client.options(
        "/health",
        headers={
            "Origin": "https://playground.example.com",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert r_ok.headers.get("access-control-allow-origin") == "https://playground.example.com"

    r_local = client.options(
        "/health",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert r_local.headers.get("access-control-allow-origin") is None


def test_metadata_routes_agents_tools_providers() -> None:
    """Metadata routes return non-secret agent params, tool JSON schemas, and providers."""
    from src.agent_builder.config.schema import AgentConfig, ExecutionConfig, LLMConfig
    from src.agent_builder.tools.builtins import register_builtin_tools
    from src.agent_builder.tools.registry import ToolRegistry

    registry = ToolRegistry()
    register_builtin_tools(registry)
    configs = {
        "math-agent": AgentConfig(
            name="math-agent",
            version="1.0.0",
            description="Math helper",
            llm=LLMConfig(provider="openai", model="gpt-4o-mini", temperature=0.3, max_tokens=1000),
            system_prompt="Secret prompt",
            tools=["calculator"],
            execution=ExecutionConfig(max_iterations=7, timeout_seconds=45.0, max_repeats=3),
        )
    }
    app = create_app(registry=registry, configs=configs)
    client = TestClient(app)

    agents = client.get("/agents").json()
    assert len(agents) == 1
    assert agents[0]["temperature"] == 0.3
    assert agents[0]["max_tokens"] == 1000
    assert agents[0]["execution"]["max_iterations"] == 7
    assert "api_key" not in str(agents[0]).lower()

    tools = client.get("/tools").json()
    assert any(t["name"] == "calculator" and "properties" in t["parameters"] for t in tools)

    providers = client.get("/providers").json()
    by_name = {p["name"]: p for p in providers}
    assert set(by_name.keys()) == {"openai", "anthropic", "gemini", "fake"}
    assert by_name["openai"]["requires_api_key"] is True
    assert by_name["anthropic"]["requires_api_key"] is True
    assert by_name["gemini"]["requires_api_key"] is True
    assert by_name["fake"]["requires_api_key"] is False
    assert all("models" not in p for p in providers)


def test_trace_delivery_run_and_stream_success_and_error() -> None:
    """include_trace returns Phase 6 trace only when requested, without system_prompt or keys."""
    import asyncio
    import json
    from typing import Any

    from src.agent_builder.config.schema import AgentConfig, LLMConfig
    from src.agent_builder.llm.fake import FakeLLMProvider
    from src.agent_builder.models import ToolCall
    from src.agent_builder.tools.builtins import register_builtin_tools
    from src.agent_builder.tools.registry import ToolRegistry

    registry = ToolRegistry()
    register_builtin_tools(registry)
    configs = {
        "math-agent": AgentConfig(
            name="math-agent",
            version="1.0.0",
            llm=LLMConfig(provider="fake", model="fake-model"),
            system_prompt="TOP_SECRET_SYSTEM_PROMPT",
            tools=["calculator"],
        )
    }
    fake_llm = FakeLLMProvider(
        responses=[
            "No trace answer",
            [ToolCall(id="c1", name="calculator", arguments={"expression": "3+4"})],
            "7",
            "Streamed ok",
            RuntimeError("Boom during stream"),
        ]
    )
    app = create_app(registry=registry, llm_override=fake_llm, configs=configs)
    client = TestClient(app)

    # 1. Default include_trace=False -> trace is None
    r_off = client.post("/agents/math-agent/run", json={"prompt": "Hi"})
    assert r_off.status_code == 200
    assert r_off.json()["trace"] is None

    # 2. include_trace=True on /run
    r_on = client.post(
        "/agents/math-agent/run",
        json={"prompt": "3+4?", "include_trace": True},
    )
    assert r_on.status_code == 200
    trace = r_on.json()["trace"]
    assert trace is not None
    assert trace["status"] == "final"
    assert trace["metrics"]["tool_call_count"] == 1
    assert "TOP_SECRET_SYSTEM_PROMPT" not in json.dumps(trace)

    # 3. include_trace=True on /stream (success) -> extra final event: trace
    with client.stream(
        "POST",
        "/agents/math-agent/stream",
        json={"prompt": "Stream", "include_trace": True},
    ) as resp:
        body = "".join(resp.iter_text())
    assert "event: final\n" in body
    assert "event: trace\n" in body
    assert '"status": "final"' in body

    # 4. include_trace=True on /stream (error) -> event: trace with llm_error
    with client.stream(
        "POST",
        "/agents/math-agent/stream",
        json={"prompt": "Fail", "include_trace": True},
    ) as resp_err:
        err_body = "".join(resp_err.iter_text())
    assert "event: error\n" in err_body
    assert "event: trace\n" in err_body
    assert '"status": "llm_error"' in err_body

    # 5. Cancelled stream mid-way -> tracer finalized as 'cancelled'
    async def _run_cancel() -> None:
        from src.agent_builder.llm.base import BaseLLMProvider
        from src.agent_builder.models import LLMMessage, LLMResponse, ToolSpec

        class _TwoStepSlow(BaseLLMProvider):
            def __init__(self) -> None:
                super().__init__(model="slow")
                self.turn = 0

            @property
            def provider_name(self) -> str:
                return "slow"

            async def complete(
                self,
                messages: list[LLMMessage],
                tools: list[ToolSpec] | None = None,
                **kwargs: Any,
            ) -> LLMResponse:
                self.turn += 1
                if self.turn == 1:
                    return LLMResponse(
                        content="Thinking",
                        tool_calls=[ToolCall(id="c1", name="calculator", arguments={"expression": "1+1"})],
                        finish_reason="tool_calls",
                    )
                await asyncio.sleep(0.05)
                return LLMResponse(content="Done", finish_reason="stop")

        app_cancel = create_app(registry=registry, llm_override=_TwoStepSlow(), configs=configs)
        body_bytes = json.dumps({"prompt": "Cancel", "include_trace": True}).encode("utf-8")
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/agents/math-agent/stream",
            "raw_path": b"/agents/math-agent/stream",
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body_bytes)).encode("ascii")),
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
            "app": app_cancel,
        }
        req_sent = False

        async def _receive() -> dict[str, Any]:
            nonlocal req_sent
            if not req_sent:
                req_sent = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            return {"type": "http.disconnect"}

        chunks = 0

        async def _send(message: dict[str, Any]) -> None:
            nonlocal chunks
            if message["type"] == "http.response.body":
                chunks += 1
                if chunks >= 1:
                    raise asyncio.CancelledError("Disconnect")

        try:
            await app_cancel(scope, _receive, _send)
        except asyncio.CancelledError:
            pass

        import gc
        gc.collect()
        await asyncio.sleep(0.01)
        assert app_cancel.state._last_tracer.status == "cancelled"

    asyncio.run(_run_cancel())
