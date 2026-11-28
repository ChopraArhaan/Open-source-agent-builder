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
