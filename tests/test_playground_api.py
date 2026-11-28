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
