"""Deterministic offline smoke server for the Open Source Agent Builder Playground.

Serves the FastAPI app on uvicorn with a scriptable fake LLM provider so the
web UI and Playwright end-to-end tests run with zero network calls and zero
real API keys.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import sys
from pathlib import Path
from typing import Any

# Ensure repo root is on sys.path when invoked as `python scripts/smoke_server.py`
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import uvicorn

from src.agent_builder.config.schema import AgentConfig, ExecutionConfig, LLMConfig
from src.agent_builder.llm.base import BaseLLMProvider
from src.agent_builder.memory import InMemorySessionStore
from src.agent_builder.models import LLMMessage, LLMResponse, ToolCall, ToolSpec
from src.agent_builder.tools.builtins import register_builtin_tools
from src.agent_builder.tools.registry import ToolRegistry

app_module: Any = importlib.import_module("src.agent_builder.api.app")


class SmokeFakeProvider(BaseLLMProvider):
    """Scriptable offline provider supporting happy-path, tool calls, failing tools, and slow streams."""

    def __init__(
        self,
        model: str = "smoke-fake-1",
        api_key: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(model=model, **kwargs)
        self._api_key = api_key

    @property
    def provider_name(self) -> str:
        return "fake"

    async def complete(
        self,
        messages: list[LLMMessage],
        tools: list[ToolSpec] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        if self._api_key == "invalid-key":
            raise RuntimeError("AuthenticationError [401]: invalid API key")

        has_tool_observation = any(m.role == "tool" for m in messages)
        last_user = next(
            (m.content or "" for m in reversed(messages) if m.role == "user"),
            "",
        )
        lower = last_user.lower()

        if "slow" in lower:
            if not has_tool_observation:
                await asyncio.sleep(0.05)
                return LLMResponse(
                    content="Starting slow calculation step.",
                    tool_calls=[
                        ToolCall(
                            id="call_slow_1",
                            name="calculator",
                            arguments={"expression": "2 + 2"},
                        )
                    ],
                    finish_reason="tool_calls",
                    usage={"prompt_tokens": 18, "completion_tokens": 9, "total_tokens": 27},
                )
            await asyncio.sleep(2.5)
            return LLMResponse(
                content="Slow stream finished: 2 + 2 = 4.",
                finish_reason="stop",
                usage={"prompt_tokens": 30, "completion_tokens": 12, "total_tokens": 42},
            )

        if "fail-tool" in lower:
            if not has_tool_observation:
                return LLMResponse(
                    content="Attempting division via calculator.",
                    tool_calls=[
                        ToolCall(
                            id="call_fail_1",
                            name="calculator",
                            arguments={"expression": "1 / 0"},
                        )
                    ],
                    finish_reason="tool_calls",
                    usage={"prompt_tokens": 16, "completion_tokens": 8, "total_tokens": 24},
                )
            obs_text = next(
                (m.content or "" for m in reversed(messages) if m.role == "tool"),
                "tool error",
            )
            return LLMResponse(
                content=f"The tool failed cleanly with: `{obs_text}`",
                finish_reason="stop",
                usage={"prompt_tokens": 28, "completion_tokens": 14, "total_tokens": 42},
            )

        if "tool" in lower or "calculate" in lower or "*" in lower:
            if not has_tool_observation:
                return LLMResponse(
                    content="Let me calculate that with the calculator tool.",
                    tool_calls=[
                        ToolCall(
                            id="call_calc_1",
                            name="calculator",
                            arguments={"expression": "12 * 8"},
                        )
                    ],
                    finish_reason="tool_calls",
                    usage={"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                )
            return LLMResponse(
                content="The result of `12 * 8` is **96**.",
                finish_reason="stop",
                usage={"prompt_tokens": 34, "completion_tokens": 12, "total_tokens": 46},
            )

        prior_turns = len([m for m in messages if m.role == "assistant"])
        return LLMResponse(
            content=f"Smoke reply (prior assistant turns: {prior_turns}): {last_user}",
            finish_reason="stop",
            usage={"prompt_tokens": 14, "completion_tokens": 11, "total_tokens": 25},
        )


def build_smoke_app() -> Any:
    """Create a FastAPI app preconfigured for offline playground smoke & E2E testing."""
    registry = ToolRegistry()
    register_builtin_tools(registry)

    configs = {
        "math-tutor": AgentConfig(
            name="math-tutor",
            version="1.0.0",
            description="Interactive math tutor with safe AST calculator.",
            llm=LLMConfig(provider="fake", model="smoke-fake-1", temperature=0.2, max_tokens=1024),
            system_prompt="You are a patient math tutor. Use calculator for arithmetic.",
            tools=["calculator"],
            execution=ExecutionConfig(max_iterations=8, timeout_seconds=60.0, max_repeats=3),
        ),
        "researcher": AgentConfig(
            name="researcher",
            version="1.0.0",
            description="Research assistant with search and time tools.",
            llm=LLMConfig(provider="fake", model="smoke-fake-1", temperature=0.4, max_tokens=2048),
            system_prompt="You are a careful research assistant.",
            tools=["mock_search", "current_time", "calculator"],
            execution=ExecutionConfig(max_iterations=10, timeout_seconds=60.0, max_repeats=3),
        ),
    }

    # Route BYO-key / provider override calls in smoke mode to SmokeFakeProvider
    def _smoke_factory(provider: str, model: str, **kwargs: Any) -> BaseLLMProvider:
        return SmokeFakeProvider(model=model, **kwargs)

    app_module.create_llm_provider = _smoke_factory
    import src.agent_builder.config.loader as loader_module
    loader_module.create_llm_provider = _smoke_factory  # type: ignore[assignment]

    return app_module.create_app(
        registry=registry,
        llm_override=SmokeFakeProvider(),
        configs=configs,
        session_store=InMemorySessionStore(),
        cors_origins=[
            "http://localhost:5173",
            "http://localhost:4173",
            "http://127.0.0.1:5173",
            "http://127.0.0.1:4173",
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the offline Playground smoke server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    app = build_smoke_app()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
