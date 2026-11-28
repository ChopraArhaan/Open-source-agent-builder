import { describe, expect, it, vi, beforeEach } from "vitest";
import { ApiError } from "./errors";
import type { ConversationTurn } from "./types";

const mockFetchEventSource = vi.fn<(...args: unknown[]) => Promise<void>>();

vi.mock("@microsoft/fetch-event-source", () => ({
  fetchEventSource: (...args: unknown[]) => mockFetchEventSource(...args),
}));

import { reduceStreamEvent, streamAgentRun } from "./sse";

function emptyTurn(): ConversationTurn {
  return {
    id: "turn-1",
    prompt: "Compute 12 * 8",
    blocks: [],
    finalAnswer: null,
    errorText: null,
    status: "streaming",
  };
}

describe("reduceStreamEvent", () => {
  it("reduces thought, tool_call, observation, final, and trace events", () => {
    let state = emptyTurn();

    state = reduceStreamEvent(
      state,
      "thought",
      JSON.stringify({ type: "thought", step: 1, content: "Need calculator" }),
    ).turn;
    expect(state.blocks).toHaveLength(1);
    expect(state.blocks[0].kind).toBe("thought");

    state = reduceStreamEvent(
      state,
      "tool_call",
      JSON.stringify({
        type: "tool_call",
        step: 1,
        tool_call: { id: "tc-1", name: "calculator", arguments: { expression: "12 * 8" } },
      }),
    ).turn;
    expect(state.blocks[1].toolCall?.name).toBe("calculator");

    state = reduceStreamEvent(
      state,
      "observation",
      JSON.stringify({
        type: "observation",
        step: 1,
        tool_result: { tool_call_id: "tc-1", name: "calculator", output: "96", is_error: false },
      }),
    ).turn;
    expect(state.blocks[2].toolResult?.output).toBe("96");

    state = reduceStreamEvent(
      state,
      "final",
      JSON.stringify({ type: "final", step: 2, content: "The answer is 96." }),
    ).turn;
    expect(state.status).toBe("done");
    expect(state.finalAnswer).toBe("The answer is 96.");

    const traceOut = reduceStreamEvent(
      state,
      "trace",
      JSON.stringify({
        run_id: "run-1",
        agent_name: "demo",
        steps: [],
        total_duration_ms: 42,
        total_tokens: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 },
        status: "completed",
      }),
    );
    expect(traceOut.trace?.run_id).toBe("run-1");
  });

  it("handles error event and ignores blank or malformed data", () => {
    const blank = reduceStreamEvent(emptyTurn(), "thought", "   ");
    expect(blank.turn.blocks).toHaveLength(0);

    const invalid = reduceStreamEvent(emptyTurn(), "thought", "{not-json");
    expect(invalid.turn.blocks).toHaveLength(0);

    const errored = reduceStreamEvent(
      emptyTurn(),
      "error",
      JSON.stringify({ type: "error", step: 1, content: "Tool crashed" }),
    );
    expect(errored.turn.status).toBe("error");
    expect(errored.turn.errorText).toBe("Tool crashed");
  });
});

describe("streamAgentRun", () => {
  beforeEach(() => {
    mockFetchEventSource.mockReset();
  });

  it("sends X-API-Key and X-LLM-API-Key in headers and never in URL", async () => {
    mockFetchEventSource.mockImplementation(async (_url, rawOpts) => {
      const opts = rawOpts as {
        onopen: (res: Response) => Promise<void>;
        onmessage: (m: { event: string; data: string }) => void;
      };
      await opts.onopen({ ok: true, status: 200 } as Response);
      opts.onmessage({ event: "final", data: '{"type":"final","step":1,"content":"hi"}' });
    });

    const events: string[] = [];
    const ac = new AbortController();
    await streamAgentRun({
      baseUrl: "http://localhost:8011/",
      agentName: "assistant",
      body: { message: "hi", include_trace: true },
      serverApiKey: "srv-secret",
      llmApiKey: "llm-secret",
      signal: ac.signal,
      onEvent: (name) => events.push(name),
    });

    expect(mockFetchEventSource).toHaveBeenCalledTimes(1);
    const [calledUrl, calledOpts] = mockFetchEventSource.mock.calls[0] as [
      string,
      { headers: Record<string, string> },
    ];
    expect(calledUrl).toBe("http://localhost:8011/agents/assistant/stream");
    expect(calledUrl).not.toContain("srv-secret");
    expect(calledUrl).not.toContain("llm-secret");
    expect(calledOpts.headers["X-API-Key"]).toBe("srv-secret");
    expect(calledOpts.headers["X-LLM-API-Key"]).toBe("llm-secret");
    expect(events).toEqual(["final"]);
  });

  it("maps non-ok response into ApiError and swallows abort", async () => {
    mockFetchEventSource.mockImplementation(async (_url, rawOpts) => {
      const opts = rawOpts as {
        onopen: (res: Response) => Promise<void>;
        onerror: (err: unknown) => void;
      };
      try {
        await opts.onopen({
          ok: false,
          status: 401,
          json: () => Promise.resolve({ detail: "Bad LLM key" }),
        } as unknown as Response);
      } catch (err) {
        opts.onerror(err);
      }
    });

    const ac = new AbortController();
    await expect(
      streamAgentRun({
        baseUrl: "http://localhost:8011",
        agentName: "assistant",
        body: { message: "hi" },
        signal: ac.signal,
        onEvent: () => {},
      }),
    ).rejects.toBeInstanceOf(ApiError);

    mockFetchEventSource.mockImplementation(() =>
      Promise.reject(new DOMException("Aborted", "AbortError")),
    );
    await expect(
      streamAgentRun({
        baseUrl: "http://localhost:8011",
        agentName: "assistant",
        body: { message: "hi" },
        signal: ac.signal,
        onEvent: () => {},
      }),
    ).resolves.toBeUndefined();
  });
});
