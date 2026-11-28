import { beforeEach, describe, expect, it } from "vitest";
import type { AgentConfig, SessionResponse } from "../lib/types";
import { draftFromAgentConfig, usePlaygroundStore } from "./playground";

const sampleAgent: AgentConfig = {
  name: "demo-agent",
  version: "1.0.0",
  description: "Demo",
  llm: {
    provider: "openai",
    model: "gpt-4o-mini",
    temperature: 0.3,
    max_tokens: 512,
  },
  system_prompt: "Be helpful.",
  tools: ["calculator"],
  execution: {
    max_iterations: 8,
    timeout_seconds: 45,
    max_repeats: 2,
  },
};

describe("usePlaygroundStore", () => {
  beforeEach(() => {
    usePlaygroundStore.setState({
      selectedAgentName: null,
      draft: null,
      activeSessionId: null,
      turns: [],
      activeTrace: null,
      isStreaming: false,
      bannerError: null,
      fieldErrors: {},
      mobileTab: "conversation",
      settingsOpen: false,
      commandPaletteOpen: false,
      toolBrowserOpen: false,
    });
  });

  it("selects an agent, clones its draft, updates, and resets", () => {
    usePlaygroundStore.getState().selectAgent(sampleAgent);
    const state = usePlaygroundStore.getState();
    expect(state.selectedAgentName).toBe("demo-agent");
    expect(state.draft).toEqual(draftFromAgentConfig(sampleAgent));

    state.updateDraft({ temperature: 0.9, tools: ["calculator", "echo"] });
    expect(usePlaygroundStore.getState().draft?.temperature).toBe(0.9);
    expect(usePlaygroundStore.getState().draft?.tools).toEqual(["calculator", "echo"]);

    usePlaygroundStore.getState().resetDraftToAgent(sampleAgent);
    expect(usePlaygroundStore.getState().draft?.temperature).toBe(0.3);
    expect(usePlaygroundStore.getState().draft?.tools).toEqual(["calculator"]);
  });

  it("hydrates turns from SessionResponse and clears conversation", () => {
    const session: SessionResponse = {
      session_id: "sess-42",
      agent_name: "demo-agent",
      created_at: "2026-11-28T00:00:00Z",
      updated_at: "2026-11-28T00:01:00Z",
      metadata: {},
      messages: [
        { seq: 1, role: "user", content: "Hi", created_at: "2026-11-28T00:00:00Z" },
        { seq: 2, role: "assistant", content: "Hello!", created_at: "2026-11-28T00:00:05Z" },
      ],
    };

    usePlaygroundStore.getState().setActiveSession(session);
    expect(usePlaygroundStore.getState().activeSessionId).toBe("sess-42");
    expect(usePlaygroundStore.getState().turns).toHaveLength(1);
    expect(usePlaygroundStore.getState().turns[0].prompt).toBe("Hi");
    expect(usePlaygroundStore.getState().turns[0].finalAnswer).toBe("Hello!");

    usePlaygroundStore.getState().clearConversation();
    expect(usePlaygroundStore.getState().activeSessionId).toBeNull();
    expect(usePlaygroundStore.getState().turns).toHaveLength(0);
  });

  it("tracks streaming turn lifecycle, cancellation, and errors", () => {
    usePlaygroundStore.getState().startTurn("t-1", "What is 2+2?");
    expect(usePlaygroundStore.getState().isStreaming).toBe(true);

    usePlaygroundStore.getState().applyStreamEvent(
      "t-1",
      "thought",
      JSON.stringify({ type: "thought", step: 1, content: "Calculating" }),
    );
    expect(usePlaygroundStore.getState().turns[0].blocks).toHaveLength(1);

    usePlaygroundStore.getState().markTurnCancelled("t-1");
    expect(usePlaygroundStore.getState().isStreaming).toBe(false);
    expect(usePlaygroundStore.getState().turns[0].status).toBe("cancelled");

    usePlaygroundStore.getState().startTurn("t-2", "Bad request");
    usePlaygroundStore.getState().markTurnError("t-2", "Invalid cap", { max_iterations: "Too high" });
    expect(usePlaygroundStore.getState().bannerError).toBe("Invalid cap");
    expect(usePlaygroundStore.getState().fieldErrors.max_iterations).toBe("Too high");
    expect(usePlaygroundStore.getState().turns[1].status).toBe("error");
  });
});
