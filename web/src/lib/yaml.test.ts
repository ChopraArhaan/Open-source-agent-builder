import { load } from "js-yaml";
import { describe, expect, it } from "vitest";
import type { AgentConfig } from "./types";
import { buildAgentYaml } from "./yaml";

const baseAgent: AgentConfig = {
  name: "research-assistant",
  version: "1.0.0",
  description: "Helpful agent",
  llm: {
    provider: "openai",
    model: "gpt-4o-mini",
    temperature: 0.2,
    max_tokens: 1024,
  },
  system_prompt: "You are concise.",
  tools: ["calculator", "web_search"],
  execution: {
    max_iterations: 10,
    timeout_seconds: 60,
    max_repeats: 3,
  },
};

describe("buildAgentYaml", () => {
  it("exports valid YAML matching AgentConfig schema with max_tokens", () => {
    const yamlText = buildAgentYaml(baseAgent, {
      provider: "anthropic",
      model: "claude-3-5-haiku",
      temperature: 0.5,
      max_tokens: 2048,
      max_iterations: 12,
      timeout_seconds: 90,
      max_repeats: 2,
      system_prompt: "Updated prompt",
      tools: ["calculator"],
    });

    const parsed = load(yamlText) as Record<string, unknown>;
    expect(parsed.name).toBe("research-assistant");
    expect(parsed.version).toBe("1.0.0");
    expect(parsed.description).toBe("Helpful agent");
    expect(parsed.system_prompt).toBe("Updated prompt");
    expect(parsed.tools).toEqual(["calculator"]);
    expect(parsed.llm).toEqual({
      provider: "anthropic",
      model: "claude-3-5-haiku",
      temperature: 0.5,
      max_tokens: 2048,
    });
    expect(parsed.execution).toEqual({
      max_iterations: 12,
      timeout_seconds: 90,
      max_repeats: 2,
    });
  });

  it("omits max_tokens when null", () => {
    const yamlText = buildAgentYaml(baseAgent, {
      provider: "openai",
      model: "gpt-4o-mini",
      temperature: 0.2,
      max_tokens: null,
      max_iterations: 10,
      timeout_seconds: 60,
      max_repeats: 3,
      system_prompt: "You are concise.",
      tools: [],
    });

    const parsed = load(yamlText) as { llm: Record<string, unknown> };
    expect("max_tokens" in parsed.llm).toBe(false);
  });
});
