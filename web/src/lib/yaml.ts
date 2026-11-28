import { dump } from "js-yaml";
import type { AgentConfig, RunOverrides } from "./types";

export function buildAgentYaml(
  agent: AgentConfig,
  overrides: Required<Omit<RunOverrides, "max_tokens">> & { max_tokens: number | null },
): string {
  const llmSection: Record<string, unknown> = {
    provider: overrides.provider,
    model: overrides.model,
    temperature: overrides.temperature,
  };
  if (overrides.max_tokens !== null) {
    llmSection.max_tokens = overrides.max_tokens;
  }

  const doc = {
    name: agent.name,
    version: agent.version,
    description: agent.description,
    llm: llmSection,
    system_prompt: overrides.system_prompt,
    tools: overrides.tools,
    execution: {
      max_iterations: overrides.max_iterations,
      timeout_seconds: overrides.timeout_seconds,
      max_repeats: overrides.max_repeats,
    },
  };

  return dump(doc, {
    lineWidth: 100,
    noRefs: true,
    sortKeys: false,
  });
}
