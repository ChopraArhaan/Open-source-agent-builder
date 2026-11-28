import { Check, Copy, RotateCcw, Wrench } from "lucide-react";
import { useState } from "react";
import { buildAgentYaml } from "../lib/yaml";
import { DEFAULT_SERVER_CAPS } from "../lib/types";
import type { AgentConfig, AgentSummary, ProviderSummary, ToolSummary } from "../lib/types";
import { usePlaygroundStore } from "../stores/playground";
import { Badge } from "./ui/badge";
import { Button } from "./ui/button";
import { Input } from "./ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "./ui/select";
import { Slider } from "./ui/slider";
import { Textarea } from "./ui/textarea";

interface ConfigurePaneProps {
  agents: AgentSummary[];
  activeAgentConfig: AgentConfig | undefined;
  providers: ProviderSummary[];
  tools: ToolSummary[];
  onSelectAgent: (name: string) => void;
}

export function ConfigurePane({
  agents,
  activeAgentConfig,
  providers,
  tools,
  onSelectAgent,
}: ConfigurePaneProps) {
  const {
    draft,
    fieldErrors,
    updateDraft,
    resetDraftToAgent,
    setToolBrowserOpen,
    isStreaming,
  } = usePlaygroundStore();

  const [copiedYaml, setCopiedYaml] = useState(false);

  if (!activeAgentConfig || !draft) {
    return (
      <div className="flex h-full items-center justify-center p-4 text-xs text-[var(--text-secondary)]">
        Select an agent to configure parameters.
      </div>
    );
  }

  const caps = DEFAULT_SERVER_CAPS;
  const availableToolNames = caps.allowAnyTool
    ? tools.map((t) => t.name)
    : activeAgentConfig.tools;

  const handleToggleTool = (toolName: string) => {
    const exists = draft.tools.includes(toolName);
    const next = exists
      ? draft.tools.filter((t) => t !== toolName)
      : [...draft.tools, toolName];
    updateDraft({ tools: next });
  };

  const handleCopyYaml = async () => {
    const yamlText = buildAgentYaml(activeAgentConfig, draft);
    await navigator.clipboard.writeText(yamlText);
    setCopiedYaml(true);
    window.setTimeout(() => setCopiedYaml(false), 1800);
  };

  return (
    <aside
      aria-label="Configure agent"
      className="flex h-full flex-col overflow-y-auto bg-[var(--bg-surface)] p-4 text-xs"
    >
      <div className="mb-3 flex items-center justify-between gap-2">
        <h2 className="font-display text-base font-medium text-[var(--text-primary)]">
          Configure
        </h2>
        <div className="flex items-center gap-1.5">
          <Button
            variant="ghost"
            size="sm"
            onClick={() => resetDraftToAgent(activeAgentConfig)}
            disabled={isStreaming}
            title="Reset to agent defaults"
          >
            <RotateCcw className="h-3 w-3" />
            Reset
          </Button>
          <Button
            variant="secondary"
            size="sm"
            onClick={() => void handleCopyYaml()}
            title="Copy current settings as agent.yaml"
          >
            {copiedYaml ? (
              <>
                <Check className="h-3 w-3 text-[var(--status-ok)]" />
                Copied
              </>
            ) : (
              <>
                <Copy className="h-3 w-3" />
                agent.yaml
              </>
            )}
          </Button>
        </div>
      </div>

      <div className="space-y-4">
        {/* Agent Picker */}
        <div className="space-y-1.5">
          <label
            htmlFor="agent-select"
            className="block text-[11px] font-medium text-[var(--text-secondary)]"
          >
            Agent
          </label>
          <Select
            value={activeAgentConfig.name}
            onValueChange={onSelectAgent}
            disabled={isStreaming}
          >
            <SelectTrigger id="agent-select" aria-label="Agent">
              <SelectValue placeholder="Choose agent" />
            </SelectTrigger>
            <SelectContent>
              {agents.map((ag) => (
                <SelectItem key={ag.name} value={ag.name}>
                  {ag.name}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          {activeAgentConfig.description && (
            <p className="text-[11px] leading-relaxed text-[var(--text-muted)]">
              {activeAgentConfig.description}
            </p>
          )}
        </div>

        {/* Provider & Model */}
        <div className="grid grid-cols-2 gap-2.5">
          <div className="space-y-1.5">
            <label
              htmlFor="provider-select"
              className="block text-[11px] font-medium text-[var(--text-secondary)]"
            >
              Provider
            </label>
            <Select
              value={draft.provider}
              onValueChange={(val) => updateDraft({ provider: val })}
              disabled={isStreaming}
            >
              <SelectTrigger id="provider-select" aria-label="Provider">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {providers.map((p) => (
                  <SelectItem key={p.name} value={p.name}>
                    {p.name}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>

          <div className="space-y-1.5">
            <label
              htmlFor="model-input"
              className="block text-[11px] font-medium text-[var(--text-secondary)]"
            >
              Model
            </label>
            <Input
              id="model-input"
              value={draft.model}
              onChange={(e) => updateDraft({ model: e.target.value })}
              placeholder="e.g. gpt-4o-mini"
              className="font-mono-code text-[11px]"
              disabled={isStreaming}
            />
          </div>
        </div>

        {/* Temperature */}
        <div className="space-y-1.5">
          <div className="flex items-center justify-between">
            <label
              htmlFor="temperature-input"
              className="text-[11px] font-medium text-[var(--text-secondary)]"
            >
              Temperature
            </label>
            <span className="font-mono-code text-[10px] text-[var(--text-muted)]">
              default {activeAgentConfig.llm.temperature} · cap 2.0
            </span>
          </div>
          <div className="flex items-center gap-2.5">
            <Slider
              aria-label="Temperature slider"
              min={0}
              max={2}
              step={0.1}
              value={[draft.temperature]}
              onValueChange={(vals) => {
                const v = vals[0];
                if (typeof v === "number") updateDraft({ temperature: v });
              }}
              disabled={isStreaming}
            />
            <Input
              id="temperature-input"
              type="number"
              min={0}
              max={2}
              step={0.1}
              value={draft.temperature}
              onChange={(e) => {
                const n = Number(e.target.value);
                if (!Number.isNaN(n)) updateDraft({ temperature: n });
              }}
              className="w-16 font-mono-code text-[11px]"
              disabled={isStreaming}
            />
          </div>
          {fieldErrors.temperature && (
            <p className="text-[11px] text-[var(--status-error)]">{fieldErrors.temperature}</p>
          )}
        </div>

        {/* Max Tokens */}
        <div className="space-y-1.5">
          <div className="flex items-center justify-between">
            <label
              htmlFor="max-tokens-input"
              className="text-[11px] font-medium text-[var(--text-secondary)]"
            >
              Max tokens
            </label>
            <span className="font-mono-code text-[10px] text-[var(--text-muted)]">
              default {activeAgentConfig.llm.max_tokens ?? "unset"} · cap {caps.maxTokens}
            </span>
          </div>
          <Input
            id="max-tokens-input"
            type="number"
            min={1}
            max={caps.maxTokens}
            value={draft.max_tokens ?? ""}
            placeholder="Provider default"
            onChange={(e) => {
              const raw = e.target.value.trim();
              updateDraft({ max_tokens: raw === "" ? null : Number(raw) });
            }}
            className="font-mono-code text-[11px]"
            disabled={isStreaming}
          />
          {fieldErrors.max_tokens && (
            <p className="text-[11px] text-[var(--status-error)]">{fieldErrors.max_tokens}</p>
          )}
        </div>

        {/* Execution Limits */}
        <div className="grid grid-cols-3 gap-2">
          <div className="space-y-1">
            <label
              htmlFor="max-iterations-input"
              className="block text-[11px] font-medium text-[var(--text-secondary)]"
            >
              Max iters
            </label>
            <Input
              id="max-iterations-input"
              type="number"
              min={1}
              max={caps.maxIterations}
              value={draft.max_iterations}
              onChange={(e) => {
                const n = Number(e.target.value);
                if (!Number.isNaN(n)) updateDraft({ max_iterations: n });
              }}
              className="font-mono-code text-[11px]"
              disabled={isStreaming}
            />
            <span className="block whitespace-nowrap font-mono-code text-[10px] text-[var(--text-muted)]">
              def {activeAgentConfig.execution.max_iterations} · ≤{caps.maxIterations}
            </span>
            {fieldErrors.max_iterations && (
              <p className="text-[10px] text-[var(--status-error)]">{fieldErrors.max_iterations}</p>
            )}
          </div>

          <div className="space-y-1">
            <label
              htmlFor="timeout-input"
              className="block text-[11px] font-medium text-[var(--text-secondary)]"
            >
              Timeout (s)
            </label>
            <Input
              id="timeout-input"
              type="number"
              min={1}
              max={caps.maxTimeoutSeconds}
              value={draft.timeout_seconds}
              onChange={(e) => {
                const n = Number(e.target.value);
                if (!Number.isNaN(n)) updateDraft({ timeout_seconds: n });
              }}
              className="font-mono-code text-[11px]"
              disabled={isStreaming}
            />
            <span className="block whitespace-nowrap font-mono-code text-[10px] text-[var(--text-muted)]">
              def {activeAgentConfig.execution.timeout_seconds} · ≤{caps.maxTimeoutSeconds}
            </span>
            {fieldErrors.timeout_seconds && (
              <p className="text-[10px] text-[var(--status-error)]">{fieldErrors.timeout_seconds}</p>
            )}
          </div>

          <div className="space-y-1">
            <label
              htmlFor="max-repeats-input"
              className="block text-[11px] font-medium text-[var(--text-secondary)]"
            >
              Max repeats
            </label>
            <Input
              id="max-repeats-input"
              type="number"
              min={2}
              max={20}
              value={draft.max_repeats}
              onChange={(e) => {
                const n = Number(e.target.value);
                if (!Number.isNaN(n)) updateDraft({ max_repeats: n });
              }}
              className="font-mono-code text-[11px]"
              disabled={isStreaming}
            />
            <span className="block whitespace-nowrap font-mono-code text-[10px] text-[var(--text-muted)]">
              def {activeAgentConfig.execution.max_repeats} · ≥2
            </span>
            {fieldErrors.max_repeats && (
              <p className="text-[10px] text-[var(--status-error)]">{fieldErrors.max_repeats}</p>
            )}
          </div>
        </div>

        {/* System Prompt */}
        <div className="space-y-1.5">
          <div className="flex items-center justify-between">
            <label
              htmlFor="system-prompt-input"
              className="text-[11px] font-medium text-[var(--text-secondary)]"
            >
              System prompt
            </label>
            <span className="font-mono-code text-[10px] text-[var(--text-muted)]">
              {draft.system_prompt.length} / {caps.maxSystemPromptChars}
            </span>
          </div>
          <Textarea
            id="system-prompt-input"
            rows={4}
            value={draft.system_prompt}
            onChange={(e) => updateDraft({ system_prompt: e.target.value })}
            className="font-mono-code text-[11px] leading-relaxed"
            disabled={isStreaming}
          />
          {fieldErrors.system_prompt && (
            <p className="text-[11px] text-[var(--status-error)]">{fieldErrors.system_prompt}</p>
          )}
        </div>

        {/* Tools Checklist */}
        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-medium text-[var(--text-secondary)]">
              Tools ({draft.tools.length})
            </span>
            <Button
              variant="ghost"
              size="sm"
              onClick={() => setToolBrowserOpen(true)}
            >
              <Wrench className="h-3 w-3" />
              Schemas
            </Button>
          </div>
          {availableToolNames.length === 0 ? (
            <p className="text-[11px] text-[var(--text-muted)]">
              No tools configured for this agent.
            </p>
          ) : (
            <div className="space-y-1.5 rounded-[var(--radius-sm)] border border-[var(--border-hairline)] bg-[var(--bg-elevated)] p-2">
              {availableToolNames.map((tName) => {
                const checked = draft.tools.includes(tName);
                return (
                  <label
                    key={tName}
                    className="flex cursor-pointer items-center justify-between gap-2 rounded-[var(--radius-sm)] px-1.5 py-1 hover:bg-[var(--bg-hover)]"
                  >
                    <span className="flex items-center gap-2">
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() => handleToggleTool(tName)}
                        disabled={isStreaming}
                        className="accent-[var(--accent)]"
                      />
                      <span className="font-mono-code text-[11px] text-[var(--text-primary)]">
                        {tName}
                      </span>
                    </span>
                    <Badge variant={checked ? "accent" : "default"}>
                      {checked ? "on" : "off"}
                    </Badge>
                  </label>
                );
              })}
            </div>
          )}
          {fieldErrors.tools && (
            <p className="text-[11px] text-[var(--status-error)]">{fieldErrors.tools}</p>
          )}
        </div>
      </div>
    </aside>
  );
}
