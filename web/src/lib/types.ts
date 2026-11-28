export interface ExecutionConfig {
  max_iterations: number;
  timeout_seconds: number;
  max_repeats: number;
}

export interface LLMConfig {
  provider: string;
  model: string;
  temperature: number;
  max_tokens: number | null;
}

export interface AgentConfig {
  name: string;
  version: string;
  description: string;
  llm: LLMConfig;
  system_prompt: string;
  tools: string[];
  execution: ExecutionConfig;
}

export interface AgentSummary {
  name: string;
  version: string;
  description: string;
  tools: string[];
  provider: string;
  model: string;
  temperature: number;
  max_tokens: number | null;
  execution: ExecutionConfig;
}

export interface ToolSummary {
  name: string;
  description: string;
  parameters: Record<string, unknown>;
  timeout_seconds: number;
}

export interface ProviderSummary {
  name: string;
  requires_api_key: boolean;
  env_var: string | null;
}

export interface StoredMessage {
  role: "user" | "assistant";
  content: string;
  created_at: string;
  seq: number;
}

export interface SessionResponse {
  session_id: string;
  agent: string;
  created_at: string;
  updated_at: string;
  metadata: Record<string, unknown>;
  messages: StoredMessage[];
}

export interface SessionSummaryResponse {
  session_id: string;
  agent: string;
  created_at: string;
  updated_at: string;
  metadata: Record<string, unknown>;
  message_count: number;
}

export interface RunOverrides {
  temperature?: number;
  max_tokens?: number | null;
  max_iterations?: number;
  timeout_seconds?: number;
  max_repeats?: number;
  system_prompt?: string;
  provider?: string;
  model?: string;
  tools?: string[];
}

export interface ToolCall {
  id: string;
  name: string;
  arguments: Record<string, unknown>;
}

export interface ToolResult {
  call_id: string;
  tool_name: string;
  output: unknown;
  is_error: boolean;
  error_message: string | null;
  duration_ms: number | null;
}

export type RunEventType = "thought" | "tool_call" | "observation" | "final" | "error";

export interface RunEvent {
  type: RunEventType;
  step: number | null;
  content: string | null;
  tool_call: ToolCall | null;
  tool_result: ToolResult | null;
  metadata: Record<string, unknown>;
  timestamp: string;
  session_id?: string;
}

export interface TraceStep {
  step: number;
  thought: string | null;
  tool_name: string | null;
  tool_arguments: Record<string, unknown> | null;
  observation: string | null;
  ok: boolean | null;
  duration_ms: number | null;
}

export interface TraceTokenUsage {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
}

export interface ExecutionTrace {
  schema_version: number;
  run_id: string;
  agent: string;
  started_at: string | null;
  ended_at: string | null;
  status: string;
  metrics: {
    step_count: number;
    tool_call_count: number;
    tool_calls_by_name: Record<string, number>;
    tool_errors_by_name: Record<string, number>;
    total_duration_ms: number;
    token_usage: TraceTokenUsage | null;
  };
  steps: TraceStep[];
}

export interface RunRequestBody {
  prompt: string;
  session_id?: string;
  overrides?: RunOverrides;
  include_trace?: boolean;
}

export interface ServerCaps {
  maxIterations: number;
  maxTimeoutSeconds: number;
  maxTokens: number;
  maxSystemPromptChars: number;
  allowAnyTool: boolean;
}

export const DEFAULT_SERVER_CAPS: ServerCaps = {
  maxIterations: 50,
  maxTimeoutSeconds: 300,
  maxTokens: 32768,
  maxSystemPromptChars: 16000,
  allowAnyTool: false,
};

export interface TurnStepBlock {
  id: string;
  kind: RunEventType;
  step: number;
  content: string | null;
  toolCall: ToolCall | null;
  toolResult: ToolResult | null;
  timestamp: string;
}

export interface ConversationTurn {
  id: string;
  prompt: string;
  blocks: TurnStepBlock[];
  finalAnswer: string | null;
  errorText: string | null;
  status: "streaming" | "done" | "error" | "cancelled";
}
