import {
  AlertCircle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Plus,
  Send,
  Square,
  Terminal,
  Trash2,
  XCircle,
} from "lucide-react";
import { useState } from "react";
import Markdown from "react-markdown";
import type { ConversationTurn, SessionSummaryResponse, TurnStepBlock } from "../lib/types";
import { usePlaygroundStore } from "../stores/playground";
import { Badge } from "./ui/badge";
import { Button } from "./ui/button";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "./ui/select";
import { Textarea } from "./ui/textarea";

interface ConversationPaneProps {
  sessions: SessionSummaryResponse[];
  onSendPrompt: (prompt: string) => void;
  onStopStream: () => void;
  onCreateSession: () => void;
  onSelectSession: (sessionId: string) => void;
  onDeleteSession: (sessionId: string) => void;
}

function ThoughtBlock({ block }: { block: TurnStepBlock }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="rounded-[var(--radius-sm)] border border-[var(--border-hairline)] bg-[var(--bg-surface)]">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center gap-1.5 px-2.5 py-1.5 text-left text-[11px] text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] cursor-pointer"
      >
        {open ? (
          <ChevronDown className="h-3.5 w-3.5 shrink-0" />
        ) : (
          <ChevronRight className="h-3.5 w-3.5 shrink-0" />
        )}
        <span className="font-mono-code text-[10px] text-[var(--text-muted)]">
          Step {block.step}
        </span>
        <span className="font-medium">Thought</span>
      </button>
      {open && (
        <div className="border-t border-[var(--border-hairline)] px-3 py-2 text-xs leading-relaxed text-[var(--text-secondary)] whitespace-pre-wrap">
          {block.content}
        </div>
      )}
    </div>
  );
}

function ToolCallCard({ block }: { block: TurnStepBlock }) {
  const tc = block.toolCall;
  if (!tc) return null;
  return (
    <div className="rounded-[var(--radius-md)] border border-[var(--border-hairline)] bg-[var(--bg-elevated)] p-2.5">
      <div className="mb-1.5 flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5">
          <Terminal className="h-3.5 w-3.5 text-[var(--accent)]" />
          <span className="text-[11px] font-medium text-[var(--text-primary)]">
            Tool call
          </span>
          <Badge variant="accent">{tc.name}</Badge>
        </div>
        <span className="font-mono-code text-[10px] text-[var(--text-muted)]">
          step {block.step}
        </span>
      </div>
      <pre className="overflow-x-auto rounded-[var(--radius-sm)] bg-[var(--bg-canvas)] p-2 font-mono-code text-[11px] text-[var(--text-secondary)]">
        {JSON.stringify(tc.arguments, null, 2)}
      </pre>
    </div>
  );
}

function ObservationBlock({ block }: { block: TurnStepBlock }) {
  const res = block.toolResult;
  if (!res) return null;
  const outputText = res.is_error
    ? `Error: ${res.error_message ?? "Tool failed"}`
    : typeof res.output === "string"
      ? res.output
      : JSON.stringify(res.output, null, 2);

  return (
    <div className="rounded-[var(--radius-md)] border border-[var(--border-hairline)] bg-[var(--bg-elevated)] p-2.5">
      <div className="mb-1.5 flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5">
          {res.is_error ? (
            <XCircle className="h-3.5 w-3.5 text-[var(--status-error)]" />
          ) : (
            <CheckCircle2 className="h-3.5 w-3.5 text-[var(--status-ok)]" />
          )}
          <span className="text-[11px] font-medium text-[var(--text-primary)]">
            Observation
          </span>
          <Badge variant={res.is_error ? "error" : "ok"}>
            {res.is_error ? "error" : "ok"}
          </Badge>
        </div>
        {res.duration_ms !== null && (
          <span className="font-mono-code text-[10px] text-[var(--text-muted)]">
            {res.duration_ms.toFixed(1)} ms
          </span>
        )}
      </div>
      <pre className="overflow-x-auto rounded-[var(--radius-sm)] bg-[var(--bg-canvas)] p-2 font-mono-code text-[11px] text-[var(--text-primary)] whitespace-pre-wrap">
        {outputText}
      </pre>
    </div>
  );
}

function TurnView({ turn }: { turn: ConversationTurn }) {
  return (
    <article className="space-y-3 border-b border-[var(--border-hairline)] pb-5 last:border-b-0">
      <div className="flex items-start justify-between gap-2">
        <div>
          <span className="block font-mono-code text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
            Prompt
          </span>
          <p className="mt-0.5 text-sm font-medium text-[var(--text-primary)] whitespace-pre-wrap">
            {turn.prompt}
          </p>
        </div>
        <Badge
          variant={
            turn.status === "done"
              ? "ok"
              : turn.status === "error"
                ? "error"
                : turn.status === "cancelled"
                  ? "warn"
                  : "accent"
          }
        >
          {turn.status}
        </Badge>
      </div>

      {/* Intermediate ReAct blocks */}
      {turn.blocks.filter((b) => b.kind !== "final" && b.kind !== "error").length > 0 && (
        <div className="space-y-2 pl-2 border-l border-[var(--border-hairline)]">
          {turn.blocks.map((block) => {
            if (block.kind === "thought") {
              return <ThoughtBlock key={block.id} block={block} />;
            }
            if (block.kind === "tool_call") {
              return <ToolCallCard key={block.id} block={block} />;
            }
            if (block.kind === "observation") {
              return <ObservationBlock key={block.id} block={block} />;
            }
            return null;
          })}
        </div>
      )}

      {/* Final Answer */}
      {turn.finalAnswer !== null && (
        <div className="rounded-[var(--radius-md)] border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3.5 text-sm leading-relaxed text-[var(--text-primary)]">
          <div className="prose-playground space-y-2 [&_code]:rounded-[var(--radius-sm)] [&_code]:bg-[var(--bg-canvas)] [&_code]:px-1 [&_code]:py-0.5 [&_code]:font-mono-code [&_code]:text-xs [&_pre]:overflow-x-auto [&_pre]:rounded-[var(--radius-sm)] [&_pre]:bg-[var(--bg-canvas)] [&_pre]:p-2.5 [&_pre]:font-mono-code [&_pre]:text-xs">
            <Markdown>{turn.finalAnswer}</Markdown>
          </div>
        </div>
      )}

      {/* Error */}
      {turn.errorText && (
        <div
          role="alert"
          className="flex items-start gap-2 rounded-[var(--radius-md)] border border-[var(--status-error)]/40 bg-[var(--status-error-bg)] p-3 text-xs text-[var(--status-error)]"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{turn.errorText}</span>
        </div>
      )}
    </article>
  );
}

export function ConversationPane({
  sessions,
  onSendPrompt,
  onStopStream,
  onCreateSession,
  onSelectSession,
  onDeleteSession,
}: ConversationPaneProps) {
  const {
    selectedAgentName,
    activeSessionId,
    turns,
    isStreaming,
    bannerError,
    clearConversation,
  } = usePlaygroundStore();

  const [prompt, setPrompt] = useState("");

  const handleSubmit = () => {
    const trimmed = prompt.trim();
    if (!trimmed || isStreaming || !selectedAgentName) return;
    onSendPrompt(trimmed);
    setPrompt("");
  };

  const agentSessions = sessions.filter((s) => s.agent === selectedAgentName);

  return (
    <section
      aria-label="Conversation"
      className="flex h-full min-w-0 flex-col bg-[var(--bg-canvas)]"
    >
      {/* Session Header Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] bg-[var(--bg-surface)] px-4 py-2 sm:flex-nowrap">
        <div className="flex min-w-0 items-center gap-2">
          <span className="shrink-0 text-[11px] font-medium text-[var(--text-secondary)]">
            Session
          </span>
          <Select
            value={activeSessionId ?? "__stateless__"}
            onValueChange={(val) => {
              if (val === "__stateless__") {
                clearConversation();
              } else {
                onSelectSession(val);
              }
            }}
            disabled={isStreaming}
          >
            <SelectTrigger className="h-7 w-44 font-mono-code text-[11px] xl:w-48" aria-label="Session selector">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="__stateless__">Stateless (ephemeral)</SelectItem>
              {agentSessions.map((s) => (
                <SelectItem key={s.session_id} value={s.session_id}>
                  {s.session_id.slice(0, 8)} ({s.message_count} msgs)
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>

        <div className="flex items-center gap-1.5">
          <Button
            variant="secondary"
            size="sm"
            onClick={onCreateSession}
            disabled={isStreaming || !selectedAgentName}
          >
            <Plus className="h-3 w-3" />
            New session
          </Button>
          {activeSessionId && (
            <Button
              variant="destructive"
              size="sm"
              onClick={() => onDeleteSession(activeSessionId)}
              disabled={isStreaming}
              aria-label="Delete active session"
            >
              <Trash2 className="h-3 w-3" />
            </Button>
          )}
        </div>
      </div>

      {/* Error Banner */}
      {bannerError && (
        <div
          role="alert"
          className="mx-4 mt-3 flex items-start gap-2 rounded-[var(--radius-sm)] border border-[var(--status-error)]/40 bg-[var(--status-error-bg)] px-3 py-2 text-xs text-[var(--status-error)]"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{bannerError}</span>
        </div>
      )}

      {/* Turn History */}
      <div className="flex-1 overflow-y-auto px-5 py-4">
        {turns.length === 0 ? (
          <div className="flex h-full flex-col items-center justify-center text-center">
            <h3 className="font-display text-xl text-[var(--text-primary)]">
              Run {selectedAgentName ?? "an agent"}
            </h3>
            <p className="mt-1.5 max-w-sm text-xs leading-relaxed text-[var(--text-secondary)]">
              Send a prompt below to stream thoughts, tool invocations, observations, and the final trace.
            </p>
          </div>
        ) : (
          <div className="space-y-5">
            {turns.map((t) => (
              <TurnView key={t.id} turn={t} />
            ))}
          </div>
        )}
      </div>

      {/* Composer */}
      <div className="border-t border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3.5">
        <div className="flex items-end gap-2">
          <Textarea
            aria-label="Prompt input"
            placeholder="Ask the agent something... (Enter to send, Shift+Enter for newline)"
            value={prompt}
            rows={2}
            onChange={(e) => setPrompt(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                handleSubmit();
              }
            }}
            disabled={!selectedAgentName}
            className="min-h-[56px] resize-none text-xs"
          />
          {isStreaming ? (
            <Button
              variant="destructive"
              onClick={onStopStream}
              className="h-9 shrink-0 px-3"
              aria-label="Stop stream"
            >
              <Square className="h-3.5 w-3.5" />
              Stop
            </Button>
          ) : (
            <Button
              onClick={handleSubmit}
              disabled={!prompt.trim() || !selectedAgentName}
              className="h-9 shrink-0 px-3"
              aria-label="Send prompt"
            >
              <Send className="h-3.5 w-3.5" />
              Send
            </Button>
          )}
        </div>
      </div>
    </section>
  );
}
