import { Activity, Download } from "lucide-react";
import { usePlaygroundStore } from "../stores/playground";
import { Badge } from "./ui/badge";
import { Button } from "./ui/button";

export function InspectorPane() {
  const { activeTrace, isStreaming } = usePlaygroundStore();

  const handleExportTrace = () => {
    if (!activeTrace) return;
    const blob = new Blob([JSON.stringify(activeTrace, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `trace-${activeTrace.run_id.slice(0, 8)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  if (!activeTrace) {
    return (
      <aside
        aria-label="Trace inspector"
        className="flex h-full flex-col items-center justify-center bg-[var(--bg-surface)] p-6 text-center"
      >
        <Activity className="mb-2 h-5 w-5 text-[var(--text-muted)]" />
        <p className="text-xs font-medium text-[var(--text-primary)]">
          {isStreaming ? "Collecting trace..." : "No trace yet"}
        </p>
        <p className="mt-1 text-[11px] text-[var(--text-muted)]">
          Completed runs with trace enabled appear here with step durations, token metrics, and tool counts.
        </p>
      </aside>
    );
  }

  const { metrics, steps } = activeTrace;
  const statusVariant =
    activeTrace.status === "final"
      ? "ok"
      : activeTrace.status === "cancelled"
        ? "warn"
        : "error";

  return (
    <aside
      aria-label="Trace inspector"
      className="flex h-full flex-col overflow-y-auto bg-[var(--bg-surface)] p-4 text-xs"
    >
      <div className="mb-3 flex items-center justify-between gap-2">
        <h2 className="font-display text-base font-medium text-[var(--text-primary)]">
          Inspector
        </h2>
        <Button variant="secondary" size="sm" onClick={handleExportTrace}>
          <Download className="h-3 w-3" />
          Export JSON
        </Button>
      </div>

      {/* Summary Metrics */}
      <div className="mb-4 grid grid-cols-2 gap-2">
        <div className="rounded-[var(--radius-sm)] border border-[var(--border-hairline)] bg-[var(--bg-elevated)] p-2.5">
          <span className="block text-[10px] text-[var(--text-muted)]">Status</span>
          <div className="mt-1">
            <Badge variant={statusVariant}>{activeTrace.status}</Badge>
          </div>
        </div>
        <div className="rounded-[var(--radius-sm)] border border-[var(--border-hairline)] bg-[var(--bg-elevated)] p-2.5">
          <span className="block text-[10px] text-[var(--text-muted)]">Duration</span>
          <span className="mt-1 block font-mono-code text-xs font-medium text-[var(--text-primary)]">
            {metrics.total_duration_ms.toFixed(1)} ms
          </span>
        </div>
        <div className="rounded-[var(--radius-sm)] border border-[var(--border-hairline)] bg-[var(--bg-elevated)] p-2.5">
          <span className="block text-[10px] text-[var(--text-muted)]">Steps / Tool calls</span>
          <span className="mt-1 block font-mono-code text-xs font-medium text-[var(--text-primary)]">
            {metrics.step_count} / {metrics.tool_call_count}
          </span>
        </div>
        <div className="rounded-[var(--radius-sm)] border border-[var(--border-hairline)] bg-[var(--bg-elevated)] p-2.5">
          <span className="block text-[10px] text-[var(--text-muted)]">Token usage</span>
          <span className="mt-1 block font-mono-code text-xs font-medium text-[var(--text-primary)]">
            {metrics.token_usage ? `${String(metrics.token_usage.total_tokens)} tok` : "not reported"}
          </span>
        </div>
      </div>

      {metrics.token_usage && (
        <div className="mb-4 rounded-[var(--radius-sm)] border border-[var(--border-hairline)] bg-[var(--bg-elevated)] px-3 py-2 font-mono-code text-[11px] text-[var(--text-secondary)]">
          prompt {metrics.token_usage.prompt_tokens} · completion{" "}
          {metrics.token_usage.completion_tokens}
        </div>
      )}

      {/* Per-tool Counts */}
      {Object.keys(metrics.tool_calls_by_name).length > 0 && (
        <div className="mb-4 space-y-1.5">
          <h3 className="text-[11px] font-medium text-[var(--text-secondary)]">
            Tool calls
          </h3>
          <div className="space-y-1 rounded-[var(--radius-sm)] border border-[var(--border-hairline)] bg-[var(--bg-elevated)] p-2">
            {Object.entries(metrics.tool_calls_by_name).map(([toolName, count]) => {
              const errs = metrics.tool_errors_by_name[toolName] ?? 0;
              return (
                <div
                  key={toolName}
                  className="flex items-center justify-between font-mono-code text-[11px]"
                >
                  <span className="text-[var(--text-primary)]">{toolName}</span>
                  <span className="text-[var(--text-secondary)]">
                    {count} call{count === 1 ? "" : "s"}
                    {errs > 0 ? ` (${String(errs)} err)` : ""}
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Step Timeline */}
      <div className="space-y-2">
        <h3 className="text-[11px] font-medium text-[var(--text-secondary)]">
          Step timeline
        </h3>
        <ol className="space-y-2">
          {steps.map((s) => (
            <li
              key={s.step}
              className="rounded-[var(--radius-sm)] border border-[var(--border-hairline)] bg-[var(--bg-elevated)] p-2.5"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="font-mono-code text-[11px] font-medium text-[var(--text-primary)]">
                  Step {s.step}
                  {s.tool_name ? ` · ${s.tool_name}` : ""}
                </span>
                <div className="flex items-center gap-1.5">
                  {s.ok !== null && (
                    <Badge variant={s.ok ? "ok" : "error"}>
                      {s.ok ? "ok" : "err"}
                    </Badge>
                  )}
                  {s.duration_ms !== null && (
                    <span className="font-mono-code text-[10px] text-[var(--text-muted)]">
                      {s.duration_ms.toFixed(1)}ms
                    </span>
                  )}
                </div>
              </div>
              {s.thought && (
                <p className="mt-1 line-clamp-2 text-[11px] text-[var(--text-secondary)]">
                  {s.thought.replace(/\*\*|`/g, "")}
                </p>
              )}
            </li>
          ))}
        </ol>
      </div>
    </aside>
  );
}
