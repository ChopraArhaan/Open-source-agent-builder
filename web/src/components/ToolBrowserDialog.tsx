import type { ToolSummary } from "../lib/types";
import { usePlaygroundStore } from "../stores/playground";
import { Badge } from "./ui/badge";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "./ui/dialog";

interface ToolBrowserDialogProps {
  tools: ToolSummary[];
}

export function ToolBrowserDialog({ tools }: ToolBrowserDialogProps) {
  const { toolBrowserOpen, setToolBrowserOpen } = usePlaygroundStore();

  return (
    <Dialog open={toolBrowserOpen} onOpenChange={setToolBrowserOpen}>
      <DialogContent className="max-h-[80vh] max-w-2xl overflow-y-auto">
        <DialogHeader>
          <DialogTitle>Registered Tools</DialogTitle>
          <DialogDescription>
            JSON Schemas exported from the backend ToolRegistry.
          </DialogDescription>
        </DialogHeader>

        <div className="space-y-3">
          {tools.length === 0 ? (
            <p className="text-xs text-[var(--text-muted)]">No tools registered.</p>
          ) : (
            tools.map((tool) => (
              <div
                key={tool.name}
                className="rounded-[var(--radius-md)] border border-[var(--border-hairline)] bg-[var(--bg-elevated)] p-3"
              >
                <div className="mb-1 flex items-center justify-between gap-2">
                  <span className="font-mono-code text-xs font-medium text-[var(--text-primary)]">
                    {tool.name}
                  </span>
                  <Badge>{tool.timeout_seconds}s timeout</Badge>
                </div>
                <p className="mb-2 text-xs text-[var(--text-secondary)]">
                  {tool.description}
                </p>
                <pre className="overflow-x-auto rounded-[var(--radius-sm)] bg-[var(--bg-canvas)] p-2 font-mono-code text-[11px] text-[var(--text-secondary)]">
                  {JSON.stringify(tool.parameters, null, 2)}
                </pre>
              </div>
            ))
          )}
        </div>
      </DialogContent>
    </Dialog>
  );
}
