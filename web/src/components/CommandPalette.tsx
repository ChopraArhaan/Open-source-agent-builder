import { Command } from "cmdk";
import { KeyRound, Moon, Plus, Square, Sun, Wrench } from "lucide-react";
import type { AgentSummary } from "../lib/types";
import { usePlaygroundStore } from "../stores/playground";
import { useSettingsStore } from "../stores/settings";
import { Dialog, DialogContent, DialogTitle } from "./ui/dialog";

interface CommandPaletteProps {
  agents: AgentSummary[];
  onSelectAgent: (name: string) => void;
  onNewSession: () => void;
  onStopStream: () => void;
}

export function CommandPalette({
  agents,
  onSelectAgent,
  onNewSession,
  onStopStream,
}: CommandPaletteProps) {
  const {
    commandPaletteOpen,
    setCommandPaletteOpen,
    setSettingsOpen,
    setToolBrowserOpen,
    isStreaming,
  } = usePlaygroundStore();
  const { theme, toggleTheme } = useSettingsStore();

  const runAndClose = (fn: () => void) => {
    setCommandPaletteOpen(false);
    fn();
  };

  return (
    <Dialog open={commandPaletteOpen} onOpenChange={setCommandPaletteOpen}>
      <DialogContent className="max-w-md overflow-hidden p-0">
        <DialogTitle className="sr-only">Command Palette</DialogTitle>
        <Command className="bg-[var(--bg-surface)] text-[var(--text-primary)]">
          <Command.Input
            placeholder="Type a command or search agents..."
            className="w-full border-b border-[var(--border-hairline)] bg-transparent px-3.5 py-3 text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:outline-none"
          />
          <Command.List className="max-h-72 overflow-y-auto p-1.5 text-xs">
            <Command.Empty className="py-6 text-center text-xs text-[var(--text-muted)]">
              No matching commands.
            </Command.Empty>

            <Command.Group
              heading="Actions"
              className="px-2 py-1 text-[10px] font-medium text-[var(--text-muted)]"
            >
              <Command.Item
                onSelect={() => runAndClose(onNewSession)}
                className="flex cursor-pointer items-center gap-2 rounded-[var(--radius-sm)] px-2.5 py-2 text-[var(--text-primary)] aria-selected:bg-[var(--bg-hover)]"
              >
                <Plus className="h-3.5 w-3.5 text-[var(--accent)]" />
                <span>New session</span>
              </Command.Item>
              {isStreaming && (
                <Command.Item
                  onSelect={() => runAndClose(onStopStream)}
                  className="flex cursor-pointer items-center gap-2 rounded-[var(--radius-sm)] px-2.5 py-2 text-[var(--status-error)] aria-selected:bg-[var(--bg-hover)]"
                >
                  <Square className="h-3.5 w-3.5" />
                  <span>Stop current stream</span>
                </Command.Item>
              )}
              <Command.Item
                onSelect={() => runAndClose(() => setSettingsOpen(true))}
                className="flex cursor-pointer items-center gap-2 rounded-[var(--radius-sm)] px-2.5 py-2 text-[var(--text-primary)] aria-selected:bg-[var(--bg-hover)]"
              >
                <KeyRound className="h-3.5 w-3.5 text-[var(--accent)]" />
                <span>Open Settings & API Keys</span>
              </Command.Item>
              <Command.Item
                onSelect={() => runAndClose(() => setToolBrowserOpen(true))}
                className="flex cursor-pointer items-center gap-2 rounded-[var(--radius-sm)] px-2.5 py-2 text-[var(--text-primary)] aria-selected:bg-[var(--bg-hover)]"
              >
                <Wrench className="h-3.5 w-3.5 text-[var(--accent)]" />
                <span>Browse Tool Schemas</span>
              </Command.Item>
              <Command.Item
                onSelect={() => runAndClose(toggleTheme)}
                className="flex cursor-pointer items-center gap-2 rounded-[var(--radius-sm)] px-2.5 py-2 text-[var(--text-primary)] aria-selected:bg-[var(--bg-hover)]"
              >
                {theme === "dark" ? (
                  <Sun className="h-3.5 w-3.5 text-[var(--accent)]" />
                ) : (
                  <Moon className="h-3.5 w-3.5 text-[var(--accent)]" />
                )}
                <span>Switch to {theme === "dark" ? "light" : "dark"} theme</span>
              </Command.Item>
            </Command.Group>

            {agents.length > 0 && (
              <Command.Group
                heading="Switch Agent"
                className="mt-1 px-2 py-1 text-[10px] font-medium text-[var(--text-muted)]"
              >
                {agents.map((ag) => (
                  <Command.Item
                    key={ag.name}
                    onSelect={() => runAndClose(() => onSelectAgent(ag.name))}
                    className="flex cursor-pointer items-center justify-between rounded-[var(--radius-sm)] px-2.5 py-2 text-[var(--text-primary)] aria-selected:bg-[var(--bg-hover)]"
                  >
                    <span>{ag.name}</span>
                    <span className="font-mono-code text-[10px] text-[var(--text-muted)]">
                      {ag.provider}/{ag.model}
                    </span>
                  </Command.Item>
                ))}
              </Command.Group>
            )}
          </Command.List>
        </Command>
      </DialogContent>
    </Dialog>
  );
}
