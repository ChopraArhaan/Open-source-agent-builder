import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Command, Moon, Settings, Sun, Wrench } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { CommandPalette } from "./components/CommandPalette";
import { ConfigurePane } from "./components/ConfigurePane";
import { ConversationPane } from "./components/ConversationPane";
import { InspectorPane } from "./components/InspectorPane";
import { SettingsDialog } from "./components/SettingsDialog";
import { ToolBrowserDialog } from "./components/ToolBrowserDialog";
import { Badge } from "./components/ui/badge";
import { Button } from "./components/ui/button";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "./components/ui/tabs";
import {
  createSession,
  deleteSession,
  fetchAgentConfig,
  fetchAgents,
  fetchProviders,
  fetchSession,
  fetchSessions,
  fetchTools,
} from "./lib/api";
import { ApiError } from "./lib/errors";
import { streamAgentRun } from "./lib/sse";
import { usePlaygroundStore, type MobilePaneTab } from "./stores/playground";
import { applyThemeToDom, useSettingsStore } from "./stores/settings";

export default function App() {
  const queryClient = useQueryClient();
  const { theme, toggleTheme, apiBase, serverApiKey, llmApiKey } = useSettingsStore();
  const {
    selectedAgentName,
    draft,
    activeSessionId,
    isStreaming,
    mobileTab,
    selectAgent,
    setActiveSession,
    startTurn,
    applyStreamEvent,
    markTurnCancelled,
    markTurnError,
    setStreaming,
    setBannerError,
    setMobileTab,
    setSettingsOpen,
    setCommandPaletteOpen,
    setToolBrowserOpen,
    clearConversation,
  } = usePlaygroundStore();

  const abortRef = useRef<AbortController | null>(null);
  const [leftWidth, setLeftWidth] = useState(310);
  const [rightWidth, setRightWidth] = useState(320);

  useEffect(() => {
    applyThemeToDom(theme);
  }, [theme]);

  const apiCfg = { baseUrl: apiBase, serverApiKey };

  const agentsQuery = useQuery({
    queryKey: ["agents", apiBase, serverApiKey],
    queryFn: () => fetchAgents(apiCfg),
  });

  const toolsQuery = useQuery({
    queryKey: ["tools", apiBase, serverApiKey],
    queryFn: () => fetchTools(apiCfg),
  });

  const providersQuery = useQuery({
    queryKey: ["providers", apiBase, serverApiKey],
    queryFn: () => fetchProviders(apiCfg),
  });

  const sessionsQuery = useQuery({
    queryKey: ["sessions", apiBase, serverApiKey, selectedAgentName],
    queryFn: () => fetchSessions(apiCfg, selectedAgentName ?? undefined),
    enabled: Boolean(selectedAgentName),
  });

  const activeAgentQuery = useQuery({
    queryKey: ["agent-config", apiBase, serverApiKey, selectedAgentName],
    queryFn: () => fetchAgentConfig(apiCfg, selectedAgentName ?? ""),
    enabled: Boolean(selectedAgentName),
  });

  // Auto-select first agent on load
  useEffect(() => {
    const first = agentsQuery.data?.[0];
    if (!selectedAgentName && first) {
      void fetchAgentConfig(apiCfg, first.name).then((cfg) => selectAgent(cfg));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [agentsQuery.data, selectedAgentName]);

  // Surface metadata load errors (e.g. 401 when server key is required)
  useEffect(() => {
    if (agentsQuery.error) {
      const msg =
        agentsQuery.error instanceof Error
          ? agentsQuery.error.message
          : "Failed to load agents";
      setBannerError(msg);
    }
  }, [agentsQuery.error, setBannerError]);

  const handleSelectAgent = useCallback(
    async (name: string) => {
      try {
        const cfg = await fetchAgentConfig({ baseUrl: apiBase, serverApiKey }, name);
        selectAgent(cfg);
      } catch (err) {
        setBannerError(err instanceof Error ? err.message : "Failed to switch agent");
      }
    },
    [apiBase, serverApiKey, selectAgent, setBannerError],
  );

  const handleCreateSession = useCallback(async () => {
    if (!selectedAgentName) return;
    try {
      const created = await createSession({ baseUrl: apiBase, serverApiKey }, selectedAgentName);
      setActiveSession(created);
      await queryClient.invalidateQueries({ queryKey: ["sessions"] });
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : "Failed to create session");
    }
  }, [apiBase, serverApiKey, selectedAgentName, setActiveSession, queryClient, setBannerError]);

  const handleSelectSession = useCallback(
    async (sessionId: string) => {
      try {
        const session = await fetchSession({ baseUrl: apiBase, serverApiKey }, sessionId);
        setActiveSession(session);
      } catch (err) {
        setBannerError(err instanceof Error ? err.message : "Failed to load session");
      }
    },
    [apiBase, serverApiKey, setActiveSession, setBannerError],
  );

  const handleDeleteSession = useCallback(
    async (sessionId: string) => {
      try {
        await deleteSession({ baseUrl: apiBase, serverApiKey }, sessionId);
        clearConversation();
        await queryClient.invalidateQueries({ queryKey: ["sessions"] });
      } catch (err) {
        setBannerError(err instanceof Error ? err.message : "Failed to delete session");
      }
    },
    [apiBase, serverApiKey, clearConversation, queryClient, setBannerError],
  );

  const handleStopStream = useCallback(() => {
    abortRef.current?.abort();
  }, []);

  const handleSendPrompt = useCallback(
    async (prompt: string) => {
      if (!selectedAgentName || !draft) return;
      const turnId = `turn-${String(Date.now())}`;
      const controller = new AbortController();
      abortRef.current = controller;
      startTurn(turnId, prompt);

      try {
        await streamAgentRun({
          baseUrl: apiBase,
          agentName: selectedAgentName,
          serverApiKey,
          llmApiKey,
          signal: controller.signal,
          body: {
            prompt,
            session_id: activeSessionId ?? undefined,
            include_trace: true,
            overrides: {
              provider: draft.provider,
              model: draft.model,
              temperature: draft.temperature,
              max_tokens: draft.max_tokens ?? undefined,
              max_iterations: draft.max_iterations,
              timeout_seconds: draft.timeout_seconds,
              max_repeats: draft.max_repeats,
              system_prompt: draft.system_prompt,
              tools: draft.tools,
            },
          },
          onEvent: (eventName, rawData) => {
            applyStreamEvent(turnId, eventName, rawData);
          },
        });

        if (controller.signal.aborted) {
          markTurnCancelled(turnId);
        } else {
          setStreaming(false);
          if (activeSessionId) {
            await queryClient.invalidateQueries({ queryKey: ["sessions"] });
          }
        }
      } catch (err) {
        if (controller.signal.aborted) {
          markTurnCancelled(turnId);
          return;
        }
        if (err instanceof ApiError) {
          markTurnError(turnId, err.message, err.fieldErrors);
        } else {
          markTurnError(
            turnId,
            err instanceof Error ? err.message : "Failed to run agent",
          );
        }
      } finally {
        abortRef.current = null;
      }
    },
    [
      selectedAgentName,
      draft,
      apiBase,
      serverApiKey,
      llmApiKey,
      activeSessionId,
      startTurn,
      applyStreamEvent,
      markTurnCancelled,
      markTurnError,
      setStreaming,
      queryClient,
    ],
  );

  // Global keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setCommandPaletteOpen(true);
      } else if ((e.metaKey || e.ctrlKey) && e.shiftKey && e.key.toLowerCase() === "n") {
        e.preventDefault();
        void handleCreateSession();
      } else if ((e.metaKey || e.ctrlKey) && e.shiftKey && e.key.toLowerCase() === "l") {
        e.preventDefault();
        toggleTheme();
      } else if (e.key === "Escape" && isStreaming) {
        handleStopStream();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [setCommandPaletteOpen, handleCreateSession, toggleTheme, isStreaming, handleStopStream]);

  // Resizable divider drag handlers
  const startDragLeft = () => {
    const onMove = (ev: MouseEvent) => {
      setLeftWidth(Math.min(460, Math.max(240, ev.clientX)));
    };
    const onUp = () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  };

  const startDragRight = () => {
    const onMove = (ev: MouseEvent) => {
      setRightWidth(Math.min(480, Math.max(250, window.innerWidth - ev.clientX)));
    };
    const onUp = () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  };

  const agents = agentsQuery.data ?? [];
  const tools = toolsQuery.data ?? [];
  const providers = providersQuery.data ?? [];
  const sessions = sessionsQuery.data ?? [];

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-[var(--bg-canvas)] text-[var(--text-primary)]">
      {/* Top Header */}
      <header className="flex h-12 shrink-0 items-center justify-between border-b border-[var(--border-hairline)] bg-[var(--bg-surface)] px-4">
        <div className="flex items-center gap-3">
          <h1 className="font-display text-lg font-medium tracking-tight text-[var(--text-primary)]">
            Agent Builder
          </h1>
          <Badge variant="accent">Playground</Badge>
          {selectedAgentName && (
            <span className="hidden font-mono-code text-[11px] text-[var(--text-secondary)] sm:inline">
              {selectedAgentName}
            </span>
          )}
        </div>

        <div className="flex items-center gap-1.5">
          <Button
            variant="secondary"
            size="sm"
            onClick={() => setCommandPaletteOpen(true)}
            aria-label="Open command palette"
          >
            <Command className="h-3 w-3" />
            <span className="hidden sm:inline">Command</span>
            <kbd className="ml-1 hidden font-mono-code text-[10px] text-[var(--text-muted)] md:inline">
              Ctrl+K
            </kbd>
          </Button>
          <Button
            variant="ghost"
            size="sm"
            onClick={() => setToolBrowserOpen(true)}
            aria-label="Open tool schemas"
          >
            <Wrench className="h-3.5 w-3.5" />
            <span className="hidden md:inline">Tools</span>
          </Button>
          <Button
            variant="ghost"
            size="icon"
            onClick={toggleTheme}
            aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
          >
            {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </Button>
          <Button
            variant="secondary"
            size="sm"
            onClick={() => setSettingsOpen(true)}
            aria-label="Open settings"
          >
            <Settings className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">Settings</span>
          </Button>
        </div>
      </header>

      {/* Desktop 3-Pane Resizable Layout */}
      <main className="hidden min-h-0 flex-1 lg:flex">
        <div style={{ width: leftWidth }} className="shrink-0 overflow-hidden">
          <ConfigurePane
            agents={agents}
            activeAgentConfig={activeAgentQuery.data}
            providers={providers}
            tools={tools}
            onSelectAgent={(name) => void handleSelectAgent(name)}
          />
        </div>

        <div
          role="separator"
          aria-orientation="vertical"
          aria-label="Resize configure pane"
          tabIndex={0}
          onMouseDown={startDragLeft}
          onKeyDown={(e) => {
            if (e.key === "ArrowLeft") setLeftWidth((w) => Math.max(240, w - 16));
            if (e.key === "ArrowRight") setLeftWidth((w) => Math.min(460, w + 16));
          }}
          className="w-1 shrink-0 cursor-col-resize bg-[var(--border-hairline)] transition-colors hover:bg-[var(--accent)]"
        />

        <div className="min-w-0 flex-1 overflow-hidden">
          <ConversationPane
            sessions={sessions}
            onSendPrompt={(p) => void handleSendPrompt(p)}
            onStopStream={handleStopStream}
            onCreateSession={() => void handleCreateSession()}
            onSelectSession={(id) => void handleSelectSession(id)}
            onDeleteSession={(id) => void handleDeleteSession(id)}
          />
        </div>

        <div
          role="separator"
          aria-orientation="vertical"
          aria-label="Resize inspector pane"
          tabIndex={0}
          onMouseDown={startDragRight}
          onKeyDown={(e) => {
            if (e.key === "ArrowLeft") setRightWidth((w) => Math.min(480, w + 16));
            if (e.key === "ArrowRight") setRightWidth((w) => Math.max(250, w - 16));
          }}
          className="w-1 shrink-0 cursor-col-resize bg-[var(--border-hairline)] transition-colors hover:bg-[var(--accent)]"
        />

        <div style={{ width: rightWidth }} className="shrink-0 overflow-hidden">
          <InspectorPane />
        </div>
      </main>

      {/* Narrow Screen Tabbed Layout */}
      <main className="flex min-h-0 flex-1 flex-col lg:hidden">
        <Tabs
          value={mobileTab}
          onValueChange={(v) => setMobileTab(v as MobilePaneTab)}
          className="flex min-h-0 flex-1 flex-col"
        >
          <TabsList className="shrink-0">
            <TabsTrigger value="configure">Configure</TabsTrigger>
            <TabsTrigger value="conversation">Conversation</TabsTrigger>
            <TabsTrigger value="inspector">Inspector</TabsTrigger>
          </TabsList>
          <TabsContent value="configure" className="min-h-0 flex-1 overflow-hidden">
            <ConfigurePane
              agents={agents}
              activeAgentConfig={activeAgentQuery.data}
              providers={providers}
              tools={tools}
              onSelectAgent={(name) => void handleSelectAgent(name)}
            />
          </TabsContent>
          <TabsContent value="conversation" className="min-h-0 flex-1 overflow-hidden">
            <ConversationPane
              sessions={sessions}
              onSendPrompt={(p) => void handleSendPrompt(p)}
              onStopStream={handleStopStream}
              onCreateSession={() => void handleCreateSession()}
              onSelectSession={(id) => void handleSelectSession(id)}
              onDeleteSession={(id) => void handleDeleteSession(id)}
            />
          </TabsContent>
          <TabsContent value="inspector" className="min-h-0 flex-1 overflow-hidden">
            <InspectorPane />
          </TabsContent>
        </Tabs>
      </main>

      <SettingsDialog />
      <ToolBrowserDialog tools={tools} />
      <CommandPalette
        agents={agents}
        onSelectAgent={(name) => void handleSelectAgent(name)}
        onNewSession={() => void handleCreateSession()}
        onStopStream={handleStopStream}
      />
    </div>
  );
}
