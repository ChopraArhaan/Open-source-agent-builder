import { create } from "zustand";
import type { FieldErrorMap } from "../lib/errors";
import { reduceStreamEvent } from "../lib/sse";
import type {
  AgentConfig,
  ConversationTurn,
  ExecutionTrace,
  SessionResponse,
} from "../lib/types";

export interface ConfigureDraft {
  provider: string;
  model: string;
  temperature: number;
  max_tokens: number | null;
  max_iterations: number;
  timeout_seconds: number;
  max_repeats: number;
  system_prompt: string;
  tools: string[];
}

export type MobilePaneTab = "configure" | "conversation" | "inspector";

export interface PlaygroundState {
  selectedAgentName: string | null;
  draft: ConfigureDraft | null;
  activeSessionId: string | null;
  turns: ConversationTurn[];
  activeTrace: ExecutionTrace | null;
  isStreaming: boolean;
  bannerError: string | null;
  fieldErrors: FieldErrorMap;
  mobileTab: MobilePaneTab;
  settingsOpen: boolean;
  commandPaletteOpen: boolean;
  toolBrowserOpen: boolean;

  selectAgent: (config: AgentConfig) => void;
  updateDraft: (patch: Partial<ConfigureDraft>) => void;
  resetDraftToAgent: (config: AgentConfig) => void;
  setActiveSession: (session: SessionResponse | null) => void;
  startTurn: (turnId: string, prompt: string) => void;
  applyStreamEvent: (turnId: string, eventName: string, rawData: string) => void;
  markTurnCancelled: (turnId: string) => void;
  markTurnError: (turnId: string, message: string, fieldErrors?: FieldErrorMap) => void;
  setStreaming: (streaming: boolean) => void;
  setBannerError: (error: string | null, fieldErrors?: FieldErrorMap) => void;
  setMobileTab: (tab: MobilePaneTab) => void;
  setSettingsOpen: (open: boolean) => void;
  setCommandPaletteOpen: (open: boolean) => void;
  setToolBrowserOpen: (open: boolean) => void;
  clearConversation: () => void;
}

export function draftFromAgentConfig(config: AgentConfig): ConfigureDraft {
  return {
    provider: config.llm.provider,
    model: config.llm.model,
    temperature: config.llm.temperature,
    max_tokens: config.llm.max_tokens,
    max_iterations: config.execution.max_iterations,
    timeout_seconds: config.execution.timeout_seconds,
    max_repeats: config.execution.max_repeats,
    system_prompt: config.system_prompt,
    tools: [...config.tools],
  };
}

export const usePlaygroundStore = create<PlaygroundState>((set) => ({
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

  selectAgent: (config) =>
    set({
      selectedAgentName: config.name,
      draft: draftFromAgentConfig(config),
      activeSessionId: null,
      turns: [],
      activeTrace: null,
      bannerError: null,
      fieldErrors: {},
    }),

  updateDraft: (patch) =>
    set((state) => ({
      draft: state.draft ? { ...state.draft, ...patch } : null,
      fieldErrors: {},
      bannerError: null,
    })),

  resetDraftToAgent: (config) =>
    set({
      draft: draftFromAgentConfig(config),
      fieldErrors: {},
      bannerError: null,
    }),

  setActiveSession: (session) => {
    if (!session) {
      set({
        activeSessionId: null,
        turns: [],
        activeTrace: null,
        bannerError: null,
      });
      return;
    }

    const hydratedTurns: ConversationTurn[] = [];
    for (let i = 0; i < session.messages.length; i += 1) {
      const msg = session.messages[i];
      if (msg.role === "user") {
        const nextMsg = session.messages[i + 1];
        const assistantContent =
          i + 1 < session.messages.length && nextMsg.role === "assistant"
            ? nextMsg.content
            : null;
        if (assistantContent !== null) {
          i += 1;
        }
        hydratedTurns.push({
          id: `hist-${String(msg.seq)}`,
          prompt: msg.content,
          blocks: [],
          finalAnswer: assistantContent,
          errorText: null,
          status: "done",
        });
      }
    }

    set({
      activeSessionId: session.session_id,
      turns: hydratedTurns,
      activeTrace: null,
      bannerError: null,
    });
  },

  startTurn: (turnId, prompt) =>
    set((state) => ({
      isStreaming: true,
      bannerError: null,
      fieldErrors: {},
      activeTrace: null,
      turns: [
        ...state.turns,
        {
          id: turnId,
          prompt,
          blocks: [],
          finalAnswer: null,
          errorText: null,
          status: "streaming",
        },
      ],
    })),

  applyStreamEvent: (turnId, eventName, rawData) =>
    set((state) => {
      let nextTrace = state.activeTrace;
      const nextTurns = state.turns.map((turn) => {
        if (turn.id !== turnId) return turn;
        const reduced = reduceStreamEvent(turn, eventName, rawData);
        if (reduced.trace) {
          nextTrace = reduced.trace;
        }
        return reduced.turn;
      });
      return { turns: nextTurns, activeTrace: nextTrace };
    }),

  markTurnCancelled: (turnId) =>
    set((state) => ({
      isStreaming: false,
      turns: state.turns.map((t) =>
        t.id === turnId && t.status === "streaming" ? { ...t, status: "cancelled" } : t,
      ),
    })),

  markTurnError: (turnId, message, fieldErrors = {}) =>
    set((state) => ({
      isStreaming: false,
      bannerError: message,
      fieldErrors,
      turns: state.turns.map((t) =>
        t.id === turnId ? { ...t, status: "error", errorText: message } : t,
      ),
    })),

  setStreaming: (isStreaming) => set({ isStreaming }),

  setBannerError: (bannerError, fieldErrors = {}) =>
    set({ bannerError, fieldErrors }),

  setMobileTab: (mobileTab) => set({ mobileTab }),
  setSettingsOpen: (settingsOpen) => set({ settingsOpen }),
  setCommandPaletteOpen: (commandPaletteOpen) => set({ commandPaletteOpen }),
  setToolBrowserOpen: (toolBrowserOpen) => set({ toolBrowserOpen }),

  clearConversation: () =>
    set({
      activeSessionId: null,
      turns: [],
      activeTrace: null,
      bannerError: null,
    }),
}));
