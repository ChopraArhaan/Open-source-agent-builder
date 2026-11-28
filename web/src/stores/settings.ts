import { create } from "zustand";

export type ThemeMode = "dark" | "light";

const STORAGE_THEME_KEY = "agent_builder_theme";
const STORAGE_API_BASE_KEY = "agent_builder_api_base";
const STORAGE_REMEMBER_LLM_KEY = "agent_builder_remember_llm_key";
const STORAGE_LLM_KEY = "agent_builder_llm_api_key";

function getInitialTheme(): ThemeMode {
  if (typeof window === "undefined") {
    return "dark";
  }
  const saved = window.localStorage.getItem(STORAGE_THEME_KEY);
  if (saved === "light" || saved === "dark") {
    return saved;
  }
  if (typeof window.matchMedia === "function") {
    return window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
  }
  return "dark";
}

function getInitialApiBase(): string {
  const rawEnv = import.meta.env.VITE_API_BASE;
  const envDefault =
    typeof rawEnv === "string" && rawEnv.trim().length > 0
      ? rawEnv.trim()
      : "http://localhost:8000/api/v1";

  if (typeof window === "undefined") {
    return envDefault;
  }
  return window.localStorage.getItem(STORAGE_API_BASE_KEY) || envDefault;
}

function getInitialRememberLlmKey(): boolean {
  if (typeof window === "undefined") {
    return false;
  }
  return window.localStorage.getItem(STORAGE_REMEMBER_LLM_KEY) === "true";
}

function getInitialLlmKey(remember: boolean): string {
  if (!remember || typeof window === "undefined") {
    return "";
  }
  return window.localStorage.getItem(STORAGE_LLM_KEY) || "";
}

export function applyThemeToDom(theme: ThemeMode): void {
  if (typeof document !== "undefined") {
    document.documentElement.setAttribute("data-theme", theme);
  }
}

export interface SettingsState {
  theme: ThemeMode;
  apiBase: string;
  serverApiKey: string;
  rememberLlmKey: boolean;
  llmApiKey: string;
  setTheme: (theme: ThemeMode) => void;
  toggleTheme: () => void;
  setApiBase: (base: string) => void;
  setServerApiKey: (key: string) => void;
  setRememberLlmKey: (remember: boolean) => void;
  setLlmApiKey: (key: string) => void;
}

const initialRemember = getInitialRememberLlmKey();

export const useSettingsStore = create<SettingsState>((set, get) => ({
  theme: getInitialTheme(),
  apiBase: getInitialApiBase(),
  serverApiKey: "",
  rememberLlmKey: initialRemember,
  llmApiKey: getInitialLlmKey(initialRemember),

  setTheme: (theme) => {
    applyThemeToDom(theme);
    if (typeof window !== "undefined") {
      window.localStorage.setItem(STORAGE_THEME_KEY, theme);
    }
    set({ theme });
  },

  toggleTheme: () => {
    const next: ThemeMode = get().theme === "dark" ? "light" : "dark";
    get().setTheme(next);
  },

  setApiBase: (apiBase) => {
    if (typeof window !== "undefined") {
      window.localStorage.setItem(STORAGE_API_BASE_KEY, apiBase);
    }
    set({ apiBase });
  },

  setServerApiKey: (serverApiKey) => {
    set({ serverApiKey });
  },

  setRememberLlmKey: (rememberLlmKey) => {
    if (typeof window !== "undefined") {
      window.localStorage.setItem(STORAGE_REMEMBER_LLM_KEY, String(rememberLlmKey));
      if (rememberLlmKey) {
        const currentKey = get().llmApiKey;
        if (currentKey) {
          window.localStorage.setItem(STORAGE_LLM_KEY, currentKey);
        }
      } else {
        window.localStorage.removeItem(STORAGE_LLM_KEY);
      }
    }
    set({ rememberLlmKey });
  },

  setLlmApiKey: (llmApiKey) => {
    if (typeof window !== "undefined") {
      if (get().rememberLlmKey && llmApiKey) {
        window.localStorage.setItem(STORAGE_LLM_KEY, llmApiKey);
      } else {
        window.localStorage.removeItem(STORAGE_LLM_KEY);
      }
    }
    set({ llmApiKey });
  },
}));
