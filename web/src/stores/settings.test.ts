import { beforeEach, describe, expect, it } from "vitest";
import { applyThemeToDom, useSettingsStore } from "./settings";

describe("useSettingsStore", () => {
  beforeEach(() => {
    window.localStorage.clear();
    useSettingsStore.setState({
      theme: "dark",
      apiBase: "http://localhost:8000/api/v1",
      serverApiKey: "",
      rememberLlmKey: false,
      llmApiKey: "",
    });
  });

  it("toggles theme and updates DOM data-theme attribute", () => {
    applyThemeToDom("dark");
    expect(document.documentElement.getAttribute("data-theme")).toBe("dark");

    useSettingsStore.getState().toggleTheme();
    expect(useSettingsStore.getState().theme).toBe("light");
    expect(document.documentElement.getAttribute("data-theme")).toBe("light");
    expect(window.localStorage.getItem("agent_builder_theme")).toBe("light");
  });

  it("keeps serverApiKey and unremembered llmApiKey out of localStorage", () => {
    useSettingsStore.getState().setServerApiKey("server-secret");
    useSettingsStore.getState().setLlmApiKey("llm-secret");

    expect(useSettingsStore.getState().serverApiKey).toBe("server-secret");
    expect(useSettingsStore.getState().llmApiKey).toBe("llm-secret");
    expect(window.localStorage.getItem("agent_builder_llm_api_key")).toBeNull();
    expect(JSON.stringify(window.localStorage)).not.toContain("server-secret");
  });

  it("persists llmApiKey only while rememberLlmKey is enabled and removes it when disabled", () => {
    useSettingsStore.getState().setRememberLlmKey(true);
    useSettingsStore.getState().setLlmApiKey("sk-test-123");
    expect(window.localStorage.getItem("agent_builder_llm_api_key")).toBe("sk-test-123");

    useSettingsStore.getState().setRememberLlmKey(false);
    expect(window.localStorage.getItem("agent_builder_llm_api_key")).toBeNull();
    expect(useSettingsStore.getState().llmApiKey).toBe("sk-test-123");
  });

  it("persists apiBase", () => {
    useSettingsStore.getState().setApiBase("http://localhost:8011");
    expect(useSettingsStore.getState().apiBase).toBe("http://localhost:8011");
    expect(window.localStorage.getItem("agent_builder_api_base")).toBe("http://localhost:8011");
  });
});
