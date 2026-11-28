import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError } from "./errors";
import {
  createSession,
  deleteSession,
  fetchAgentConfig,
  fetchAgents,
  fetchProviders,
  fetchSession,
  fetchSessions,
  fetchTools,
} from "./api";

describe("api client", () => {
  const originalFetch = globalThis.fetch;

  afterEach(() => {
    globalThis.fetch = originalFetch;
    vi.restoreAllMocks();
  });

  it("fetches agents, agent config, tools, providers, and sessions with X-API-Key header", async () => {
    const fetchMock = vi.fn(() =>
      Promise.resolve({
        ok: true,
        status: 200,
        json: () => Promise.resolve([]),
      } as unknown as Response),
    );
    globalThis.fetch = fetchMock;

    const cfg = { baseUrl: "http://localhost:8011/", serverApiKey: "srv-key" };
    await fetchAgents(cfg);
    await fetchAgentConfig(cfg, "demo");
    await fetchTools(cfg);
    await fetchProviders(cfg);
    await fetchSessions(cfg, "demo");
    await fetchSession(cfg, "sess-1");
    await createSession(cfg, "demo");

    expect(fetchMock).toHaveBeenCalledTimes(7);
    const [firstUrl, firstInit] = fetchMock.mock.calls[0] as unknown as [
      string,
      { headers: Record<string, string> },
    ];
    expect(firstUrl).toBe("http://localhost:8011/agents");
    expect(firstInit.headers["X-API-Key"]).toBe("srv-key");

    const [sessionsUrl] = fetchMock.mock.calls[4] as unknown as [string];
    expect(sessionsUrl).toBe("http://localhost:8011/sessions?agent=demo");
  });

  it("deletes session and maps errors", async () => {
    globalThis.fetch = vi.fn(() =>
      Promise.resolve({ ok: true, status: 204 } as unknown as Response),
    );
    await expect(deleteSession({ baseUrl: "http://localhost:8011" }, "s1")).resolves.toBeUndefined();

    globalThis.fetch = vi.fn(() =>
      Promise.resolve({
        ok: false,
        status: 404,
        json: () => Promise.resolve({ detail: "Session not found" }),
      } as unknown as Response),
    );
    await expect(fetchSession({ baseUrl: "http://localhost:8011" }, "missing")).rejects.toMatchObject({
      status: 404,
      message: "Session not found",
    });

    globalThis.fetch = vi.fn(() => Promise.reject(new TypeError("Failed to fetch")));
    await expect(fetchAgents({ baseUrl: "http://localhost:8011" })).rejects.toBeInstanceOf(ApiError);
  });
});
