import { ApiError, mapHttpError } from "./errors";
import type {
  AgentConfig,
  AgentSummary,
  ProviderSummary,
  SessionResponse,
  SessionSummaryResponse,
  ToolSummary,
} from "./types";

export interface ApiClientConfig {
  baseUrl: string;
  serverApiKey?: string;
}

function normalizeBaseUrl(baseUrl: string): string {
  return baseUrl.trim().replace(/\/+$/, "");
}

function buildHeaders(serverApiKey?: string, includeJson = false): Record<string, string> {
  const headers: Record<string, string> = {};
  if (includeJson) {
    headers["Content-Type"] = "application/json";
  }
  if (serverApiKey && serverApiKey.trim()) {
    headers["X-API-Key"] = serverApiKey.trim();
  }
  return headers;
}

async function requestJson<T>(
  cfg: ApiClientConfig,
  path: string,
  init: RequestInit = {},
): Promise<T> {
  const url = `${normalizeBaseUrl(cfg.baseUrl)}${path}`;
  let response: Response;
  try {
    response = await fetch(url, init);
  } catch {
    throw new ApiError(0, `Unable to reach backend at ${normalizeBaseUrl(cfg.baseUrl)}`);
  }

  if (!response.ok) {
    let body: unknown = null;
    try {
      body = await response.json();
    } catch {
      body = null;
    }
    throw mapHttpError(response.status, body);
  }

  if (response.status === 204) {
    return undefined as T;
  }

  return (await response.json()) as T;
}

export async function fetchAgents(cfg: ApiClientConfig): Promise<AgentSummary[]> {
  return requestJson<AgentSummary[]>(cfg, "/agents", {
    headers: buildHeaders(cfg.serverApiKey),
  });
}

export async function fetchAgentConfig(
  cfg: ApiClientConfig,
  name: string,
): Promise<AgentConfig> {
  return requestJson<AgentConfig>(cfg, `/agents/${encodeURIComponent(name)}`, {
    headers: buildHeaders(cfg.serverApiKey),
  });
}

export async function fetchTools(cfg: ApiClientConfig): Promise<ToolSummary[]> {
  return requestJson<ToolSummary[]>(cfg, "/tools", {
    headers: buildHeaders(cfg.serverApiKey),
  });
}

export async function fetchProviders(cfg: ApiClientConfig): Promise<ProviderSummary[]> {
  return requestJson<ProviderSummary[]>(cfg, "/providers", {
    headers: buildHeaders(cfg.serverApiKey),
  });
}

export async function fetchSessions(
  cfg: ApiClientConfig,
  agent?: string,
): Promise<SessionSummaryResponse[]> {
  const query = agent ? `?agent=${encodeURIComponent(agent)}` : "";
  return requestJson<SessionSummaryResponse[]>(cfg, `/sessions${query}`, {
    headers: buildHeaders(cfg.serverApiKey),
  });
}

export async function fetchSession(
  cfg: ApiClientConfig,
  sessionId: string,
): Promise<SessionResponse> {
  return requestJson<SessionResponse>(cfg, `/sessions/${encodeURIComponent(sessionId)}`, {
    headers: buildHeaders(cfg.serverApiKey),
  });
}

export async function createSession(
  cfg: ApiClientConfig,
  agent: string,
): Promise<SessionResponse> {
  return requestJson<SessionResponse>(cfg, "/sessions", {
    method: "POST",
    headers: buildHeaders(cfg.serverApiKey, true),
    body: JSON.stringify({ agent, metadata: { source: "playground" } }),
  });
}

export async function deleteSession(
  cfg: ApiClientConfig,
  sessionId: string,
): Promise<void> {
  const url = `${normalizeBaseUrl(cfg.baseUrl)}/sessions/${encodeURIComponent(sessionId)}`;
  let response: Response;
  try {
    response = await fetch(url, {
      method: "DELETE",
      headers: buildHeaders(cfg.serverApiKey),
    });
  } catch {
    throw new ApiError(0, `Unable to reach backend at ${normalizeBaseUrl(cfg.baseUrl)}`);
  }

  if (!response.ok) {
    let body: unknown = null;
    try {
      body = await response.json();
    } catch {
      body = null;
    }
    throw mapHttpError(response.status, body);
  }
}
