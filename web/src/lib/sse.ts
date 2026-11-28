import { fetchEventSource } from "@microsoft/fetch-event-source";
import { ApiError, mapHttpError } from "./errors";
import type {
  ConversationTurn,
  ExecutionTrace,
  RunEvent,
  RunRequestBody,
} from "./types";

export interface StreamOutcome {
  turn: ConversationTurn;
  trace: ExecutionTrace | null;
}

class FatalStreamError extends Error {
  readonly apiError: ApiError;

  constructor(apiError: ApiError) {
    super(apiError.message);
    this.apiError = apiError;
  }
}

export function reduceStreamEvent(
  current: ConversationTurn,
  eventName: string,
  rawData: string,
): { turn: ConversationTurn; trace?: ExecutionTrace } {
  if (!rawData.trim()) {
    return { turn: current };
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(rawData);
  } catch {
    return { turn: current };
  }

  if (eventName === "trace") {
    return {
      turn: current,
      trace: parsed as ExecutionTrace,
    };
  }

  const evt = parsed as RunEvent;
  const step = evt.step ?? 1;
  const blockId = `${current.id}-${evt.type}-${String(current.blocks.length + 1)}`;

  if (evt.type === "final") {
    return {
      turn: {
        ...current,
        finalAnswer: evt.content ?? "",
        status: "done",
        blocks: [
          ...current.blocks,
          {
            id: blockId,
            kind: "final",
            step,
            content: evt.content,
            toolCall: null,
            toolResult: null,
            timestamp: evt.timestamp,
          },
        ],
      },
    };
  }

  if (evt.type === "error") {
    return {
      turn: {
        ...current,
        errorText: evt.content ?? "Agent execution failed",
        status: "error",
        blocks: [
          ...current.blocks,
          {
            id: blockId,
            kind: "error",
            step,
            content: evt.content,
            toolCall: evt.tool_call,
            toolResult: null,
            timestamp: evt.timestamp,
          },
        ],
      },
    };
  }

  return {
    turn: {
      ...current,
      blocks: [
        ...current.blocks,
        {
          id: blockId,
          kind: evt.type,
          step,
          content: evt.content,
          toolCall: evt.tool_call,
          toolResult: evt.tool_result,
          timestamp: evt.timestamp,
        },
      ],
    },
  };
}

export interface StreamRunOptions {
  baseUrl: string;
  agentName: string;
  body: RunRequestBody;
  serverApiKey?: string;
  llmApiKey?: string;
  signal: AbortSignal;
  onEvent: (eventName: string, rawData: string) => void;
}

export async function streamAgentRun(opts: StreamRunOptions): Promise<void> {
  const baseUrl = opts.baseUrl.trim().replace(/\/+$/, "");
  const url = `${baseUrl}/agents/${encodeURIComponent(opts.agentName)}/stream`;

  const headers: Record<string, string> = {
    "Content-Type": "application/json",
  };
  if (opts.serverApiKey && opts.serverApiKey.trim()) {
    headers["X-API-Key"] = opts.serverApiKey.trim();
  }
  if (opts.llmApiKey && opts.llmApiKey.trim()) {
    headers["X-LLM-API-Key"] = opts.llmApiKey.trim();
  }

  try {
    await fetchEventSource(url, {
      method: "POST",
      headers,
      body: JSON.stringify(opts.body),
      signal: opts.signal,
      openWhenHidden: true,
      async onopen(response) {
        if (response.ok) {
          return;
        }
        let body: unknown = null;
        try {
          body = await response.json();
        } catch {
          body = null;
        }
        throw new FatalStreamError(mapHttpError(response.status, body));
      },
      onmessage(msg) {
        if (msg.event) {
          opts.onEvent(msg.event, msg.data);
        }
      },
      onerror(err) {
        if (err instanceof FatalStreamError) {
          throw err;
        }
        if (err instanceof Error) {
          throw err;
        }
        throw new Error("Stream connection interrupted");
      },
    });
  } catch (err) {
    if (err instanceof FatalStreamError) {
      throw err.apiError;
    }
    if (err instanceof DOMException && err.name === "AbortError") {
      return;
    }
    if (opts.signal.aborted) {
      return;
    }
    throw err;
  }
}
