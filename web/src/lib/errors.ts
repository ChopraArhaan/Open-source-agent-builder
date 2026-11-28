export interface FieldErrorMap {
  [field: string]: string;
}

export class ApiError extends Error {
  readonly status: number;
  readonly fieldErrors: FieldErrorMap;

  constructor(status: number, message: string, fieldErrors: FieldErrorMap = {}) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.fieldErrors = fieldErrors;
  }
}

interface PydanticDetailItem {
  loc?: unknown[];
  msg?: string;
}

function extractFastApiDetail(body: unknown): {
  summary: string;
  fieldErrors: FieldErrorMap;
} {
  if (!body || typeof body !== "object") {
    return { summary: "Request failed", fieldErrors: {} };
  }
  const record = body as Record<string, unknown>;
  const detail = record.detail;

  if (typeof detail === "string") {
    const fieldErrors: FieldErrorMap = {};
    const lower = detail.toLowerCase();
    if (lower.includes("max_iterations")) fieldErrors.max_iterations = detail;
    if (lower.includes("timeout_seconds")) fieldErrors.timeout_seconds = detail;
    if (lower.includes("max_tokens")) fieldErrors.max_tokens = detail;
    if (lower.includes("system_prompt")) fieldErrors.system_prompt = detail;
    if (lower.includes("tool")) fieldErrors.tools = detail;
    return { summary: detail, fieldErrors };
  }

  if (Array.isArray(detail)) {
    const fieldErrors: FieldErrorMap = {};
    const messages: string[] = [];
    for (const item of detail) {
      if (item && typeof item === "object") {
        const parsed = item as PydanticDetailItem;
        const loc = Array.isArray(parsed.loc) ? parsed.loc.map(String) : [];
        const field = loc[loc.length - 1] ?? "request";
        const msg = typeof parsed.msg === "string" ? parsed.msg : "Invalid value";
        fieldErrors[field] = msg;
        messages.push(`${field}: ${msg}`);
      }
    }
    return {
      summary: messages.length > 0 ? messages.join("; ") : "Validation error",
      fieldErrors,
    };
  }

  return { summary: "Request failed", fieldErrors: {} };
}

export function mapHttpError(status: number, body: unknown): ApiError {
  const { summary, fieldErrors } = extractFastApiDetail(body);

  if (status === 401) {
    const msg =
      summary && summary !== "Request failed"
        ? `Authentication required or key invalid: ${summary}`
        : "API key missing or invalid. Open Settings to configure your key.";
    return new ApiError(status, msg, fieldErrors);
  }
  if (status === 404) {
    return new ApiError(
      status,
      summary !== "Request failed" ? summary : "Requested agent or session was not found.",
      fieldErrors,
    );
  }
  if (status === 409) {
    return new ApiError(
      status,
      summary !== "Request failed"
        ? summary
        : "This session belongs to a different agent.",
      fieldErrors,
    );
  }
  if (status === 422) {
    return new ApiError(
      status,
      summary !== "Request failed" ? summary : "Validation failed for one or more parameters.",
      fieldErrors,
    );
  }

  return new ApiError(status, summary, fieldErrors);
}
