import { describe, expect, it } from "vitest";
import { ApiError, mapHttpError } from "./errors";

describe("mapHttpError", () => {
  it("maps 401 with and without detail", () => {
    const bare = mapHttpError(401, null);
    expect(bare).toBeInstanceOf(ApiError);
    expect(bare.status).toBe(401);
    expect(bare.message).toContain("Settings");

    const detailed = mapHttpError(401, { detail: "Invalid LLM API key" });
    expect(detailed.status).toBe(401);
    expect(detailed.message).toContain("Invalid LLM API key");
  });

  it("maps 404 and 409", () => {
    expect(mapHttpError(404, null).message).toContain("not found");
    expect(mapHttpError(404, { detail: "Session xyz missing" }).message).toBe("Session xyz missing");
    expect(mapHttpError(409, null).message).toContain("different agent");
    expect(mapHttpError(409, { detail: "Agent mismatch" }).message).toBe("Agent mismatch");
  });

  it("extracts field errors from string 422 details", () => {
    const err = mapHttpError(422, {
      detail: "max_iterations exceeds server cap; timeout_seconds too high; max_tokens invalid; system_prompt too long; tool not allowed",
    });
    expect(err.status).toBe(422);
    expect(err.fieldErrors.max_iterations).toBeDefined();
    expect(err.fieldErrors.timeout_seconds).toBeDefined();
    expect(err.fieldErrors.max_tokens).toBeDefined();
    expect(err.fieldErrors.system_prompt).toBeDefined();
    expect(err.fieldErrors.tools).toBeDefined();
  });

  it("extracts field errors from FastAPI Pydantic validation arrays", () => {
    const err = mapHttpError(422, {
      detail: [
        { loc: ["body", "overrides", "temperature"], msg: "Input should be <= 2" },
        { loc: ["body", "message"], msg: "String should have at least 1 character" },
      ],
    });
    expect(err.status).toBe(422);
    expect(err.fieldErrors.temperature).toBe("Input should be <= 2");
    expect(err.fieldErrors.message).toBe("String should have at least 1 character");
    expect(err.message).toContain("temperature: Input should be <= 2");
  });

  it("handles empty Pydantic array and 500 fallback", () => {
    expect(mapHttpError(422, { detail: [] }).message).toBe("Validation error");
    expect(mapHttpError(500, "boom").message).toBe("Request failed");
    expect(mapHttpError(502, { other: 1 }).message).toBe("Request failed");
  });
});
