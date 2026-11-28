# Open Source Agent Builder — Web Playground

An OpenAI-Playground-style workspace for configuring declarative agents, streaming ReAct execution over SSE, inspecting traces, and exporting modified `agent.yaml` configs.

## Features

- **Configure Pane**: Select discovered agents, override provider/model, temperature, max tokens, execution caps (`max_iterations`, `timeout_seconds`, `max_repeats`), system prompt, and enabled tools. Copy overrides directly as `agent.yaml`.
- **Conversation Pane**: Live SSE streaming of `thought`, `tool_call`, `observation`, `final`, and `error` events, with mid-stream abort (`Stop`), session creation/resume/deletion, and Markdown rendering.
- **Inspector Pane**: Displays the final `ExecutionTrace` (status, duration, step & tool call counts, token usage, per-tool breakdown, and step timeline) with JSON export.
- **BYO API Keys**: Configure `X-API-Key` (session-only in memory) and `X-LLM-API-Key` (memory by default, opt-in `localStorage` persistence). Keys are always sent in HTTP headers and never in query strings.
- **Command Palette (`Ctrl+K` / `Cmd+K`)**: Switch agents, create sessions, toggle dark/light theme, open tool schemas, or open settings from the keyboard.

## Quick Start

### 1. Offline Smoke Mode (no API keys required)

Start the deterministic smoke backend on port `8000`:

```bash
python scripts/smoke_server.py --port 8000
```

Then start the Vite dev server in `web/`:

```bash
cd web
npm install
npm run dev
```

Open `http://localhost:5173`. Use Settings (`http://localhost:8000/api/v1`) to point at a custom backend URL if needed.

### 2. Real Backend Mode

Run the main FastAPI server with CORS enabled for the dev origin (`http://localhost:5173`):

```bash
AGENT_BUILDER_CORS_ORIGINS=http://localhost:5173 uvicorn agent_builder.api.app:create_app --factory --port 8000
```

## Scripts

Run from `web/`:

| Script | Description |
|---|---|
| `npm run dev` | Start Vite dev server on `http://localhost:5173` |
| `npm run build` | Type-check (`tsc -b`) and build production bundle to `dist/` |
| `npm run preview` | Serve production build locally |
| `npm run typecheck` | Run `tsc --noEmit` |
| `npm run lint` | Run ESLint with strict TypeScript rules |
| `npm test` | Run Vitest unit tests |
| `npm run test:coverage` | Run Vitest with V8 coverage on `src/lib` and `src/stores` |
| `npm run test:e2e` | Run Playwright E2E tests against `scripts/smoke_server.py` |
