# Open Source Agent Builder — Playground Design Brief

## 1. Product Feel & Reference Direction
The Playground is a calm, warm, precision-crafted developer workbench for running autonomous ReAct agents, tuning parameters, inspecting every reasoning step, and testing custom API keys safely. It feels like a focused instrument rather than a marketing page.

**Reference Products:**
1. **Linear** — Hairline `1px` structural borders, compact control density, keyboard-first command palette (`Cmd/Ctrl+K`), and restrained single-accent focus indicators.
2. **Vercel Dashboard** — Crisp monospace telemetry, structured execution timelines, and unambiguous status badges without decorative clutter.
3. **Raycast** — Snappy action-oriented overlays, subtle keyboard shortcut hints, and calm warm-dark surface layering.

---

## 2. Color System (CSS Variable Tokens)
Warm neutrals only—no pure `#000000` or `#FFFFFF`, no blue/purple gradients, and **one** primary accent color (warm amber-ochre).

### Dark Theme (Default)
| Token | Value | Role |
|---|---|---|
| `--bg-canvas` | `#131210` | Application background |
| `--bg-surface` | `#1A1815` | Sidebars, panes, headers |
| `--bg-elevated` | `#23201C` | Inputs, cards, modals, popovers |
| `--bg-hover` | `#2B2722` | Interactive hover surface |
| `--border-hairline` | `#2E2A24` | `1px` structural dividers |
| `--border-strong` | `#403A32` | Focused / active borders |
| `--text-primary` | `#ECE8E1` | Primary readable text |
| `--text-secondary` | `#A69F95` | Labels, metadata, secondary copy |
| `--text-muted` | `#787168` | Placeholders, subtle hints |
| `--accent` | `#D98A3C` | Primary action & active focus accent |
| `--accent-hover` | `#E59A4E` | Accent hover state |
| `--accent-subtle` | `rgba(217, 138, 60, 0.14)` | Selected pills, active focus wash |
| `--status-ok` | `#52A46D` | Success / final / ok observation |
| `--status-error` | `#DC6262` | Error / failed observation |
| `--status-warn` | `#D9A03C` | Timeout / cycle / warning |

### Light Theme
| Token | Value | Role |
|---|---|---|
| `--bg-canvas` | `#F6F3EE` | Application background |
| `--bg-surface` | `#EFEAE2` | Sidebars, panes, headers |
| `--bg-elevated` | `#FCF9F5` | Inputs, cards, modals, popovers |
| `--bg-hover` | `#E6E0D6` | Interactive hover surface |
| `--border-hairline` | `#DDD6CA` | `1px` structural dividers |
| `--border-strong` | `#C3B9AA` | Focused / active borders |
| `--text-primary` | `#1C1A17` | Primary readable text |
| `--text-secondary` | `#5E584F` | Labels, metadata, secondary copy |
| `--text-muted` | `#877F74` | Placeholders, subtle hints |
| `--accent` | `#B5651D` | Primary action & active focus accent (WCAG AA on light) |
| `--accent-hover` | `#9E5516` | Accent hover state |
| `--accent-subtle` | `rgba(181, 101, 29, 0.12)` | Selected pills, active focus wash |
| `--status-ok` | `#2A7B46` | Success / final / ok observation |
| `--status-error` | `#BA3838` | Error / failed observation |
| `--status-warn` | `#A66D12` | Timeout / cycle / warning |

Theme initialization: defaults to Dark; on first visit checks `window.matchMedia('(prefers-color-scheme: light)')` if no saved preference exists, and supports an explicit header toggle persisted in `localStorage`.

---

## 3. Typography (Self-Hosted)
All fonts are bundled locally via `@fontsource`—zero runtime CDN requests.
- **Display Headings (`--font-display`)**: `Newsreader` (serif) — used for workspace title, agent title, and empty-state heading.
- **UI & Body (`--font-sans`)**: `Plus Jakarta Sans` — clean, legible interface controls and prose.
- **Code, Traces & Telemetry (`--font-mono`)**: `JetBrains Mono` — JSON schemas, tool arguments, YAML export, latency, token counts, and sequence numbers.

---

## 4. Radii, Spacing, Shadows & Motion
- **Border Radii (exactly two)**:
  - `--radius-sm: 4px` — inputs, buttons, badges, tool chips, code blocks.
  - `--radius-md: 8px` — dialogs, command palette, structured trace/tool cards.
- **Spacing**: `4px` base grid (`4, 8, 12, 16, 24, 32`).
- **Shadows**: flat hairline borders by default; `--shadow-overlay` reserved strictly for floating modals and the command palette (`0 12px 32px rgba(0, 0, 0, 0.36)`).
- **Motion**: `--duration-fast: 120ms`, `--duration-normal: 180ms`, `cubic-bezier(0.2, 0, 0, 1)`. All transitions disabled under `@media (prefers-reduced-motion: reduce)`.

---

## 5. Layout Architecture
Desktop (`>= 1024px`) presents three resizable panes separated by `1px` draggable dividers:
1. **Left — Configure**: Agent selector, provider & free-text model input, sliders/inputs for `temperature`, `max_tokens`, `max_iterations`, `timeout_seconds`, `max_repeats` (each displaying server cap & agent default), system prompt editor, tool checklist, `Reset to defaults`, and `Copy as agent.yaml`.
2. **Center — Conversation**: Session bar (new, resume, delete), streaming turn list rendering structured blocks (collapsible `thought`, `tool_call` card, `observation` ok/error block, markdown `final` answer), and composer with `Send` / `Stop` controls.
3. **Right — Inspector**: Execution trace timeline (`step`, `duration_ms`, `status`), token usage (`"not reported"` when `null`, never `0`), per-tool call/error counts, and `Export trace JSON`.

Narrow viewports (`< 1024px`) collapse the three panes into a single-screen tabbed switcher (`Configure` | `Conversation` | `Inspector`) with zero horizontal overflow.

---

## 6. Explicit Exclusions
- No purple/blue gradients, glassmorphism, oversized drop-shadow cards, emoji icons, centered hero banners, decorative blobs, or placeholder lorem text.
- No third-party logos or proprietary fonts.
- No `dangerouslySetInnerHTML`; all model and tool output rendered as untrusted text / sanitized markdown.
