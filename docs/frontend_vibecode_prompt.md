# Frontend Vibe-Coding Prompt

This is the prompt that describes the current frontend, `static/index.html`. The first
version came from a generic chat-UI prompt; it was then redesigned with Claude Code after I
asked for a less generic, "reading room" look. The prompt below can rebuild the current
design from scratch with Codex CLI or Claude Code.

> Build a single-file vanilla HTML/CSS/JavaScript frontend (`static/index.html`) for a
> FastAPI multi-agent research paper assistant called **PaperTrail**. No framework, no
> Node build step, no `innerHTML` of model output. FastAPI serves it at `/`.
>
> **Backend contract.** POST JSON `{query, session_id, history}` to `/api/chat`, where
> `session_id` is a `crypto.randomUUID()` per tab and `history` is the last 3
> `{question, answer}` turns from this tab (answers truncated to 1,500 characters). The
> response is `text/event-stream`; because it is a POST, read it with `fetch()` and
> `response.body.getReader()` + `TextDecoder`, not `EventSource`. Parse SSE frames named
> `status`, `trace`, `citation`, `token`, `error`, and `done`. On load, call `/api/health`
> and show a status dot with "All services ready", "Demo mode · add API keys", "API ready ·
> index required", or "Service unavailable".
>
> **Visual direction: a scholar's reading room, not a chat app.** Warm paper background
> with a faint dot grid, serif body type (Newsreader, Georgia fallback), IBM Plex Mono for
> labels and ids, vermilion accent for citations and stamps. Provider colours: OpenAI
> teal-blue, NVIDIA olive. Full light and dark palettes via CSS variables and
> `prefers-color-scheme`; respect `prefers-reduced-motion`; responsive down to phone width
> (the margin column stacks under the answer below ~920px).
>
> **Layout.**
> - **Masthead:** small status line, large "Paper*Trail*" wordmark, double rule, and a
>   "New notebook ↺" button that reloads the page (clearing history).
> - **Welcome view:** a short explanation, the four agents (Research, Data, Summary,
>   Code) with one-line descriptions of their tools, and index-card buttons with tabs
>   (Summary, Compare, Data, Live web, Code) that submit example questions.
> - **Each turn is a "folio"** in a two-column grid (answer + 300px margin):
>   - "§ n" number and the question in large italic serif with an opening quote mark.
>   - A "Read as …" line when a `context_rewrite` trace says the follow-up was rewritten.
>   - **Relay strip:** four agent "lamps" that light when the `agent_route` trace plans
>     them, each labelled with the provider from its `llm_route` trace, a "⌁web" mark
>     after an `mcp_tool_call`, and a failed state after `agent_error`.
>   - **Postmark:** a slightly rotated rubber-stamp badge with the final provider and
>     model, from the supervisor's `llm_route` (or `provider_fallback`) trace.
>   - **Answer prose:** streamed tokens with a blinking caret, rendered by a small
>     DOM-only markdown renderer (headings, lists, tables, code blocks, quotes).
>     `[chunk_id]` and `[web-N]` citations become numbered superscript chips.
>   - **Margin sidenotes:** one numbered note per `citation` event, with the paper title
>     (linked to arXiv when the URL is HTTP(S)), source id and chunk id, and an excerpt.
>     Clicking a chip highlights its note; notes never cited are dimmed, and the header
>     reads "Sources · N cited · M also retrieved".
>   - **Colophon:** agents that ran, final provider/model, "Why …" with the route reason,
>     and time to first token / total time.
>   - **Orchestration log:** a collapsible `<details>` timeline of every trace event
>     (kind, agent, provider, message, reason, duration, and a JSON view of details).
> - **Request slip** docked at the bottom: "Request slip № n", an auto-growing textarea
>   (Enter submits, Shift+Enter adds a line, 12,000-character limit), a Submit button that
>   reads "Reading…" and is disabled while streaming, and a note: "Follow-ups use the last
>   3 turns from this tab only. Nothing is stored on the server; reloading clears them."
>
> **Behaviour.** After `done`, push `{question, answer}` into the in-memory history (keep
> the last 3), stop the caret, and re-enable input. Show `error` events inline in the
> folio. Only allow HTTP(S) citation links. Keep everything inspectable: the user must
> see which agent ran, which provider was used and why, the trace, and the citations
> for every turn.
