# Document Workspace

A second interface for the Research Agent: a chat panel on one side, and in the centre a
document that the agent and the person both edit. The agent never overwrites the document.
Its edits arrive as suggestions (green for added text, red struck-through for removed text),
and the person accepts or rejects each one.

Status: **first slice**, built December 2026. It runs beside the Gradio interface, which
stays available at `/legacy`. The plan for the rest is at the end of this page.

## Running it

```bash
uv run python -m research_agent.main --mode workspace          # real agent, http://localhost:7870
uv run python -m research_agent.main --mode workspace --demo   # scripted agent, loads no models
```

`--demo` is for trying the interface and for tests. The scripted agent follows a few fixed
rules: `replace "x" with "y"`, `delete the last paragraph`, tighten a selected passage, and
otherwise draft a placeholder section.

There is no login. The server binds to `127.0.0.1` unless `--host` says otherwise, and it
refuses writes that come from another site's page.

## What the first slice does

- **Layout** — chat panel left or right (the arrows button in the chat header mirrors it, and
  the choice is remembered), centre tabs for **Document** and **Graph**.
- **Edit document** (default) — the message is an instruction about the document. The agent
  sees the document as numbered blocks plus up to four passages from the knowledge base, and
  answers with edits that appear as suggestions.
- **Ask a question** — the existing research pipeline answers in the chat with its sources.
  **Add to document** puts the answer into the document as a suggestion.
- **Selection** — select a passage and the next message is about it. The selection stays
  highlighted while typing in the chat box.
- **Accept / reject** — ✓ and ✕ beside each suggestion, or *Accept all* / *Reject all*.
  Accepting or rejecting is one undo step.
- **Undo** — Ctrl+Z and the toolbar undo the person's own edits. A suggestion arriving does
  not enter the undo history, so undo never removes a pending suggestion by accident.
- **Stale edits are skipped** — if the person edits a passage while the agent is still writing
  a change to it, that change is dropped and the chat says so.
- **A newer proposal replaces an older one** on the same passage.
- **Autosave** — the document, its title, pending suggestions and the chat history are stored
  in `data/workspace.sqlite` and survive a reload.

## How it is built

```
src/research_agent/web/
├── app.py        FastAPI routes: page, autosave, chat turn + event stream, graph, /legacy mount
├── bridge.py     AgentBridge (real agent), DemoBridge (scripted), edit format + parser
├── store.py      SQLite: documents, messages
├── render.py     Markdown → HTML with raw HTML escaped
├── templates/    Jinja2 page and chat partials
└── static/       workspace.css, vendor/ (built editor bundle, htmx, htmx SSE extension)
frontend/         Editor source (TipTap) and the esbuild script that writes static/vendor/
```

**A chat turn.** The form posts with htmx. Before it goes, the editor attaches the document
as numbered Markdown blocks and remembers exactly what it sent. The server answers with the
chat bubbles; the agent bubble opens a server-sent-event stream that carries status lines and
then the final reply. Edit operations ride along in the final reply as a `data-ops` attribute
and the editor applies them.

**The edit format.** The model answers in tags rather than JSON, because Markdown inside JSON
strings is where smaller models slip:

```
<reply>Shortened the second paragraph.</reply>
<replace block="2">new Markdown for block 2</replace>
<insert after="3">Markdown for new blocks</insert>
<delete block="5"/>
```

`parse_edit_response` drops edits that point outside the document and second edits to the same
block.

**Suggestions** (`frontend/src/suggestions.js`). A suggestion is a pair of marks sharing an id:
`deletion` on text to remove, `insertion` on text to add. For a replaced paragraph or heading
only the changed span is marked, widened to whole words. Lists and quotes with the same number
of items are compared item by item. Because the marks live in the document, pending suggestions
are saved and reloaded like any other content.

**Positions.** Block numbers refer to the document as it was when the message was sent. Every
later change is folded into a position mapping, so an edit lands on the right block even if
text was added above it, and is skipped if its block changed.

### Rebuilding the editor bundle

The built bundle is committed, so running the workspace needs no Node. After changing anything
in `frontend/src/`:

```bash
cd frontend && npm install && npm run build     # or: npm run watch
```

### Tests

```bash
uv run pytest tests/test_workspace_web.py                         # backend, runs in CI
uv run --with playwright pytest tests/e2e -m slow                 # browser: real clicks and typing
```

The browser tests need a Playwright Chromium (`playwright install chromium`), or
`PLAYWRIGHT_CHROMIUM_EXECUTABLE` pointing at one. They are skipped when Playwright is absent.

## Known limits of the first slice

- One document. No list, no "new document".
- No version history beyond undo in the open page.
- A changed paragraph shows one marked span, from the first changed word to the last, even
  when the changes are two small ones far apart.
- A list or quote whose number of items changes is shown as replaced whole.
- Content with no text of its own (a horizontal rule) cannot be marked as pending.
- Edit turns read at most four knowledge-base passages and do no external search.
- Replies are not streamed word by word; the chat shows status lines, then the full reply.
- The Graph tab is view-only: the node action buttons are not wired to the new shell.
- The Edit / Ask switch is manual.

## Plan

The direction: the workspace becomes the interface, and Gradio is retired once its tabs have
moved over.

### Stage 1 — make the document a real working surface

1. **Several documents** — list, new, rename, delete, one URL per document.
2. **Version history** — a snapshot before every agent turn and on demand; view and restore.
3. **Finer suggestions** — several separate changes inside one paragraph; item-level changes
   when a list grows or shrinks.
4. **Streaming** — replies and drafts appear as they are written. Needs streaming in the model
   wrappers (`models/llm_utils.py`); the agent currently returns whole answers.
5. **Export** — Markdown and Word, plus copy as Markdown.
6. **Resizable panes** and keyboard shortcuts for accept / reject / next suggestion.

### Stage 2 — tie the document to the knowledge base

This is what makes it a research tool rather than a generic editor.

7. **Citations as objects** — a citation in the text is a chip linked to a paper in the
   knowledge base: hover for details, click to find it in the graph, reference list generated
   at the end.
8. **Edit turns use the full pipeline** — local search with reranking and external search, and
   each suggestion shows which sources fed it. "Find a source for this" on a selected claim.
9. **Graph and document talk to each other** — from a paper node: cite it, or summarise it into
   the document. The graph highlights what the document cites.
10. **Margin comments** — the agent can flag a passage ("this needs a source") without changing it.
11. **One composer** — the agent decides whether a message is a question or an edit.

### Stage 3 — retire Gradio

12. **Move the remaining tabs** to htmx panels, most used first: Knowledge Base (upload, list,
    delete), settings (model and provider, API keys), Researcher Lookup, Citation Explorer,
    Concepts, Data Analysis.
13. **Make the workspace the default mode**, remove `/legacy`, drop the Gradio dependency.

### Decisions needed before stage 2

- **The six open pull requests (#21–#26)** predate this work and change both the agent and
  `ui/app.py`. Native Claude tool use (#26, #22) matters here: with tool calling, edits can be
  tool calls instead of tagged text. The parts that only touch the Gradio UI lose their value
  once Gradio is retired.
- **Where edits come from** — keep the tagged-text format for every provider, or use native
  tool calling where the provider supports it and keep tags as the fallback.
- **Who it is for** — single user on one machine (today), or shared. Sharing needs login and
  changes how documents are stored.
