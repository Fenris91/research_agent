"""FastAPI app for the document workspace.

Layout: a chat panel on one side (left or right), and in the centre a document
the agent and the person both edit. htmx drives the chat; the editor is a
TipTap bundle built from ``frontend/``.
"""

import asyncio
import json
import logging
import re
import socket
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from jinja2 import Environment, FileSystemLoader, select_autoescape

from research_agent.web.bridge import AgentBridge, Block, Reply
from research_agent.web.render import md_to_html
from research_agent.web.store import WorkspaceStore

logger = logging.getLogger(__name__)

WEB_DIR = Path(__file__).parent
STATIC_DIR = WEB_DIR / "static"
TURN_ID = re.compile(r"^[0-9a-f]{12}$")
MAX_BLOCKS = 5000
MAX_DOC_BYTES = 5_000_000
KEEP_TURNS = 50


class Turn:
    """One agent reply in progress: the latest HTML, pushed to every open stream."""

    def __init__(self, initial: str):
        self.latest = initial
        self.finished = False
        self._listeners: set[asyncio.Queue] = set()

    def push(self, html: str, finished: bool = False) -> None:
        self.latest = html
        self.finished = finished
        for queue in self._listeners:
            queue.put_nowait((html, finished))

    def listen(self) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue()
        self._listeners.add(queue)
        return queue

    def unlisten(self, queue: asyncio.Queue) -> None:
        self._listeners.discard(queue)


def _sse(event: str, data: str) -> str:
    lines = data.splitlines() or [""]
    return f"event: {event}\n" + "".join(f"data: {line}\n" for line in lines) + "\n"


def _parse_blocks(raw: str) -> List[Block]:
    try:
        items = json.loads(raw or "[]")
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "blocks is not valid JSON") from exc
    if not isinstance(items, list) or len(items) > MAX_BLOCKS:
        raise HTTPException(400, "blocks must be a list")
    blocks = []
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("n"), int) or not isinstance(item.get("md"), str):
            raise HTTPException(400, "each block needs a number and its markdown")
        blocks.append(Block(n=item["n"], md=item["md"]))
    return blocks


def _parse_selection(raw: str) -> Optional[Dict[str, Any]]:
    if not raw:
        return None
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "selection is not valid JSON") from exc
    if not isinstance(value, dict) or not isinstance(value.get("text"), str):
        raise HTTPException(400, "selection needs its text")
    blocks = [n for n in value.get("blocks", []) if isinstance(n, int)]
    return {"text": value["text"][:8000], "blocks": blocks}


def _graph_data(agent: Any) -> dict:
    """Graph of the knowledge base, or the built-in sample when it is empty or absent."""
    from research_agent.explorer import GraphBuilder, get_mock_graph_data

    store = getattr(agent, "vector_store", None)
    if store is not None:
        try:
            papers = store.list_papers_detailed(limit=500)
            if papers:
                builder = GraphBuilder()
                builder.build_from_kb_papers(papers)
                return builder.to_dict()
        except Exception as exc:
            logger.warning("Could not build the knowledge graph, showing sample data: %s", exc)
    return get_mock_graph_data()


def _mount_legacy(app: FastAPI, agent: Any) -> bool:
    """Serve the Gradio interface under /legacy. Returns False if it cannot be built."""
    try:
        import gradio as gr

        from research_agent.ui.app import create_app

        blocks = create_app(agent)
        gr.mount_gradio_app(
            app,
            blocks,
            path="/legacy",
            theme=getattr(blocks, "_explorer_theme", None),
            css=getattr(blocks, "_explorer_css", None),
            head=getattr(blocks, "_pwa_head", None),
            footer_links=[],
        )
        return True
    except Exception:
        logger.exception("Could not mount the classic Gradio interface at /legacy")
        return False


def create_web_app(
    agent: Any = None,
    *,
    bridge: Any = None,
    store: Optional[WorkspaceStore] = None,
    mount_legacy: bool = True,
) -> FastAPI:
    """Build the workspace app.

    Args:
        agent: ResearchAgent instance, or None.
        bridge: Object with ``ask``/``write``/``label``; defaults to ``AgentBridge(agent)``.
        store: Document store; defaults to ``./data/workspace.sqlite``.
        mount_legacy: Also serve the Gradio interface at ``/legacy``.
    """
    bridge = bridge or AgentBridge(agent)
    store = store or WorkspaceStore()
    templates = Environment(
        loader=FileSystemLoader(str(WEB_DIR / "templates")),
        autoescape=select_autoescape(["html"]),
    )
    turns: "OrderedDict[str, Turn]" = OrderedDict()
    tasks: set[asyncio.Task] = set()
    model_lock = asyncio.Lock()

    app = FastAPI(title="Research Agent Workspace", docs_url=None, redoc_url=None)
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    app.state.store = store
    app.state.bridge = bridge

    @app.middleware("http")
    async def same_origin_writes(request: Request, call_next):
        # No login on this local app, so refuse writes sent from another site's page.
        if request.method not in ("GET", "HEAD", "OPTIONS") and not request.url.path.startswith("/legacy"):
            origin = request.headers.get("origin")
            if origin and urlsplit(origin).netloc != request.headers.get("host"):
                return JSONResponse({"detail": "cross-origin request refused"}, status_code=403)
        return await call_next(request)

    def render(name: str, **context: Any) -> str:
        return templates.get_template(name).render(**context)

    def reply_context(turn: str, mode: str, reply: Reply, live: bool) -> Dict[str, Any]:
        ops = [
            {"op": op.op, "block": op.block, "html": md_to_html(op.markdown) if op.markdown else ""}
            for op in reply.ops
        ]
        return {
            "turn": turn,
            "mode": mode,
            "reply_html": md_to_html(reply.text),
            "sources": reply.sources,
            "error": reply.error,
            "ops_json": json.dumps(ops) if live and ops else "",
            "ops_count": len(ops),
            "live": live,
        }

    def stored_messages(doc_id: str) -> List[Dict[str, Any]]:
        shown = []
        for message in store.list_messages(doc_id):
            if message["role"] == "user":
                shown.append({"role": "user", "text": message["body"], "selection": message["meta"].get("selection")})
            else:
                meta = message["meta"]
                shown.append(
                    {
                        "role": "agent",
                        "turn": message["turn"],
                        "mode": message["mode"],
                        "reply_html": md_to_html(message["body"]),
                        "sources": meta.get("sources", []),
                        "error": meta.get("error", False),
                        "ops_json": "",
                        "ops_count": meta.get("ops_count", 0),
                        "live": False,
                    }
                )
        return shown

    @app.get("/", response_class=HTMLResponse)
    async def workspace() -> str:
        doc = store.latest_document()
        bundle = STATIC_DIR / "vendor" / "workspace.js"
        return render(
            "workspace.html",
            doc=doc,
            messages=stored_messages(doc["id"]),
            agent_label=bridge.label,
            legacy=app.state.legacy,
            version=int(bundle.stat().st_mtime) if bundle.exists() else 0,
        )

    async def save_doc(doc_id: str, request: Request) -> JSONResponse:
        body = await request.body()
        if len(body) > MAX_DOC_BYTES:
            raise HTTPException(413, "document too large")
        try:
            payload = json.loads(body)
            title, html = payload["title"], payload["html"]
        except (ValueError, KeyError, TypeError) as exc:
            raise HTTPException(400, "expected JSON with title and html") from exc
        if not isinstance(title, str) or not isinstance(html, str):
            raise HTTPException(400, "title and html must be strings")
        if not store.save_document(doc_id, title[:300], html):
            raise HTTPException(404, "no such document")
        return JSONResponse({"ok": True})

    app.put("/api/docs/{doc_id}")(save_doc)
    # navigator.sendBeacon can only POST; used for the last save as the page closes.
    app.post("/api/docs/{doc_id}/beacon")(save_doc)

    async def run_turn(
        turn_id: str,
        turn: Turn,
        doc_id: str,
        mode: str,
        message: str,
        blocks: List[Block],
        selection: Optional[Dict[str, Any]],
        history: List[Dict[str, str]],
    ) -> None:
        loop = asyncio.get_running_loop()

        def status(text: str) -> None:
            loop.call_soon_threadsafe(turn.push, render("partials/status.html", text=text))

        try:
            async with model_lock:
                if mode == "ask":
                    reply = await asyncio.to_thread(bridge.ask, message, history, status)
                else:
                    reply = await asyncio.to_thread(bridge.write, message, blocks, selection, history, status)
        except Exception as exc:
            logger.exception("Workspace turn %s failed", turn_id)
            reply = Reply(f"That did not work: {exc}", error=True)

        store.add_message(
            doc_id,
            turn_id,
            "agent",
            mode,
            reply.text,
            {"sources": reply.sources, "ops_count": len(reply.ops), "error": reply.error},
        )
        turn.push(render("partials/reply.html", **reply_context(turn_id, mode, reply, live=True)), finished=True)

    @app.post("/chat", response_class=HTMLResponse)
    async def chat(
        message: str = Form(...),
        turn: str = Form(...),
        doc_id: str = Form(...),
        mode: str = Form("write"),
        blocks: str = Form("[]"),
        selection: str = Form(""),
    ) -> str:
        message = message.strip()
        if not message:
            raise HTTPException(400, "empty message")
        if not TURN_ID.match(turn) or turn in turns:
            raise HTTPException(400, "bad turn id")
        if mode not in ("ask", "write"):
            raise HTTPException(400, "mode must be ask or write")
        if store.get_document(doc_id) is None:
            raise HTTPException(404, "no such document")
        parsed_blocks = _parse_blocks(blocks)
        parsed_selection = _parse_selection(selection) if mode == "write" else None

        history = [
            {"role": item["role"], "text": item["body"]} for item in store.list_messages(doc_id, limit=12)
        ]
        store.add_message(doc_id, turn, "user", mode, message, {"selection": parsed_selection})

        initial = render("partials/status.html", text="Thinking…")
        state = Turn(initial)
        turns[turn] = state
        while len(turns) > KEEP_TURNS:
            turns.popitem(last=False)

        task = asyncio.create_task(
            run_turn(turn, state, doc_id, mode, message, parsed_blocks, parsed_selection, history)
        )
        tasks.add(task)
        task.add_done_callback(tasks.discard)

        return render("partials/turn.html", turn=turn, message=message, selection=parsed_selection, initial=initial)

    @app.get("/chat/stream/{turn_id}")
    async def chat_stream(turn_id: str) -> StreamingResponse:
        state = turns.get(turn_id)

        async def events():
            if state is None:
                yield _sse("message", render("partials/status.html", text="This reply is no longer available."))
                yield _sse("done", "")
                return
            queue = state.listen()
            try:
                # Send the current state first, so a late or repeated connection catches up.
                html, finished = state.latest, state.finished
                yield _sse("message", html)
                while not finished:
                    try:
                        html, finished = await asyncio.wait_for(queue.get(), timeout=15)
                    except asyncio.TimeoutError:
                        yield ": keep-alive\n\n"
                        continue
                    yield _sse("message", html)
                yield _sse("done", "")
            finally:
                state.unlisten(queue)

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/workspace/graph", response_class=HTMLResponse)
    async def graph() -> str:
        from research_agent.explorer import ExplorerRenderer

        data = await asyncio.to_thread(_graph_data, agent)
        return ExplorerRenderer().render(data)

    app.state.legacy = _mount_legacy(app, agent) if mount_legacy else False
    return app


def _free_port(host: str, preferred: int, attempts: int = 20) -> int:
    for port in range(preferred, preferred + attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"No free port in {preferred}-{preferred + attempts - 1}")


def launch_web_app(
    agent: Any = None,
    port: int = 7870,
    host: Optional[str] = None,
    bridge: Any = None,
    mount_legacy: bool = True,
) -> None:
    """Run the workspace with uvicorn (blocks until stopped)."""
    import uvicorn

    host = host or "127.0.0.1"
    actual = _free_port(host, port)
    app = create_web_app(agent, bridge=bridge, mount_legacy=mount_legacy)
    print(f"Workspace: http://{'localhost' if host == '127.0.0.1' else host}:{actual}")
    if app.state.legacy:
        print(f"Classic interface: http://{'localhost' if host == '127.0.0.1' else host}:{actual}/legacy")
    uvicorn.run(app, host=host, port=actual, log_level="warning")
