"""Tests for the document workspace: edit parsing, storage, and the HTTP routes."""

import json

import pytest
from fastapi.testclient import TestClient

from research_agent.web.app import create_web_app
from research_agent.web.bridge import (
    AgentBridge,
    Block,
    DemoBridge,
    EditOp,
    build_write_prompt,
    format_document,
    parse_edit_response,
)
from research_agent.web.render import md_to_html
from research_agent.web.store import WorkspaceStore

pytestmark = pytest.mark.unit


def _quiet(_text):
    pass


# -- parsing the model's edits ------------------------------------------------


def test_parse_reads_reply_and_edits_in_order():
    raw = """<reply>Tightened the intro and added a note.</reply>
<replace block="2">
A shorter intro.
</replace>
<insert after="3">
## Note

New paragraph.
</insert>
<delete block="1"/>"""
    reply = parse_edit_response(raw, block_count=3)
    assert reply.text == "Tightened the intro and added a note."
    assert reply.ops == [
        EditOp("replace", 2, "A shorter intro."),
        EditOp("insert_after", 3, "## Note\n\nNew paragraph."),
        EditOp("delete", 1),
    ]


def test_parse_drops_edits_outside_the_document_and_repeats():
    raw = """<reply>ok</reply>
<replace block="9">nope</replace>
<replace block="1">first</replace>
<replace block="1">second</replace>
<delete block="1"/>
<insert after="0">top</insert>
<insert after="4">past the end</insert>"""
    reply = parse_edit_response(raw, block_count=3)
    assert reply.ops == [EditOp("replace", 1, "first"), EditOp("insert_after", 0, "top")]


def test_parse_tolerates_thinking_loose_attributes_and_echoed_labels():
    raw = """<think>the user wants <replace block="1">a trap</replace></think>
<reply>Done.</reply>
<replace block=[2]>[2] Fixed text.</replace>"""
    reply = parse_edit_response(raw, block_count=2)
    assert reply.text == "Done."
    assert reply.ops == [EditOp("replace", 2, "Fixed text.")]


def test_parse_without_reply_tag_uses_the_text_outside_the_edits():
    reply = parse_edit_response('I shortened it.\n<replace block="1">Short.</replace>', block_count=1)
    assert reply.text == "I shortened it."
    assert reply.ops == [EditOp("replace", 1, "Short.")]


def test_parse_plain_answer_has_no_edits():
    reply = parse_edit_response("Nothing needs to change here.", block_count=2)
    assert reply.text == "Nothing needs to change here."
    assert reply.ops == []


def test_prompt_numbers_blocks_and_carries_selection_and_sources():
    blocks = [Block(1, "# Title"), Block(2, ""), Block(3, "Body text.")]
    assert format_document(blocks) == "[1] # Title\n\n[3] Body text."
    prompt = build_write_prompt(
        "make it sharper",
        blocks,
        {"text": "Body text.", "blocks": [3]},
        [{"role": "user", "text": "earlier request"}],
        [{"title": "Rebel Cities", "authors": "Harvey", "year": 2012, "excerpt": "The right to the city…"}],
    )
    assert "The last block is number 3." in prompt
    assert "<selection>\nBody text.\n</selection>" in prompt
    assert "Harvey, 2012, Rebel Cities" in prompt
    assert "Researcher: earlier request" in prompt
    assert prompt.rstrip().endswith("Request: make it sharper")


# -- bridges --------------------------------------------------------------------


def test_bridge_without_a_model_says_so_instead_of_editing():
    class RetrievalOnly:
        provider = "none"

    reply = AgentBridge(RetrievalOnly()).write("draft something", [], None, [], _quiet)
    assert reply.error and not reply.ops
    assert "No language model" in reply.text


def test_bridge_write_parses_what_the_model_returns():
    class FakeAgent:
        provider = "ollama"
        vector_store = None
        embedder = None

        def infer(self, prompt, max_tokens=512):
            assert "[1] Old text." in prompt
            return '<reply>Rewrote it.</reply><replace block="1">New text.</replace>'

    reply = AgentBridge(FakeAgent()).write("rewrite", [Block(1, "Old text.")], None, [], _quiet)
    assert reply.text == "Rewrote it."
    assert reply.ops == [EditOp("replace", 1, "New text.")]


def test_bridge_reports_a_model_failure():
    class FailingAgent:
        provider = "ollama"
        vector_store = None
        embedder = None

        def infer(self, prompt, max_tokens=512):
            return "Error: connection refused. Try simplifying your query or reducing output length."

    reply = AgentBridge(FailingAgent()).write("rewrite", [Block(1, "Old text.")], None, [], _quiet)
    assert reply.error and not reply.ops
    assert "connection refused" in reply.text


def test_demo_bridge_rules():
    demo = DemoBridge(delay=0)
    blocks = [Block(1, "It is very clear."), Block(2, "Second.")]

    assert demo.write('replace "clear" with "plain"', blocks, None, [], _quiet).ops == [
        EditOp("replace", 1, "It is very plain.")
    ]
    assert demo.write("delete the end", blocks, None, [], _quiet).ops == [EditOp("delete", 2)]
    assert demo.write("tighten", blocks, {"text": "It is very clear.", "blocks": [1]}, [], _quiet).ops == [
        EditOp("replace", 1, "It is clear.")
    ]
    drafted = demo.write("commons", [], None, [], _quiet).ops
    assert [(op.op, op.block) for op in drafted] == [("insert_after", 0)]
    assert drafted[0].markdown.startswith("## Commons")


# -- rendering and storage ------------------------------------------------------


def test_markdown_rendering_escapes_raw_html_and_script_links():
    html = md_to_html("**bold** <script>alert(1)</script> <img src=x onerror=alert(1)> [x](javascript:alert(1))")
    assert "<strong>bold</strong>" in html
    assert "<script" not in html and "<img" not in html
    assert 'href="javascript:' not in html


def test_store_keeps_documents_and_messages(tmp_path):
    store = WorkspaceStore(str(tmp_path / "ws.sqlite"))
    doc = store.latest_document()
    assert store.latest_document()["id"] == doc["id"]  # created once, then reused

    assert store.save_document(doc["id"], "  Notes  ", "<p>Hello</p>")
    assert not store.save_document("missing", "x", "y")
    saved = store.get_document(doc["id"])
    assert (saved["title"], saved["html"]) == ("Notes", "<p>Hello</p>")

    store.add_message(doc["id"], "t1", "user", "write", "hi", {"selection": None})
    store.add_message(doc["id"], "t1", "agent", "write", "done", {"ops_count": 2})
    messages = store.list_messages(doc["id"])
    assert [(m["role"], m["body"]) for m in messages] == [("user", "hi"), ("agent", "done")]
    assert messages[1]["meta"]["ops_count"] == 2


# -- HTTP routes ----------------------------------------------------------------


@pytest.fixture
def client(tmp_path):
    app = create_web_app(
        bridge=DemoBridge(delay=0),
        store=WorkspaceStore(str(tmp_path / "ws.sqlite")),
        mount_legacy=False,
    )
    with TestClient(app) as test_client:
        yield test_client


def _stream(client, turn):
    """Read a turn's event stream to the end; returns the last message HTML."""
    events, event, data = [], None, []
    with client.stream("GET", f"/chat/stream/{turn}") as response:
        assert response.headers["content-type"].startswith("text/event-stream")
        for line in response.iter_lines():
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: ") or line == "data:":
                data.append(line[6:])
            elif line == "" and event:
                events.append((event, "\n".join(data)))
                event, data = None, []
    assert events[-1][0] == "done"
    return [html for name, html in events if name == "message"][-1]


def test_page_shows_the_document_and_agent(client):
    page = client.get("/")
    assert page.status_code == 200
    doc_id = client.app.state.store.latest_document()["id"]
    assert f'data-doc-id="{doc_id}"' in page.text
    assert "demo agent" in page.text
    assert "/legacy" not in page.text


def test_saving_the_document(client):
    doc_id = client.app.state.store.latest_document()["id"]
    saved = client.put(f"/api/docs/{doc_id}", json={"title": "Draft", "html": "<p>One</p>"})
    assert saved.status_code == 200
    assert client.app.state.store.get_document(doc_id)["html"] == "<p>One</p>"
    # Stored HTML comes back inside an attribute, escaped.
    client.put(f"/api/docs/{doc_id}", json={"title": "Draft", "html": '"><script>alert(1)</script>'})
    assert "<script>alert(1)</script>" not in client.get("/").text

    assert client.put("/api/docs/nope", json={"title": "x", "html": ""}).status_code == 404
    assert client.put(f"/api/docs/{doc_id}", json={"title": "x"}).status_code == 400


def test_write_turn_streams_edits_for_the_document(client):
    doc_id = client.app.state.store.latest_document()["id"]
    posted = client.post(
        "/chat",
        data={
            "message": 'replace "old" with "new"',
            "turn": "0123456789ab",
            "doc_id": doc_id,
            "mode": "write",
            "blocks": json.dumps([{"n": 1, "md": "An old line."}]),
        },
    )
    assert posted.status_code == 200
    assert 'sse-connect="/chat/stream/0123456789ab"' in posted.text
    assert "replace &#34;old&#34; with &#34;new&#34;" in posted.text

    final = _stream(client, "0123456789ab")
    assert "Replaced “old” with “new”." in final
    ops = json.loads(final.split('data-ops="')[1].split('"')[0].replace("&#34;", '"').replace("&lt;", "<").replace("&gt;", ">"))
    assert ops == [{"op": "replace", "block": 1, "html": "<p>An new line.</p>"}]

    # Reloading shows the exchange, without re-sending the edits.
    page = client.get("/").text
    assert "Proposed 1 change in the document." in page
    assert "data-ops=" not in page


def test_ask_turn_answers_without_edits(client):
    doc_id = client.app.state.store.latest_document()["id"]
    client.post("/chat", data={"message": "What is enclosure?", "turn": "aaaaaaaaaaaa", "doc_id": doc_id, "mode": "ask"})
    final = _stream(client, "aaaaaaaaaaaa")
    assert "Demo answer" in final
    assert "data-add-to-doc" in final
    assert "data-ops=" not in final


def test_chat_rejects_bad_requests(client):
    doc_id = client.app.state.store.latest_document()["id"]
    good = {"message": "hi", "turn": "bbbbbbbbbbbb", "doc_id": doc_id, "mode": "write"}

    assert client.post("/chat", data={**good, "turn": "not-a-turn"}).status_code == 400
    assert client.post("/chat", data={**good, "message": "   "}).status_code == 400
    assert client.post("/chat", data={**good, "mode": "shout"}).status_code == 400
    assert client.post("/chat", data={**good, "doc_id": "missing"}).status_code == 404
    assert client.post("/chat", data={**good, "blocks": "{not json"}).status_code == 400
    assert client.post("/chat", data=good).status_code == 200
    assert client.post("/chat", data=good).status_code == 400  # a turn id is used once


def test_writes_from_another_site_are_refused(client):
    doc_id = client.app.state.store.latest_document()["id"]
    body = {"message": "hi", "turn": "cccccccccccc", "doc_id": doc_id}
    refused = client.post("/chat", data=body, headers={"Origin": "https://example.com"})
    assert refused.status_code == 403
    allowed = client.post("/chat", data=body, headers={"Origin": "http://testserver"})
    assert allowed.status_code == 200


def test_unknown_stream_ends_cleanly(client):
    assert "no longer available" in _stream(client, "dddddddddddd")


def test_graph_tab_renders_the_explorer(client):
    graph = client.get("/workspace/graph")
    assert graph.status_code == 200
    assert "<iframe" in graph.text
