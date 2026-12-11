"""Browser tests for the document workspace.

These drive the page the way a person does (clicks, typing, keyboard
shortcuts) against a real server running the scripted demo agent.

    uv run --with playwright pytest tests/e2e -m slow

Needs a Playwright Chromium (`playwright install chromium`), or set
PLAYWRIGHT_CHROMIUM_EXECUTABLE to an existing Chromium binary.
"""

import os
import socket
import threading
import time

import pytest

pytest.importorskip("playwright")
from playwright.sync_api import expect, sync_playwright  # noqa: E402

from research_agent.web.app import create_web_app  # noqa: E402
from research_agent.web.bridge import DemoBridge  # noqa: E402
from research_agent.web.store import WorkspaceStore  # noqa: E402

pytestmark = [pytest.mark.slow, pytest.mark.ui, pytest.mark.timeout(120)]

# Text of the document, one line per top-level block, without the ✓ / ✕ controls.
DOC_TEXT = """() => {
  const copy = document.querySelector('.doc-body').cloneNode(true)
  copy.querySelectorAll('.sg-controls').forEach((el) => el.remove())
  return Array.from(copy.children, (el) => el.textContent).filter(Boolean).join('\\n')
}"""


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as playwright:
        executable = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE")
        browser = playwright.chromium.launch(executable_path=executable) if executable else playwright.chromium.launch()
        yield browser
        browser.close()


def _serve(tmp_path, delay):
    import uvicorn

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    app = create_web_app(
        bridge=DemoBridge(delay=delay),
        store=WorkspaceStore(str(tmp_path / "workspace.sqlite")),
        mount_legacy=False,
    )
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started, "workspace server did not start"
    return server, thread, f"http://127.0.0.1:{port}"


@pytest.fixture
def workspace(tmp_path, browser, request):
    """An open workspace page on a fresh document. `delay` slows the demo agent."""
    delay = getattr(request, "param", 0.05)
    server, thread, url = _serve(tmp_path, delay)
    page = browser.new_page(viewport={"width": 1400, "height": 900})
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.goto(url)
    page.wait_for_selector(".doc-body")
    yield page
    page.close()
    server.should_exit = True
    thread.join(timeout=5)
    assert not errors, f"JavaScript errors on the page: {errors}"


def send(page, text, wait=True):
    before = page.locator("#chat-log .msg.agent").count()
    page.fill("#chat-input", text)
    page.click("button.send")
    if wait:
        expect(page.locator("#chat-log .msg.agent")).to_have_count(before + 1)
        expect(page.locator("#chat-log .msg.agent").last.locator(".msg-md")).to_be_visible()


def type_in_doc(page, text):
    page.click(".doc-body")
    page.keyboard.type(text)


def doc_text(page):
    return page.evaluate(DOC_TEXT)


def test_draft_arrives_as_suggestion_then_accept_undo_reject(workspace):
    page = workspace
    send(page, "Urban commons and enclosure")

    expect(page.locator("#suggestion-count")).to_have_text("1 suggestion")
    expect(page.locator(".doc-body h2 ins.sg")).to_have_text("Urban commons and enclosure")
    # A draft into a blank document starts at the top, not under a blank line.
    expect(page.locator(".doc-body > :first-child")).to_have_text("Urban commons and enclosure")
    expect(page.locator("#chat-log .ops-result").last).to_have_text("Proposed 1 change in the document.")

    page.click(".doc-body .sg-accept")
    expect(page.locator(".doc-body ins.sg")).to_have_count(0)
    expect(page.locator("#suggestion-bar")).to_be_hidden()
    assert doc_text(page).startswith("Urban commons and enclosure")

    # One undo brings the whole suggestion back as pending.
    page.click(".doc-body")
    page.keyboard.press("Control+z")
    expect(page.locator("#suggestion-count")).to_have_text("1 suggestion")
    expect(page.locator(".doc-body h2 ins.sg")).to_have_count(1)

    page.click(".doc-body .sg-reject")
    expect(page.locator(".doc-body ins.sg")).to_have_count(0)
    assert doc_text(page) == ""


def test_replace_marks_only_the_changed_words(workspace):
    page = workspace
    type_in_doc(page, "The commons are very important to urban life.")
    send(page, 'replace "very important" with "central"')

    expect(page.locator(".doc-body del.sg")).to_have_text("very important")
    expect(page.locator(".doc-body ins.sg")).to_have_text("central")

    page.click(".doc-body .sg-accept")
    assert doc_text(page) == "The commons are central to urban life."


def test_reject_leaves_the_text_as_it_was(workspace):
    page = workspace
    type_in_doc(page, "The commons are very important to urban life.")
    send(page, 'replace "urban life" with "cities"')
    expect(page.locator(".doc-body del.sg")).to_have_text("urban life")

    page.click(".doc-body .sg-reject")
    expect(page.locator(".doc-body .sg")).to_have_count(0)
    assert doc_text(page) == "The commons are very important to urban life."


def test_selected_passage_goes_to_the_agent(workspace):
    page = workspace
    type_in_doc(page, "First paragraph stays.")
    page.keyboard.press("Enter")
    page.keyboard.type("This is really quite a long sentence.")

    page.locator(".doc-body p").nth(1).click(click_count=3)
    expect(page.locator("#selection-chip")).to_be_visible()
    expect(page.locator("#selection-text")).to_contain_text("This is really quite")

    page.click("#chat-input")
    # The selection stays visible while typing in the chat box.
    expect(page.locator(".doc-body .sel-hold")).to_have_count(1)
    send(page, "tighten this")

    expect(page.locator("#chat-log .msg.user .msg-quote").last).to_contain_text("This is really quite")
    # Sending uses the selection up: it must not ride along with the next message.
    expect(page.locator("#selection-chip")).to_be_hidden()
    page.click(".doc-body .sg-accept")
    assert doc_text(page).split("\n")[-1] == "This is a long sentence."
    assert doc_text(page).startswith("First paragraph stays.")


@pytest.mark.parametrize("workspace", [1.5], indirect=True)
def test_change_is_skipped_when_the_passage_was_edited_meanwhile(workspace):
    page = workspace
    type_in_doc(page, "The commons are very important.")
    send(page, 'replace "very important" with "central"', wait=False)

    # While the agent is still writing, the person keeps typing in that paragraph.
    page.click(".doc-body p")
    page.keyboard.press("End")
    page.keyboard.type(" Indeed.")

    result = page.locator("#chat-log .ops-result").last
    expect(result).to_contain_text("you edited that passage while I was writing")
    expect(page.locator(".doc-body .sg")).to_have_count(0)
    assert doc_text(page) == "The commons are very important. Indeed."


def test_undo_keeps_undoing_typing_not_the_pending_suggestion(workspace):
    page = workspace
    type_in_doc(page, "Opening line.")
    send(page, "Draft a section")
    expect(page.locator("#suggestion-count")).to_have_text("1 suggestion")

    page.click(".doc-body p >> nth=0")
    page.keyboard.press("Control+z")
    expect(page.locator("#suggestion-count")).to_have_text("1 suggestion")
    assert "Opening line." not in doc_text(page)


def test_second_request_replaces_a_pending_suggestion(workspace):
    page = workspace
    type_in_doc(page, "The commons are very important.")
    send(page, 'replace "very important" with "central"')
    send(page, 'replace "central" with "vital"')

    expect(page.locator(".doc-body del.sg")).to_have_text("very important")
    expect(page.locator(".doc-body ins.sg")).to_have_text("vital")
    expect(page.locator("#suggestion-count")).to_have_text("1 suggestion")

    page.click("#accept-all")
    assert doc_text(page) == "The commons are vital."


def test_delete_request_and_accept_all(workspace):
    page = workspace
    type_in_doc(page, "Keep this.")
    page.keyboard.press("Enter")
    page.keyboard.type("Remove this.")
    send(page, "delete the last paragraph")

    expect(page.locator(".doc-body del.sg")).to_have_text("Remove this.")
    page.click("#accept-all")
    assert doc_text(page) == "Keep this."
    expect(page.locator(".doc-body p")).to_have_count(1)  # the block itself went, not just its text


def test_ask_answers_in_chat_and_can_be_added_to_the_document(workspace):
    page = workspace
    page.click(".mode >> text=Ask a question")
    send(page, "What is enclosure?")

    answer = page.locator("#chat-log .msg.agent").last
    expect(answer.locator(".msg-md")).to_contain_text("Demo answer")
    assert doc_text(page) == ""
    expect(page.locator("#suggestion-bar")).to_be_hidden()

    answer.locator("[data-add-to-doc]").click()
    expect(page.locator(".doc-body ins.sg").first).to_contain_text("Demo answer")
    expect(answer.locator("[data-add-to-doc]")).to_be_disabled()


def test_chat_can_be_mirrored_and_stays_mirrored(workspace):
    page = workspace

    def chat_is_left():
        return page.locator("aside.chat").bounding_box()["x"] < page.locator("main.center").bounding_box()["x"]

    assert chat_is_left()
    page.click("#mirror")
    assert not chat_is_left()
    page.reload()
    page.wait_for_selector(".doc-body")
    assert not chat_is_left()
    page.click("#mirror")
    assert chat_is_left()


def test_document_chat_and_pending_suggestion_survive_reload(workspace):
    page = workspace
    page.fill("#doc-title", "Commons notes")
    type_in_doc(page, "Saved paragraph.")
    send(page, "Draft a section")
    expect(page.locator("#save-state")).to_have_text("Saved")

    page.reload()
    page.wait_for_selector(".doc-body")
    expect(page.locator("#doc-title")).to_have_value("Commons notes")
    assert doc_text(page).startswith("Saved paragraph.")
    expect(page.locator("#chat-log .msg.user .msg-body")).to_have_text("Draft a section")
    expect(page.locator("#chat-log .ops-result")).to_have_text("Proposed 1 change in the document.")

    # The suggestion is still pending and still works after the reload.
    expect(page.locator("#suggestion-count")).to_have_text("1 suggestion")
    page.click(".doc-body .sg-reject")
    assert doc_text(page) == "Saved paragraph."


def test_graph_tab_shares_the_centre_with_the_document(workspace):
    page = workspace
    page.click("role=tab[name='Graph']")
    expect(page.locator(".graph-panel iframe")).to_be_visible()
    expect(page.locator(".doc-panel")).to_be_hidden()
    page.frame_locator(".graph-panel iframe").locator("svg").first.wait_for()

    page.click("role=tab[name='Document']")
    expect(page.locator(".doc-body")).to_be_visible()


def test_toolbar_formats_and_undoes(workspace):
    page = workspace
    type_in_doc(page, "A heading")
    page.click("[data-cmd='h1']")
    expect(page.locator(".doc-body h1")).to_have_text("A heading")
    expect(page.locator("[data-cmd='h1']")).to_have_class("is-active")

    page.click("[data-cmd='undo']")
    expect(page.locator(".doc-body h1")).to_have_count(0)
    page.click("[data-cmd='redo']")
    expect(page.locator(".doc-body h1")).to_have_text("A heading")


def test_change_inside_a_list_marks_only_that_item(workspace):
    page = workspace
    page.click(".doc-body")
    page.click("[data-cmd='bullets']")
    page.keyboard.type("First point stays.")
    page.keyboard.press("Enter")
    page.keyboard.type("Second point is very rough.")
    page.keyboard.press("Enter")
    page.keyboard.type("Third point stays.")
    expect(page.locator(".doc-body li")).to_have_count(3)

    send(page, 'replace "very rough" with "sound"')
    expect(page.locator(".doc-body del.sg")).to_have_text("very rough")
    expect(page.locator(".doc-body ins.sg")).to_have_text("sound")
    expect(page.locator(".doc-body li")).to_have_count(3)  # the list was not duplicated

    page.click(".doc-body .sg-accept")
    assert page.locator(".doc-body li").all_inner_texts() == [
        "First point stays.",
        "Second point is sound.",
        "Third point stays.",
    ]
