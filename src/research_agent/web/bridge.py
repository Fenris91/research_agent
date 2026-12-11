"""Bridge between the workspace UI and the research agent.

Two kinds of turn:

* ask   - a research question. The existing agent pipeline answers in the chat.
* write - an instruction about the document. The model sees the document as
          numbered blocks and answers with edit operations, which the editor
          shows as suggestions for the person to accept or reject.
"""

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

Status = Callable[[str], None]


@dataclass
class Block:
    """One top-level block of the document, as the editor numbered it."""

    n: int
    md: str


@dataclass
class EditOp:
    """An edit the agent proposes: replace, insert_after or delete."""

    op: str
    block: int
    markdown: str = ""


@dataclass
class Reply:
    """What a turn produced: chat text, proposed edits, and sources used."""

    text: str
    ops: List[EditOp] = field(default_factory=list)
    sources: List[Dict[str, Any]] = field(default_factory=list)
    error: bool = False


# ---------------------------------------------------------------------------
# Edit format

WRITE_INSTRUCTIONS = """\
You are the writing partner inside a researcher's document editor.
The document is shown as numbered blocks (paragraphs, headings, lists). You change it
by proposing edits; the researcher then accepts or rejects each one.

Answer in exactly this format and nothing else:

<reply>One or two plain sentences for the chat: what you changed, or your answer.</reply>
<replace block="N">
the complete new Markdown for block N
</replace>
<insert after="N">
Markdown for one or more new blocks, placed after block N
</insert>
<delete block="N"/>

Rules:
- Use as many or as few edit tags as the request needs. If no edit is needed, give only <reply>.
- Touch only the blocks that have to change, and keep everything else in a block word for word.
- <insert after="0"> puts text at the very top. To add at the end, insert after the last block.
- At most one <replace> or <delete> per block. Never repeat block numbers such as [3] in your text.
- Write Markdown inside the tags: # headings, **bold**, *italic*, - lists, > quotes.
- When you rely on a source listed below, cite it in the text as (Author, Year).
"""

_TAG = re.compile(
    r"<replace\s+block\s*=\s*[\"']?\[?(?P<rb>\d+)\]?[\"']?\s*>(?P<rbody>.*?)</replace>"
    r"|<insert\s+after\s*=\s*[\"']?\[?(?P<ia>\d+)\]?[\"']?\s*>(?P<ibody>.*?)</insert>"
    r"|<delete\s+block\s*=\s*[\"']?\[?(?P<db>\d+)\]?[\"']?\s*/?>",
    re.DOTALL | re.IGNORECASE,
)
_REPLY = re.compile(r"<reply>(.*?)</reply>", re.DOTALL | re.IGNORECASE)
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_BLOCK_LABEL = re.compile(r"^\s*\[\d+\]\s*")


def parse_edit_response(raw: str, block_count: int) -> Reply:
    """Parse the model's tagged answer into a reply and valid edit operations.

    Operations that point outside the document, and second operations on a
    block that already has one, are dropped.
    """
    text = _THINK.sub("", raw or "").strip()
    ops: List[EditOp] = []
    changed: set[int] = set()

    for match in _TAG.finditer(text):
        if match.group("rb") is not None:
            block, body = int(match.group("rb")), _BLOCK_LABEL.sub("", match.group("rbody").strip())
            if 1 <= block <= block_count and block not in changed and body:
                changed.add(block)
                ops.append(EditOp("replace", block, body))
        elif match.group("ia") is not None:
            block, body = int(match.group("ia")), match.group("ibody").strip()
            if 0 <= block <= block_count and body:
                ops.append(EditOp("insert_after", block, body))
        else:
            block = int(match.group("db"))
            if 1 <= block <= block_count and block not in changed:
                changed.add(block)
                ops.append(EditOp("delete", block))

    reply = _REPLY.search(text)
    if reply:
        message = reply.group(1).strip()
    else:
        # No <reply>: whatever sits outside the edit tags is the message.
        message = _TAG.sub("", text).strip()
    if not message:
        message = "Here is my suggestion." if ops else "I had nothing to change."
    return Reply(text=message, ops=ops)


def format_document(blocks: List[Block]) -> str:
    """The document as the model sees it: `[n] markdown`, empty blocks left out."""
    lines = [f"[{block.n}] {block.md}" for block in blocks if block.md.strip()]
    return "\n\n".join(lines) if lines else "(the document is empty)"


def build_write_prompt(
    message: str,
    blocks: List[Block],
    selection: Optional[Dict[str, Any]],
    history: List[Dict[str, str]],
    sources: List[Dict[str, Any]],
) -> str:
    """Assemble the prompt for a write turn."""
    parts = [WRITE_INSTRUCTIONS, f"<document>\n{format_document(blocks)}\n</document>"]
    last = max((block.n for block in blocks if block.md.strip()), default=0)
    parts.append(f"The last block is number {last}." if last else "There are no blocks yet: use <insert after=\"0\">.")

    if selection and selection.get("text"):
        where = ", ".join(str(n) for n in selection.get("blocks", []))
        parts.append(
            f"The researcher has selected this passage (in block {where}); the request is about it:\n"
            f"<selection>\n{selection['text']}\n</selection>"
        )
    if sources:
        listed = []
        for source in sources:
            head = ", ".join(str(v) for v in (source.get("authors"), source.get("year"), source.get("title")) if v)
            listed.append(f"- {head}\n  {source.get('excerpt', '')}")
        parts.append("Passages from the researcher's knowledge base that may help:\n" + "\n".join(listed))
    if history:
        lines = [f"{'Researcher' if turn['role'] == 'user' else 'You'}: {turn['text'][:600]}" for turn in history[-6:]]
        parts.append("Earlier in this conversation:\n" + "\n".join(lines))

    parts.append(f"Request: {message}")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Real agent


class AgentBridge:
    """Runs workspace turns on a ResearchAgent."""

    def __init__(self, agent: Any):
        self.agent = agent

    @property
    def label(self) -> str:
        if self.agent is None:
            return "no agent loaded"
        if getattr(self.agent, "provider", None) == "none":
            return "retrieval only — no language model"
        try:
            return str(self.agent.get_current_model())
        except Exception:
            return str(getattr(self.agent, "provider", "agent"))

    def _has_llm(self) -> bool:
        return self.agent is not None and getattr(self.agent, "provider", None) != "none"

    def ask(self, message: str, history: List[Dict[str, str]], status: Status) -> Reply:
        if self.agent is None:
            return Reply("The research agent is not loaded, so I cannot answer questions yet.", error=True)
        status("Searching your knowledge base and the literature…")
        result = self.agent.run(message, context={})
        answer = (result.get("answer") or "").strip() or "I did not get an answer back."
        sources = [s for s in result.get("sources", []) if s.get("title") and s.get("title") != "Unknown"]
        return Reply(text=answer, sources=sources, error=result.get("status") == "error")

    def write(
        self,
        message: str,
        blocks: List[Block],
        selection: Optional[Dict[str, Any]],
        history: List[Dict[str, str]],
        status: Status,
    ) -> Reply:
        if not self._has_llm():
            return Reply(
                "No language model is connected, so I cannot write into the document. "
                "Set an API key or start Ollama, then restart.",
                error=True,
            )
        status("Looking for relevant passages in your knowledge base…")
        sources = self._kb_passages(f"{message}\n{(selection or {}).get('text', '')}".strip())
        status("Writing…")
        prompt = build_write_prompt(message, blocks, selection, history, sources)
        raw = self.agent.infer(prompt, max_tokens=4096)
        if isinstance(raw, str) and raw.startswith("Error:") and "<" not in raw:
            return Reply(f"The language model failed: {raw[6:].strip()}", error=True)
        reply = parse_edit_response(raw, block_count=max((block.n for block in blocks), default=0))
        reply.sources = sources if reply.ops else []
        return reply

    def _kb_passages(self, query: str, limit: int = 4) -> List[Dict[str, Any]]:
        """Top passages from the papers collection; empty when the KB is unavailable."""
        store = getattr(self.agent, "vector_store", None)
        embedder = getattr(self.agent, "embedder", None)
        if not store or not embedder or not query:
            return []
        try:
            embed = getattr(embedder, "embed_query", None) or getattr(embedder, "embed", None) or embedder.encode
            vector = embed(query)
            if hasattr(vector, "tolist"):
                vector = vector.tolist()
            found = store.search(query_embedding=vector, collection="papers", n_results=limit)
        except Exception as exc:
            logger.warning("Knowledge base lookup failed for a write turn: %s", exc)
            return []
        passages = []
        for text, meta in zip(found.get("documents", []), found.get("metadatas", [])):
            meta = meta or {}
            passages.append(
                {
                    "title": meta.get("title") or "Untitled source",
                    "authors": meta.get("authors", ""),
                    "year": meta.get("year"),
                    "source": "local_kb",
                    "excerpt": " ".join((text or "").split())[:700],
                }
            )
        return passages


# ---------------------------------------------------------------------------
# Scripted stand-in

_REPLACE_CMD = re.compile(r"replace\s+[\"“'‘](.+?)[\"”'’]\s+with\s+[\"“'‘](.*?)[\"”'’]", re.IGNORECASE | re.DOTALL)
_FILLER = re.compile(r"\b(very|really|quite|basically|actually|simply|just)\s+", re.IGNORECASE)


class DemoBridge:
    """A scripted agent for running the workspace with no models loaded.

    It follows a few fixed rules so the interface can be tried and tested:
    `replace "x" with "y"`, `delete the last paragraph`, tightening a selected
    passage, and otherwise drafting a short placeholder section.
    """

    label = "demo agent (scripted, no model)"

    def __init__(self, delay: float = 0.4):
        self.delay = delay

    def ask(self, message: str, history: List[Dict[str, str]], status: Status) -> Reply:
        status("Thinking…")
        time.sleep(self.delay)
        return Reply(
            f"**Demo answer.** You asked: *{message}*\n\n"
            "The demo agent has no model or knowledge base behind it. Start the workspace "
            "without `--demo` to get cited answers from your papers."
        )

    def write(
        self,
        message: str,
        blocks: List[Block],
        selection: Optional[Dict[str, Any]],
        history: List[Dict[str, str]],
        status: Status,
    ) -> Reply:
        status("Writing…")
        time.sleep(self.delay)
        filled = [block for block in blocks if block.md.strip()]

        command = _REPLACE_CMD.search(message)
        if command:
            old, new = command.group(1), command.group(2)
            for block in filled:
                if old in block.md:
                    return Reply(f"Replaced “{old}” with “{new}”.", [EditOp("replace", block.n, block.md.replace(old, new))])
            return Reply(f"I could not find “{old}” in the document.")

        lowered = message.lower()
        if ("delete" in lowered or "remove" in lowered) and filled:
            return Reply("Marked the last block for removal.", [EditOp("delete", filled[-1].n)])

        if selection and selection.get("blocks"):
            target = next((block for block in filled if block.n == selection["blocks"][0]), None)
            if target:
                tightened = _FILLER.sub("", target.md)
                if tightened != target.md:
                    return Reply("Tightened the selected passage.", [EditOp("replace", target.n, tightened)])
                return Reply("The selected passage is already tight.")

        topic = message.strip().rstrip(".?!") or "New section"
        draft = (
            f"## {topic[:1].upper()}{topic[1:]}\n\n"
            "This is placeholder text from the demo agent. With a language model connected, "
            "this section would be drafted from your request and your knowledge base.\n\n"
            "Edit it freely, or ask for a change by selecting a passage first."
        )
        after = filled[-1].n if filled else 0
        return Reply("Drafted a new section at the end of the document.", [EditOp("insert_after", after, draft)])
