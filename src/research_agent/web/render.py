"""Markdown to HTML for chat replies and for text the agent puts in the document."""

from markdown_it import MarkdownIt

# Raw HTML in the source is escaped, never passed through: model output and
# retrieved text can contain anything, and this HTML is shown in the page.
_md = MarkdownIt("commonmark", {"html": False}).enable(["table", "strikethrough"])


def md_to_html(text: str) -> str:
    """Render Markdown to HTML with raw HTML escaped."""
    return _md.render(text or "").strip()
