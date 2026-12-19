"""Copy content.json into the standalone builder (docs/allocator-process/decision_tree.html).

The HTML is meant to open straight from disk, where a page cannot fetch a sibling file,
so it carries the content inline in a <script type="application/json"> block between two
marker comments. After editing content.json run:

    python -m zenith.process_architect.sync_html

tests/test_process_architect.py fails while the two copies differ.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from .model import CONTENT_PATH

HTML_PATH = Path(__file__).resolve().parents[2] / "docs" / "allocator-process" / "decision_tree.html"
BEGIN, END = "<!-- PA-CONTENT:BEGIN (generated from zenith/process_architect/content.json) -->", "<!-- PA-CONTENT:END -->"
_BLOCK = re.compile(re.escape(BEGIN) + r".*?" + re.escape(END), re.S)
_JSON = re.compile(r'<script type="application/json" id="pa-content">(.*?)</script>', re.S)


def block(data: dict) -> str:
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return f'{BEGIN}\n<script type="application/json" id="pa-content">{text}</script>\n{END}'


def embedded(html_text: str) -> dict:
    """The content block parsed back out of the HTML."""
    m = _JSON.search(html_text)
    if not m:
        raise ValueError("no pa-content block")
    return json.loads(m.group(1))


def sync(html_path: Path = HTML_PATH, content_path: Path = CONTENT_PATH) -> bool:
    """Rewrite the block; True if the file changed."""
    data = json.loads(content_path.read_text(encoding="utf-8"))
    old = html_path.read_text(encoding="utf-8")
    if not _BLOCK.search(old):
        raise ValueError(f"markers not found in {html_path}")
    new = _BLOCK.sub(lambda _: block(data), old, count=1)
    if new != old:
        html_path.write_text(new, encoding="utf-8", newline="\n")
    return new != old


if __name__ == "__main__":
    changed = sync()
    print(f"{HTML_PATH.name}: {'updated' if changed else 'already in sync'}")
    sys.exit(0)
