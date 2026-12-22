"""Compare the wording and the link targets of two versions of the page.

    git show main:site/index.html > /tmp/before.html
    python3 tools/check_wording.py /tmp/before.html site/index.html

Prints five diffs, each empty when nothing changed:

1. the visible text of ``<body>``, one line per block element (text inside ``<script>``,
   ``<style>`` and ``<svg>`` is left out; closed ``<details>`` are included);
2. the links: every ``<a href>`` with its link text, in document order;
3. the images: every ``<img>`` with its ``src`` and ``alt``;
4. the text held in attributes: ``aria-label``, ``title`` and ``alt``;
5. the title and the description in ``<head>``.

Equations are compared as their TeX source, after two rewrites on both sides that do
not change what a reader sees:

- the inline delimiters ``$...$`` become ``\\(...\\)``;
- a bare macro subscript ``_\\boldsymbol{x}`` becomes the braced ``_{\\boldsymbol{x}}``
  (MathJax accepts both spellings and renders them alike, KaTeX only the braced one).

Runs of white space, including no-break spaces, count as one space. Nothing else is
normalised.

The exit status is 0 when all five diffs are empty and 1 otherwise.
"""

from __future__ import annotations

import difflib
import re
import sys
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path

BLOCKS = {
    "address", "article", "aside", "blockquote", "body", "br", "button", "caption", "dd",
    "details", "div", "dl", "dt", "figcaption", "figure", "footer", "h1", "h2", "h3", "h4",
    "h5", "h6", "header", "hr", "li", "main", "nav", "ol", "p", "pre", "section", "summary",
    "table", "tbody", "td", "tfoot", "th", "thead", "tr", "ul", "video",
}  # fmt: skip
SKIPPED = {"script", "style", "svg"}
LABEL_ATTRIBUTES = ("aria-label", "title", "alt")


def normalise(text: str) -> str:
    text = re.sub(r"\$([^$]+)\$", r"\\(\1\\)", text)
    text = re.sub(r"_\\boldsymbol\{(\\[a-z]+)\}", r"_{\\boldsymbol{\1}}", text)
    return re.sub(r"[\s\u00a0]+", " ", text).strip()


@dataclass
class Page(HTMLParser):
    lines: list[str] = field(default_factory=list)
    links: list[str] = field(default_factory=list)
    images: list[str] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)
    head: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._buffer: list[str] = []
        self._skip = 0
        self._in_body = False
        self._in_title = False
        self._link: tuple[str, list[str]] | None = None

    def _flush(self) -> None:
        if line := normalise("".join(self._buffer)):
            self.lines.append(line)
        self._buffer = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if tag == "body":
            self._in_body = True
        if tag == "title":
            self._in_title = True
        if tag == "meta" and values.get("name") == "description":
            self.head.append(f"description: {normalise(values.get('content') or '')}")
        if not self._in_body:
            return
        if tag in SKIPPED:
            self._skip += 1
        if tag in BLOCKS:
            self._flush()
        for name in LABEL_ATTRIBUTES:
            if values.get(name):
                self.labels.append(f"{tag}[{name}]: {normalise(values[name])}")
        if tag == "a" and "href" in values:
            self._link = (values["href"] or "", [])
        if tag == "img":
            self.images.append(
                f"{values.get('src')} | {normalise(values.get('alt') or '')}"
            )

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        if not self._in_body:
            return
        if tag in SKIPPED:
            self._skip -= 1
        if tag == "a" and self._link is not None:
            href, parts = self._link
            self.links.append(f"{href} | {normalise(''.join(parts))}")
            self._link = None
        if tag in BLOCKS:
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.head.append(f"title: {normalise(data)}")
        if not self._in_body or self._skip:
            return
        self._buffer.append(data)
        if self._link is not None:
            self._link[1].append(data)


def read(path: str) -> Page:
    page = Page()
    page.feed(Path(path).read_text(encoding="utf-8"))
    page.close()
    return page


def main(before_path: str, after_path: str) -> int:
    before, after = read(before_path), read(after_path)
    changed = 0
    for name in ("lines", "links", "images", "labels", "head"):
        old, new = getattr(before, name), getattr(after, name)
        diff = list(difflib.unified_diff(old, new, "before", "after", lineterm="", n=1))
        title = {
            "lines": "Visible text",
            "links": "Links (href | link text)",
            "images": "Images (src | alt)",
            "labels": "Attribute text (aria-label, title, alt)",
            "head": "Title and description",
        }[name]
        print(f"== {title}: {len(old)} entries before, {len(new)} after ==")
        print("\n".join(diff) if diff else "no difference")
        print()
        changed += bool(diff)
    return 1 if changed else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
