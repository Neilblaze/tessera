"""MkDocs hook that fills in the model tables on the models page from profiles.yaml."""

from __future__ import annotations

from typing import Any

from tessera.profiles import PROFILES, Profile

MARKERS = {"<!-- chat models -->": "chat", "<!-- judge models -->": "judge"}
THINKING = {"off": "no", "on": "always", "toggle": "optional"}


def _context(tokens: int) -> str:
    return f"{tokens // 1024}k" if tokens >= 1024 else str(tokens)


def _row(p: Profile, notes: bool) -> str:
    cells = [
        f"[{p.key}](https://huggingface.co/{p.hf})",
        f"{p.params:g}B",
        _context(p.context),
        THINKING[p.thinking],
        f"`{p.ollama}`" if p.ollama else "",
        p.license,
    ]
    if notes:
        cells.append(p.notes.replace("|", "\\|"))
    return "| " + " | ".join(cells) + " |"


def table(kind: str) -> str:
    notes = kind == "judge"
    header = ["model", "size", "context", "thinks", "ollama", "license"]
    if notes:
        header.append("notes")
    rows = sorted((p for p in PROFILES if p.kind == kind), key=lambda p: (p.params, p.key))
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    lines += [_row(p, notes) for p in rows]
    return "\n".join(lines)


def on_page_markdown(markdown: str, **kwargs: Any) -> str:
    for marker, kind in MARKERS.items():
        if marker in markdown:
            markdown = markdown.replace(marker, table(kind))
    return markdown
