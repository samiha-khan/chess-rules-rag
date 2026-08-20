"""
Cleans markdown and chunks it two ways, so the choice between
strategies is measured, not assumed.

Fixed-size: character windows with overlap, the default most RAG
tutorials use, and the baseline this measures against.

Structural: split on markdown headers, one chunk per section (e.g. one
Article of the rules). Hypothesis is this retrieves more precisely
than fixed-size; the eval harness measures it, not assumed here.
"""

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Chunk:
    doc_path: str
    heading_path: str  # e.g. "Tutorial > First Steps > Check it"
    text: str
    strategy: str
    chunk_index: int


def clean_markdown(raw: str) -> str:
    """Strips code-include directives, HTML, and admonition markers so
    they don't pollute embeddings with markup noise. No-ops on plain
    markdown."""
    text = raw

    # Custom code-include directive: {* path/to/file.py *}
    text = re.sub(r"\{\*.*?\*\}", "[code example omitted]", text)

    # Admonition blocks: /// tip ... /// -> keep the content, drop the markers
    text = re.sub(r"^///\s*\w*\s*$", "", text, flags=re.MULTILINE)

    # Raw HTML tags (the docs embed <div>, <font>, <span> for terminal styling)
    text = re.sub(r"<[^>]+>", "", text)

    # Collapse excess blank lines left behind by the above
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def extract_sections(text: str, doc_path: str) -> list[tuple[str, str]]:
    """Split on markdown headers, returning (heading_path, section_text) pairs."""
    lines = text.split("\n")
    sections = []
    heading_stack: list[str] = []
    current_lines: list[str] = []

    def flush():
        if current_lines:
            body = "\n".join(current_lines).strip()
            if body:
                sections.append((" > ".join(heading_stack) or doc_path, body))

    for line in lines:
        m = re.match(r"^(#{1,4})\s+(.+?)(\s*\{[^}]*\})?\s*$", line)
        if m:
            flush()
            current_lines = []
            level = len(m.group(1))
            title = m.group(2).strip()
            heading_stack = heading_stack[: level - 1] + [title]
        else:
            current_lines.append(line)
    flush()
    return sections


def chunk_fixed_size(text: str, doc_path: str, size: int = 800, overlap: int = 150) -> list[Chunk]:
    chunks = []
    start = 0
    idx = 0
    while start < len(text):
        end = min(start + size, len(text))
        piece = text[start:end].strip()
        if piece:
            chunks.append(Chunk(doc_path=doc_path, heading_path=doc_path, text=piece,
                                 strategy="fixed", chunk_index=idx))
            idx += 1
        if end == len(text):
            break
        start = end - overlap
    return chunks


def chunk_structural(text: str, doc_path: str, max_size: int = 1200) -> list[Chunk]:
    """Split by headers; sections longer than max_size get further split by
    paragraph so no single chunk is unmanageably large, but the split
    never crosses a header boundary."""
    chunks = []
    idx = 0
    for heading_path, body in extract_sections(text, doc_path):
        if len(body) <= max_size:
            chunks.append(Chunk(doc_path=doc_path, heading_path=heading_path, text=body,
                                 strategy="structural", chunk_index=idx))
            idx += 1
        else:
            paras = body.split("\n\n")
            buf = ""
            for p in paras:
                if len(buf) + len(p) > max_size and buf:
                    chunks.append(Chunk(doc_path=doc_path, heading_path=heading_path, text=buf.strip(),
                                         strategy="structural", chunk_index=idx))
                    idx += 1
                    buf = ""
                buf += p + "\n\n"
            if buf.strip():
                chunks.append(Chunk(doc_path=doc_path, heading_path=heading_path, text=buf.strip(),
                                     strategy="structural", chunk_index=idx))
                idx += 1
    return chunks


def load_and_chunk_docs(docs_dir: str) -> tuple[list[Chunk], list[Chunk]]:
    """Returns (fixed_chunks, structural_chunks) across every markdown file."""
    fixed_all, structural_all = [], []
    for path in sorted(Path(docs_dir).rglob("*.md")):
        raw = path.read_text(encoding="utf-8", errors="ignore")
        cleaned = clean_markdown(raw)
        if not cleaned:
            continue
        rel = str(path.relative_to(docs_dir))
        fixed_all.extend(chunk_fixed_size(cleaned, rel))
        structural_all.extend(chunk_structural(cleaned, rel))
    return fixed_all, structural_all
