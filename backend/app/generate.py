"""
Grounds answers in retrieved chunks only, the model never sees
anything beyond the query and retrieved text. Refuses when chunks
don't cover the question instead of guessing.
"""

import os
import re
from dataclasses import dataclass

from app.retrieve import RetrievedChunk

REFUSAL_MARKER = "NOT_IN_DOCS"


@dataclass
class GeneratedAnswer:
    text: str
    cited_chunk_indices: list[int]
    refused: bool
    model: str  # "claude" or "template" (fallback)


def _build_prompt(query: str, chunks: list[RetrievedChunk]) -> str:
    numbered = "\n\n".join(
        f"[{i}] (from {c.doc_path}, \"{c.heading_path}\")\n{c.text}"
        for i, c in enumerate(chunks)
    )
    return (
        "Answer the question using ONLY the numbered excerpts below. Cite "
        f"the excerpt number(s) you used in square brackets, like [0] or "
        f"[1][2]. If the excerpts don't actually answer the question, "
        f"respond with exactly: {REFUSAL_MARKER}\n\n"
        "Do not use any knowledge beyond what's in these excerpts, even if "
        "you know the answer from elsewhere.\n\n"
        f"Excerpts:\n{numbered}\n\n"
        f"Question: {query}\n\n"
        "Answer:"
    )


def _parse_citations(text: str) -> list[int]:
    return sorted({int(n) for n in re.findall(r"\[(\d+)\]", text)})


def _template_answer(query: str, chunks: list[RetrievedChunk]) -> GeneratedAnswer:
    """Deterministic fallback with no LLM call, used when no API key is
    configured. Doesn't attempt real synthesis, just surfaces the top
    retrieved chunk so the pipeline is still exercisable end to end.
    """
    if not chunks:
        return GeneratedAnswer(text=REFUSAL_MARKER, cited_chunk_indices=[], refused=True, model="template")
    top = chunks[0]
    return GeneratedAnswer(
        text=f"[template mode, no API key] Closest match: \"{top.heading_path}\" in {top.doc_path} [0]",
        cited_chunk_indices=[0],
        refused=False,
        model="template",
    )


def generate_answer(
    query: str,
    chunks: list[RetrievedChunk],
    model: str = "claude-sonnet-4-6",
) -> GeneratedAnswer:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key or not chunks:
        return _template_answer(query, chunks)

    prompt = _build_prompt(query, chunks)

    try:
        import anthropic

        client = anthropic.Anthropic(api_key=api_key)
        response = client.messages.create(
            model=model,
            max_tokens=400,
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(b.text for b in response.content if b.type == "text").strip()
    except Exception as e:
        print(f"[generate] API call failed ({e}), falling back to template")
        return _template_answer(query, chunks)

    refused = REFUSAL_MARKER in text
    return GeneratedAnswer(
        text=text, cited_chunk_indices=_parse_citations(text),
        refused=refused, model="claude",
    )
