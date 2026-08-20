from app.generate import REFUSAL_MARKER, _parse_citations, generate_answer
from app.retrieve import RetrievedChunk


def test_empty_chunks_refuses():
    answer = generate_answer("anything", [])
    assert answer.refused is True
    assert answer.text == REFUSAL_MARKER


def test_citation_parsing_multiple_formats():
    text = "Castling requires the king to not be in check [0][2] and the path clear [1]."
    assert _parse_citations(text) == [0, 1, 2]


def test_citation_parsing_no_citations():
    assert _parse_citations("no brackets here") == []


def test_citation_parsing_deduplicates():
    assert _parse_citations("[0] and again [0]") == [0]


def test_template_fallback_when_no_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    chunk = RetrievedChunk(doc_path="fide-laws-of-chess.md", heading_path="Article 3",
                            text="Example text", score=0.9)
    answer = generate_answer("how does castling work?", [chunk])
    assert answer.model == "template"
    assert answer.refused is False
