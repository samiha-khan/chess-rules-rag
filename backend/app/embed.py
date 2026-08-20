"""
Embedding via fastembed (BAAI/bge-small-en-v1.5, 384-dim, ONNX runtime,
no torch dependency needed).

This downloads model weights from HuggingFace on first run. If that
network path is unavailable in whatever environment this runs in, it
fails loudly rather than silently returning garbage vectors, since a
silent fallback here would corrupt every retrieval result downstream
without any obvious symptom.
"""

from fastembed import TextEmbedding

_model = None


def get_model() -> TextEmbedding:
    global _model
    if _model is None:
        _model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
    return _model


def embed_texts(texts: list[str]) -> list[list[float]]:
    model = get_model()
    return [vec.tolist() for vec in model.embed(texts)]


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]
