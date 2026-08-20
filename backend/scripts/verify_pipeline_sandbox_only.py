"""
SANDBOX VERIFICATION ONLY - not part of the production pipeline.

This environment's network doesn't reach huggingface.co, so the real
embedding model (app/embed.py, fastembed + BGE) can't download its
weights here. That's a sandbox limitation, not a code problem, it will
work normally on any machine with regular internet access.

This script exists only to prove the surrounding plumbing is correct:
schema, insertion, pgvector cosine search, and the retrieval function
all work end-to-end. It substitutes TF-IDF + SVD (scikit-learn, already
installed, no download needed) to produce 384-dim vectors so the same
storage/retrieval code path can be exercised with *something* real,
even though TF-IDF is not a semantic embedding and its retrieval
quality should not be taken as representative of the real model.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from app.db import DocChunk, get_engine, get_session, init_db
from app.ingest import load_and_chunk_docs
from app.retrieve import retrieve

DOCS_DIR = str(Path(__file__).resolve().parent.parent.parent / "data" / "chess-rules")


def _pad_to_dim(vectors: np.ndarray, dim: int) -> np.ndarray:
    """SVD can't produce more components than min(n_samples, n_features) - 1,
    which matters for a corpus this small. Pad with zero columns to hit
    the target dimension rather than returning a smaller vector that
    pgvector's fixed-width column would reject.
    """
    if vectors.shape[-1] >= dim:
        return vectors
    pad_shape = vectors.shape[:-1] + (dim - vectors.shape[-1],)
    return np.hstack([vectors, np.zeros(pad_shape)])


def stub_vectorize(texts: list[str], dim: int = 384):
    tfidf = TfidfVectorizer(max_features=5000, stop_words="english")
    X = tfidf.fit_transform(texts)
    max_components = min(dim, X.shape[0] - 1, X.shape[1] - 1)
    svd = TruncatedSVD(n_components=max_components, random_state=42)
    X_reduced = _pad_to_dim(svd.fit_transform(X), dim)
    return X_reduced, tfidf, svd


def main():
    print("[1/4] Loading and chunking the real FIDE Laws of Chess...")
    fixed, structural = load_and_chunk_docs(DOCS_DIR)
    print(f"      fixed={len(fixed)} structural={len(structural)}")

    print("[2/4] Fitting TF-IDF+SVD stand-in vectorizer (sandbox only)...")
    all_chunks = fixed + structural
    all_texts = [c.text for c in all_chunks]
    vectors, tfidf, svd = stub_vectorize(all_texts)
    print(f"      vectorized {len(all_texts)} chunks -> {vectors.shape[1]}-dim")

    print("[3/4] Writing to pgvector...")
    engine = get_engine()
    init_db(engine)
    session = get_session(engine)
    session.query(DocChunk).delete()
    session.commit()

    for chunk, vec in zip(all_chunks, vectors):
        session.add(DocChunk(
            doc_path=chunk.doc_path, heading_path=chunk.heading_path,
            text=chunk.text, strategy=chunk.strategy,
            chunk_index=chunk.chunk_index, embedding=vec.tolist(),
        ))
    session.commit()
    count = session.query(DocChunk).count()
    print(f"      stored {count} rows in pgvector")

    print("[4/4] Sanity-check retrieval (TF-IDF quality, not real semantic quality)...")
    test_queries = [
        "can I capture a pawn that just moved two squares",
        "how many times does a position need to repeat for a draw",
    ]
    for test_query in test_queries:
        q_vec = tfidf.transform([test_query])
        q_reduced = _pad_to_dim(svd.transform(q_vec), 384)[0].tolist()

        for strategy in ["fixed", "structural"]:
            print(f"\n  Query: '{test_query}'  [{strategy}]")
            results = retrieve(session, q_reduced, strategy, top_k=3)
            for r in results:
                print(f"    score={r.score}  {r.doc_path}  ({r.heading_path[:70]})")

    print("\nPipeline verified end-to-end: chunking -> storage -> pgvector cosine retrieval all work.")
    print("Swap in app/embed.py (real fastembed model) once running with normal network access.")


if __name__ == "__main__":
    main()
