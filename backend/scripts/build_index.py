"""Ingests the FIDE Laws of Chess with real embeddings (app/embed.py)
and stores both chunking strategies in pgvector.

Supersedes scripts/verify_pipeline_sandbox_only.py, which used TF-IDF
as a stand-in because the sandbox that built this project couldn't
reach huggingface.co to download the real model.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.db import DocChunk, get_engine, get_session, init_db
from app.embed import embed_texts
from app.ingest import load_and_chunk_docs
from app.retrieve import retrieve

DOCS_DIR = str(Path(__file__).resolve().parent.parent.parent / "data" / "chess-rules")
BATCH_SIZE = 64


def embed_in_batches(texts: list[str]) -> list[list[float]]:
    vectors = []
    for i in range(0, len(texts), BATCH_SIZE):
        vectors.extend(embed_texts(texts[i:i + BATCH_SIZE]))
    return vectors


def main():
    print("[1/3] Loading and chunking the FIDE Laws of Chess...")
    fixed, structural = load_and_chunk_docs(DOCS_DIR)
    all_chunks = fixed + structural
    print(f"      fixed={len(fixed)} structural={len(structural)}")

    print("[2/3] Embedding chunks with BAAI/bge-small-en-v1.5...")
    vectors = embed_in_batches([c.text for c in all_chunks])
    print(f"      embedded {len(vectors)} chunks -> {len(vectors[0])}-dim")

    print("[3/3] Writing to pgvector...")
    engine = get_engine()
    init_db(engine)
    session = get_session(engine)
    session.query(DocChunk).delete()
    session.commit()

    for chunk, vec in zip(all_chunks, vectors):
        session.add(DocChunk(
            doc_path=chunk.doc_path, heading_path=chunk.heading_path,
            text=chunk.text, strategy=chunk.strategy,
            chunk_index=chunk.chunk_index, embedding=vec,
        ))
    session.commit()
    count = session.query(DocChunk).count()
    print(f"      stored {count} rows in pgvector")

    print("\nSanity-check retrieval with real semantic embeddings...")
    test_queries = [
        "can I capture a pawn that just moved two squares",
        "how many times does a position need to repeat for a draw",
    ]
    for test_query in test_queries:
        q_vec = embed_texts([test_query])[0]
        for strategy in ["fixed", "structural"]:
            print(f"\n  Query: '{test_query}'  [{strategy}]")
            for r in retrieve(session, q_vec, strategy, top_k=3):
                print(f"    score={r.score}  {r.doc_path}  ({r.heading_path[:70]})")

    print("\nIndex built with real embeddings.")


if __name__ == "__main__":
    main()
