"""Retrieval: cosine similarity search over stored chunk embeddings,
scoped to one strategy at a time so the two can be compared head-to-head
on identical queries.
"""

from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import DocChunk


@dataclass
class RetrievedChunk:
    doc_path: str
    heading_path: str
    text: str
    score: float  # cosine similarity, higher = more similar


def retrieve(session: Session, query_embedding: list[float], strategy: str, top_k: int = 5) -> list[RetrievedChunk]:
    """pgvector's cosine_distance is 1 - cosine_similarity, so we sort
    ascending on distance (= descending similarity) and convert back to
    similarity for a more intuitive score in results.
    """
    distance = DocChunk.embedding.cosine_distance(query_embedding)
    rows = session.execute(
        select(DocChunk, distance.label("distance"))
        .where(DocChunk.strategy == strategy)
        .order_by(distance)
        .limit(top_k)
    ).all()

    return [
        RetrievedChunk(
            doc_path=row.DocChunk.doc_path, heading_path=row.DocChunk.heading_path,
            text=row.DocChunk.text, score=round(1 - row.distance, 4),
        )
        for row in rows
    ]
