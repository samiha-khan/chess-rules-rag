"""
The API: one endpoint that embeds a query, retrieves chunks, generates
an answer, and returns all three, not just the final answer, so the
retrieval trace (what got retrieved, and why) is always available to
whatever's calling this, not something bolted on separately later.
"""

from fastapi import FastAPI
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.db import get_engine, get_session
from app.embed import embed_query
from app.generate import GeneratedAnswer, generate_answer
from app.retrieve import RetrievedChunk, retrieve

app = FastAPI(title="chess-rules-rag")

_engine = None


def get_db() -> Session:
    global _engine
    if _engine is None:
        _engine = get_engine()
    return get_session(_engine)


class AskRequest(BaseModel):
    question: str
    strategy: str = "structural"  # "fixed" or "structural"
    top_k: int = 5


class AskResponse(BaseModel):
    question: str
    answer: str
    refused: bool
    model: str
    retrieved: list[dict]
    cited_chunk_indices: list[int]


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    session = get_db()

    query_vec = embed_query(req.question)
    chunks: list[RetrievedChunk] = retrieve(session, query_vec, req.strategy, top_k=req.top_k)
    result: GeneratedAnswer = generate_answer(req.question, chunks)

    return AskResponse(
        question=req.question,
        answer=result.text,
        refused=result.refused,
        model=result.model,
        cited_chunk_indices=result.cited_chunk_indices,
        retrieved=[
            {"index": i, "doc_path": c.doc_path, "heading_path": c.heading_path,
             "score": c.score, "text": c.text}
            for i, c in enumerate(chunks)
        ],
    )


@app.get("/health")
def health():
    return {"status": "ok"}
