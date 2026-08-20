"""pgvector-backed storage for both chunking strategies side by side, so
retrieval quality can be compared on identical query sets.

Embedding dimension is 384 (BAAI/bge-small-en-v1.5 via fastembed). If the
model changes, this dimension and the column definition both need to
change together.
"""

from pgvector.sqlalchemy import Vector
from sqlalchemy import Column, Integer, String, Text, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

EMBEDDING_DIM = 384

Base = declarative_base()


class DocChunk(Base):
    __tablename__ = "doc_chunks"

    id = Column(Integer, primary_key=True)
    doc_path = Column(String, nullable=False)
    heading_path = Column(String, nullable=False)
    text = Column(Text, nullable=False)
    strategy = Column(String, nullable=False)  # "fixed" or "structural"
    chunk_index = Column(Integer, nullable=False)
    embedding = Column(Vector(EMBEDDING_DIM))


def get_engine(url: str = "postgresql+psycopg://devdocs:devdocs@localhost/devdocs_ai"):
    return create_engine(url)


def get_session(engine):
    return sessionmaker(bind=engine)()


def init_db(engine):
    Base.metadata.create_all(engine)
