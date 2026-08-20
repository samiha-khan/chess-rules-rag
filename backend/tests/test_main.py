"""
Tests the API's wiring (routing, request/response shape, how retrieval
and generation get combined) using a monkeypatched embed_query, since
the real embedding model can't download its weights in this sandbox.
This proves the endpoint is wired correctly; it does not prove real
semantic retrieval quality, that's what the eval harness (against a
real deployment) is for.
"""

import pytest
from fastapi.testclient import TestClient

from app import main


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "embed_query", lambda text: [0.05] * 384)
    return TestClient(main.app)


def test_health_check(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_ask_returns_expected_shape(client):
    resp = client.post("/ask", json={"question": "can I castle out of check?"})
    assert resp.status_code == 200
    body = resp.json()
    assert set(body.keys()) == {
        "question", "answer", "refused", "model", "retrieved", "cited_chunk_indices"
    }
    assert body["question"] == "can I castle out of check?"
    assert isinstance(body["retrieved"], list)


def test_ask_respects_strategy_param(client):
    resp = client.post("/ask", json={
        "question": "test query", "strategy": "fixed", "top_k": 3,
    })
    assert resp.status_code == 200
    assert len(resp.json()["retrieved"]) <= 3


def test_ask_defaults_to_structural_strategy(client):
    resp = client.post("/ask", json={"question": "test query"})
    assert resp.status_code == 200
    # structural strategy chunks carry a real heading path, not just the file path
    retrieved = resp.json()["retrieved"]
    if retrieved:
        assert retrieved[0]["heading_path"] != ""


def test_ask_rejects_missing_question(client):
    resp = client.post("/ask", json={})
    assert resp.status_code == 422
