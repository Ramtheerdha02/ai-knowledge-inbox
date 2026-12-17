"""FastAPI HTTP contract tests for /health, /ingest, /items, and /query."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.services import rag as rag_module
from app.services.fetcher import FetchedPage


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    settings = Settings(
        database_path=tmp_path / "api_test.db",
        embedding_provider="local",
        llm_provider="local",
        min_similarity_score=0.05,
    )
    app = create_app(settings=settings)
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client: TestClient):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["embedding_provider"] == "local"
    assert data["llm_provider"] == "local"
    assert data["item_count"] == 0


def test_ingest_list_query_and_delete_flow(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    async def _fake_fetch(*args, **kwargs) -> FetchedPage:
        return FetchedPage(
            url="https://example.com/architecture",
            title="System Design Notes",
            content="FastAPI provides async HTTP handlers with automatic Pydantic validation.",
            content_type="text/html",
        )

    monkeypatch.setattr(rag_module, "fetch_url_content", _fake_fetch)

    # 1. Ingest a note
    note_resp = client.post(
        "/ingest",
        json={
            "source_type": "note",
            "title": "Vector DB Note",
            "content": "SQLite stores float32 embedding BLOBs alongside source metadata.",
        },
    )
    assert note_resp.status_code == 201
    note_data = note_resp.json()
    assert note_data["source_type"] == "note"
    assert note_data["chunk_count"] >= 1

    # 2. Ingest a URL
    url_resp = client.post(
        "/ingest",
        json={"source_type": "url", "url": "https://example.com/architecture"},
    )
    assert url_resp.status_code == 201
    assert url_resp.json()["title"] == "System Design Notes"

    # 3. List & filter items
    all_resp = client.get("/items")
    assert all_resp.status_code == 200
    assert all_resp.json()["total"] == 2

    only_urls = client.get("/items?source_type=url")
    assert only_urls.status_code == 200
    assert only_urls.json()["total"] == 1

    # 4. Query RAG endpoint
    query_resp = client.post(
        "/query",
        json={"question": "How are embeddings stored in SQLite?", "top_k": 3},
    )
    assert query_resp.status_code == 200
    q_data = query_resp.json()
    assert "[1]" in q_data["answer"]
    assert len(q_data["citations"]) >= 1
    assert q_data["citations"][0]["item_id"] == note_data["id"]

    # 5. Delete item and verify 404 on repeat
    del_resp = client.delete(f"/items/{note_data['id']}")
    assert del_resp.status_code == 204
    missing_resp = client.delete(f"/items/{note_data['id']}")
    assert missing_resp.status_code == 404
    assert missing_resp.json()["error"]["code"] == "not_found"


def test_validation_errors_return_structured_422(client: TestClient):
    bad_ingest = client.post(
        "/ingest",
        json={"source_type": "note", "content": "   "},
    )
    assert bad_ingest.status_code == 422
    assert bad_ingest.json()["error"]["code"] == "invalid_request"

    bad_query = client.post("/query", json={"question": ""})
    assert bad_query.status_code == 422
